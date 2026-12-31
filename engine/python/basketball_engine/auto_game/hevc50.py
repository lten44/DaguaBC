"""Strict clock for an untagged, constant-cadence HEVC decode.

Treat missing display information as unknown. This is a pixel transport
check only. It cannot certify geometry or improve any shot decision.
"""
from __future__ import annotations

import re


def candidate(row: dict) -> bool:
    profile = dict(index=0, codec_name="hevc", profile="Main 10", codec_tag_string="hvc1",
                   has_b_frames=0, pix_fmt="yuv420p10le", color_range="tv", color_space="bt709",
                   color_primaries="bt709", color_transfer="bt709", chroma_location="left",
                   avg_frame_rate="50/1", r_frame_rate="50/1", time_base="1/50000", start_pts=0)
    if "sample_aspect_ratio" in row or "field_order" in row or any(
            type(row.get(k)) is not type(v) or row[k] != v for k, v in profile.items()):
        return False
    w, h = row.get("width"), row.get("height")
    frames = row.get("nb_frames", "")
    return (type(w) is int and type(h) is int and 1920 <= w <= 4096 and 1080 <= h <= 2304
            and (w % 2, h % 2) == (0, 0) and (row.get("coded_width"), row.get("coded_height")) == (w, h)
            and isinstance(frames, str) and bool(re.fullmatch(r"[1-9][0-9]{0,8}", frames))
            and type(row.get("duration_ts")) is int and int(frames)*1000 == row["duration_ts"])


_HEADER = b"config in time_base: 1/50000, frame_rate: 50/1"
_COLOR = b"color_range:tv color_space:bt709 color_primaries:bt709 color_trc:bt709"
_FRAME = re.compile(rb"n:\s*(\d+) pts:\s*(\d+) pts_time:\S+\s+duration:\s*1000 duration_time:0\.02"
                    rb"\s+fmt:cuda cl:left sar:0/1 s:(\d+)x(\d+) i:P iskey:[01] type:[IP]")


def timestamps(lo: int, hi: int, interval_ms: int = 0) -> range:
    return range(((lo+999)//1000)*1000, hi, 1000*max(1, (interval_ms+19)//20))


class Clock:
    """Verify every native picture before selection, and each selected output."""

    def __init__(self, width, height, lo, hi, interval_ms):
        self.src = timestamps(lo, hi)
        self.out = timestamps(lo, hi, interval_ms)
        self.width = width
        self.height = height
        self.started = self.pending = False
        self.count = self.published = 0

    def record(self, line: bytes) -> bool:
        if line.startswith(b"config in"):
            if self.started or line != _HEADER:
                return False
            self.started = True
        elif line.startswith(b"n:"):
            m = _FRAME.fullmatch(line)
            if not self.started or self.pending or self.count >= len(self.src) or not m:
                return False
            if tuple(map(int, m.groups())) != (self.count, self.src[self.count], self.width, self.height):
                return False
            self.pending = True
        elif line.startswith(b"color_range:"):
            if not self.pending or line != _COLOR:
                return False
            self.pending = False
            self.count += 1
        return True

    def emit(self, pts: int) -> bool:
        if (not self.count or self.published >= len(self.out) or self.out[self.published] != pts
                or self.src[self.count-1] < pts):
            return False
        self.published += 1
        return True

    def complete(self) -> bool:
        return (self.started and not self.pending and self.count == len(self.src)
                and self.published == len(self.out) > 0)
