"""Local MP4/MOV in native presentation time. No proxy clock or frame-number seeking."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import threading
import zlib
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from queue import Empty, Queue
from typing import Callable, Iterator

import numpy as np

from p2 import auto_roi_capture as capture

from . import hevc50

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_BASE = re.compile(rb"config in time_base: (\d+)/(\d+)")
_FRAME = re.compile(rb"\bn:\s*(\d+) pts:\s*(-?\d+) .+?\bfmt:bgr24 .*?\bs:(\d+)x(\d+) .*?\bchecksum:([A-Fa-f0-9]{8})\b")
_TOOLS = {
    "ffmpeg": "a06f9da312f8e1b5c230d5881e23d469bbbcedd31edf2869e4f2cca79e963721",
    "ffprobe": "cbf69eb9cb1bd294634f04cc180bf28a007ea850dd1ab8ca13700f57580aed52",
}


class InputError(ValueError):
    """A failure that should leave the current review and original source untouched."""


def local_path(value: str | Path) -> Path:
    name = Path(value)
    if not name.is_absolute() or str(name).startswith(("\\\\", "//")):
        raise InputError("请选择本机的绝对路径。")
    if os.name == "nt":
        import ctypes
        if ctypes.windll.kernel32.GetDriveTypeW(name.anchor) not in {2, 3}:
            raise InputError("仅支持本机磁盘中的视频。")
    real = capture._safe_path(name, absolute=True)
    if os.name == "nt" and ctypes.windll.kernel32.GetDriveTypeW(real.anchor) not in {2, 3}:
        raise InputError("仅支持本机磁盘中的视频。")
    return real


@dataclass(frozen=True)
class Tools:
    ffmpeg: Path
    ffprobe: Path
    full_reader: Callable | None = field(default=None, repr=False, compare=False)
    pinned: bool = False

    @classmethod
    def trusted(cls, runtime: Path) -> Tools:
        paths = []
        for name, expected in _TOOLS.items():
            tool = capture._local_file(runtime / "bin" / (name + ".exe"), max_bytes=256 << 20, absolute=True)
            if tool.sha256 != expected:
                raise InputError("本地解码工具与已验证的开发版本不一致。")
            paths.append(tool.path)
        return cls(*paths, pinned=True)


def surface_format(row):
    """Conservative hardware decode input list. Unverified metadata stays on CPU."""
    rate = row.get("avg_frame_rate")
    if (row.get("index") != 0 or str(row.get("start_pts")) != "0"
            or row.get("field_order") != "progressive" or row.get("sample_aspect_ratio") != "1:1"
            or row.get("color_transfer") != "bt709" or row.get("color_space") != "bt709"
            or row.get("color_range") != "tv" or not rate or row.get("r_frame_rate") != rate
            or rate not in ("30/1", "30000/1001") or row["width"] < 1920
            or row["width"] % 2 or row["height"] % 2):
        return None
    return {("h264", "yuv420p"): "nv12", ("hevc", "yuv420p10le"): "p010le"}.get(
        (row.get("codec_name"), row.get("pix_fmt")))


@dataclass(frozen=True)
class Video:
    path: Path
    stamp: tuple[int, ...]
    width: int
    height: int
    stream: int
    base: Fraction
    start: int
    end: int
    square: bool
    has_audio: bool
    codec: str
    transfer: str = ""
    surface: str | None = None
    check_hevc50: bool = False

    @classmethod
    def open(cls, file: str | Path, tools: Tools) -> Video:
        path = local_path(file)
        if path.suffix.lower() not in {".mp4", ".mov", ".m4v"}:
            raise InputError("请选择本机 MP4 或 MOV 录像。")
        stamp = capture._stamp(path)
        fields = ("stream=index,codec_type,codec_name,color_transfer,width,height,time_base,"
                  "profile,codec_tag_string,coded_width,coded_height,has_b_frames,nb_frames,"
                  "pix_fmt,color_space,color_range,color_primaries,chroma_location,field_order,avg_frame_rate,r_frame_rate,"
                  "sample_aspect_ratio,start_pts,duration_ts:stream_tags=rotate:"
                  "stream_side_data=side_data_type,rotation,displaymatrix:stream_disposition=attached_pic")
        data, errors = capture._command(tools.ffprobe, [
            "-v", "error", "-protocol_whitelist", "file", "-f", "mov",
            "-show_entries", fields, "-of", "json", str(path)
        ], stdout_cap=256 << 10, stderr_cap=8192, timeout=35)
        streams = json.loads(data).get("streams", [])
        visual = [s for s in streams if s.get("codec_type") == "video"
                  and not s.get("disposition", {}).get("attached_pic")]
        if errors or len(visual) != 1:
            raise InputError("无法核实唯一的视频画面流。")
        row = visual[0]
        if capture._nonidentity_transform(row):
            raise InputError("此开发入口暂不处理带显示旋转或变换的录像。")
        start = capture._native_int(row.get("start_pts"))
        duration = capture._native_int(row.get("duration_ts"))
        w, h = row.get("width", 0), row.get("height", 0)
        if start is None or duration is None or duration <= 0 or not (64 <= w <= 4096 and 64 <= h <= 4096):
            raise InputError("录像缺少可验证的起点、时长或画幅超出支持范围。")
        if w * h > 4096 * 2304:
            raise InputError("录像超出开发版支持的画幅。")
        # Missing SAR never becomes an assertion about display geometry.
        audited = hevc50.candidate(row)
        video = cls(path, stamp, w, h, int(row["index"]), capture._timestamp_base(row.get("time_base")),
                    start, start + duration, capture._sar_status(row) == "explicit_square",
                    any(s.get("codec_type") == "audio" for s in streams), row["codec_name"],
                    row.get("color_transfer", ""), "p010le" if audited else surface_format(row), audited)
        video.check()
        return video

    def check(self) -> None:
        if capture._stamp(self.path) != self.stamp:
            raise InputError("源文件有变化，请重新导入。")

    def fingerprint(self, progress: Callable[[float], None] | None = None) -> str:
        self.check()
        digest = hashlib.sha256()
        with self.path.open("rb") as src:
            while block := src.read(4 << 20):
                digest.update(block)
                if progress:
                    progress(src.tell() / self.stamp[2])
            if src.tell() != self.stamp[2]:
                raise InputError("录像读取不完整。")
        self.check()
        return digest.hexdigest()

    def ticks(self, ms: int) -> int:
        return math.ceil(Fraction(ms, 1000) / self.base)

    def relative_ms(self, pts: int) -> int:
        return round((pts - self.start) * self.base * 1000)

    def span(self, start_ms: int, end_ms: int | None) -> tuple[int, int]:
        if type(start_ms) is not int or (end_ms is not None and type(end_ms) is not int):
            raise InputError("分析起止时间必须是整数毫秒。")
        lo = self.start + self.ticks(start_ms)
        hi = self.end if end_ms is None else min(self.end, self.start + self.ticks(end_ms))
        if not self.start <= lo < hi <= self.end:
            raise InputError("请选择录像内的有效区间。")
        return lo, hi


@dataclass(frozen=True)
class Frame:
    pts: int
    image: np.ndarray

    def digest(self) -> str:
        return hashlib.sha256(self.image).hexdigest()


def _read_metadata(stream, metadata: Queue, clock: hevc50.Clock | None = None) -> None:
    failed = False
    try:
        for line in stream:
            if failed:  # Keep draining stderr until the owner closes the pipe.
                continue
            if clock is not None and line.startswith(b"[showinfo@clock @ "):
                if not clock.record(line.partition(b"] ")[-1].strip()):
                    metadata.put("invalid")
                    failed = True
                    continue
                continue
            if b"Parsed_showinfo_" not in line:
                continue
            if m := _BASE.search(line):
                metadata.put(Fraction(int(m[1]), int(m[2])))
            elif m := _FRAME.search(line):
                if clock is not None and not clock.emit(int(m[2])):
                    metadata.put("invalid")
                    failed = True
                    continue
                metadata.put((int(m[1]), int(m[2]), int(m[3]), int(m[4]), int(m[5], 16)))
            elif b" pts:" in line or b"config in time_base" in line:
                metadata.put("invalid")
    except (OSError, TypeError, ValueError, OverflowError):
        metadata.put("invalid")
    finally:
        if clock is not None and not clock.complete():
            metadata.put("invalid")
        metadata.put(None)


def frames(tools: Tools, video: Video, lo: int, hi: int, *, width: int = 1344,
           interval_ms: int = 0, crop: tuple[int, int, int, int] | None = None,
           download: str | None = None) -> Iterator[Frame]:
    """Yield verified half-open [lo,hi) samples. FFmpeg emits PTS after selection.

    The seek is an optimization only. Trim is in the demuxer's native time base.
    Check packed BGR bytes against the *same* showinfo filter's per-frame checksum.
    FFmpeg can buffer a frame, so consume metadata on a dedicated draining thread.
    """
    video.check()
    if not video.start <= lo < hi <= video.end or interval_ms < 0 or not 64 <= width <= 4096:
        raise InputError("分析画面参数无效。")
    w, h = video.width, video.height
    filters = [f"trim=start_pts={lo}:end_pts={hi}"]
    clock = None
    if download is not None and video.check_hevc50:
        if download != "p010le" or video.base != Fraction(1, 50000) or video.start != 0:
            raise InputError("无法验证原始画面时钟。")
        # These lines precede select, hwdownload and scaling. Detect lost,
        # repeated or interlaced pictures even among frames not sampled.
        clock = hevc50.Clock(w, h, lo, hi, interval_ms)
        filters.append("showinfo@clock=checksum=0")
    if interval_ms:
        filters.append(f"select='isnan(prev_selected_pts)+gte(pts-prev_selected_pts,{video.ticks(interval_ms)})'")
    hardware = []
    if download is not None:
        full = crop is None and width in (1344, 1536)
        native = (crop is not None and width == 4096 and not interval_ms
                  and crop[2] <= width and crop[2]*crop[3]*3 <= 2 << 20)
        if (not tools.pinned or not (full or native)
                or video.surface != download or download not in ("nv12", "p010le")):
            raise InputError("未核实的硬件解码配置。")
        # Require an actual CUDA surface. Retain the original full-frame
        # scale, BGR, time base, PTS selection and per-frame byte checks.
        hardware = ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
        filters.extend(["hwdownload", f"format={download}"])
        if native:
            # The pinned CPU graph converts the full plane to BGR *before*
            # an exact, unscaled crop. NV12/P010 cropped first can shift
            # chroma by a pixel at an odd origin. Keep the same planar input.
            planar = "yuv420p" if download == "nv12" else "yuv420p10le"
            filters.extend([f"format={planar}", "format=bgr24"])
    if crop:
        x, y, cw, ch = crop
        if min(x, y) < 0 or min(cw, ch) < 32 or x + cw > w or y + ch > h:
            raise InputError("识别范围超出画面。")
        if cw > width and (x % 2 or y % 2):
            # Cropping a subsampled 10-bit plane at an odd column before
            # area scaling can clip entire channels. Preserve the actual
            # requested origin and chroma by converting the full image first.
            filters.append("format=bgr24")
        filters.append(f"crop=w={cw}:h={ch}:x={x}:y={y}:exact=1")
        w, h = cw, ch
    if w > width:
        w, h = width, max(2, round(h * width / w))
        filters.append(f"scale={w}:{h}:flags=area")
    filters.extend(["format=bgr24", "showinfo=checksum=1"])
    seek = max(0., float((lo - video.start) * video.base) - .25)
    args = [str(tools.ffmpeg), "-nostdin", "-hide_banner", "-nostats", "-v", "info", "-xerror",
            "-copyts", "-noautorotate", *hardware, "-threads", "3", "-ss", f"{seek:.6f}", "-protocol_whitelist",
            "file", "-f", "mov", "-i", str(video.path), "-map", f"0:{video.stream}", "-an", "-sn", "-dn",
            "-filter_threads", "2", "-vf", ",".join(filters), "-fps_mode", "passthrough",
            "-enc_time_base", "demux", "-c:v", "rawvideo", "-threads:v", "1", "-f", "rawvideo", "pipe:1"]
    size = w * h * 3
    with subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          creationflags=_NO_WINDOW) as process:
        assert process.stdout and process.stderr
        metadata: Queue = Queue()
        reader = threading.Thread(target=_read_metadata, args=(process.stderr, metadata, clock), daemon=True)
        reader.start()
        count, last = 0, lo - 1
        try:
            if metadata.get(timeout=45) != video.base:
                raise InputError("解码时基发生变化，未采用该段。")
            while (info := metadata.get(timeout=45)) is not None:
                if not isinstance(info, tuple):
                    raise InputError("无法验证原始画面时钟。")
                idx, pts, fw, fh, checksum = info
                if (idx, fw, fh) != (count, w, h) or not last < pts < hi:
                    raise InputError("原始画面顺序、时间或尺寸不一致。")
                raw = process.stdout.read(size)
                if len(raw) != size or zlib.adler32(raw, 0) != checksum:
                    raise InputError("原始画面与时间戳校验失败。")
                last, count = pts, count + 1
                yield Frame(pts, np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3))
            if process.stdout.read(1) or process.wait(timeout=15) != 0 or not count:
                raise InputError("区间内未取得可核实的完整画面。")
        except (Empty, subprocess.TimeoutExpired) as exc:
            raise InputError("解码超时，本段未评估。") from exc
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            reader.join(timeout=2)
            video.check()


def exact_frame(tools: Tools, video: Video, pts: int, width: int = 1344) -> Frame:
    data = list(frames(tools, video, pts, pts + 1, width=width))
    if len(data) != 1 or data[0].pts != pts:
        raise InputError("目标时刻没有对应的原始画面。")
    return data[0]
