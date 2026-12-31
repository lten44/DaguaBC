"""Frame-exact half-open selections for already reviewed local videos."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import ceil


@dataclass(frozen=True)
class SourceCut:
    start_ms: int
    end_ms: int
    base: Fraction
    pts: tuple[int, ...]

    def __post_init__(self):
        if (type(self.start_ms) is not int or self.start_ms < 0 or type(self.end_ms) is not int or
                not self.pts or self.base <= 0 or any(type(t) is not int for t in self.pts) or
                any(a >= b for a, b in zip(self.pts, self.pts[1:])) or
                self.pts[0]*self.base*1000 < self.start_ms or
                self.pts[-1]*self.base*1000 >= self.end_ms or self.samples <= 0):
            raise ValueError("INVALID_SOURCE_CUT")

    @property
    def first_sample(self):
        return ceil(self.pts[0]*self.base*48000)

    @property
    def samples(self):
        return 48*self.end_ms-self.first_sample

    @property
    def duration(self):
        return Fraction(self.samples, 48000)

    def input(self):
        seek = max(0., float(self.pts[0]*self.base)-.25)
        return ["-copyts", "-noautorotate", "-ss", f"{seek:.6f}",
                "-protocol_whitelist", "file", "-f", "mov"]

    def image(self):
        limit = ceil(Fraction(self.end_ms, 1000)/self.base)
        return f"trim=start_pts={self.pts[0]}:end_pts={limit},setpts=PTS-STARTPTS"

    def audio(self):
        # Absolute source sample numbers. Fill only a missing portion of
        # the legal interval, never consume samples from a following play.
        first, end = self.first_sample, self.end_ms*48
        return (f"aresample=48000:async=1,atrim=start_pts={first}:end_pts={end},"
                f"asetpts=PTS-{first},aresample=48000:async=1:first_pts=0,"
                f"apad=whole_len={self.samples},atrim=end_sample={self.samples}")

    def record(self):
        return dict(first_pts=self.pts[0], last_pts=self.pts[-1], frames=len(self.pts),
                    first_sample_48k=self.first_sample, samples_48k=self.samples)
