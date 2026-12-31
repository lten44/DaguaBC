"""Measured full-frame decoding and bounded, same-clock native analysis views."""
from __future__ import annotations

from contextlib import closing
from dataclasses import replace
from hashlib import sha256
from time import monotonic

from .hevc50 import timestamps
from .media import Frame, InputError, Tools, Video, frames


def _update(digest, frame):
    digest.update(frame.pts.to_bytes(8, "little", signed=True))
    digest.update(frame.image)


class FullReader:
    """One analysis. A failed hardware stream cannot splice in a new sampling clock."""

    def __init__(self, video: Video, reference, cancelled):
        self.video = video
        self.reference = reference
        self.cancelled = cancelled
        self.calibrated = set()
        self.disabled = None
        self.elapsed = 0.
        self.hardware = self.software = self.replayed = 0
        self.native = None
        self.spot_checks = 0
        self.reused = self.peak = self.overflows = 0

    def report(self):
        report = dict(surface=self.video.surface, verifiedWidths=sorted(self.calibrated),
                      cudaFrames=self.hardware, cpuFrames=self.software, replayed=self.replayed,
                      firstSeconds=round(self.elapsed, 3), fallback=self.disabled)
        if self.video.check_hevc50:
            report.update(nativeClockHz=50, extraCpuChecks=self.spot_checks)
        if self.native is not None:
            r = self.native
            report["native"] = dict(calibrated=4096 in r.calibrated, cudaFrames=r.hardware,
                                    cpuFrames=r.software, replayed=r.replayed, reused=r.reused,
                                    peakBytes=r.peak, overflows=r.overflows, fallback=r.disabled)
        return report

    def _opening(self, tools, lo, hi, width, interval_ms, **options):
        if width == 1344 and self.reference and lo == self.reference[0]:
            return self.reference[1:]
        with closing(frames(tools, self.video, lo, min(hi, lo+self.video.ticks(1800)),
                            width=width, interval_ms=interval_ms, **options)) as check:
            ref = next(check)
            return ref.pts, ref.digest()

    def __call__(self, tools, video, lo, hi, *, width=1344, interval_ms=0, crop=None):
        if video is not self.video:
            raise InputError("解码任务与原片不一致。")
        args = dict(width=width, interval_ms=interval_ms)
        if crop is not None:
            args["crop"] = crop
        count = 0
        prefix = sha256()
        if not self.disabled:
            started = monotonic()
            ref = None if width in self.calibrated else self._opening(tools, lo, hi, **args)
            self.cancelled()
            spots = set()
            if video.check_hevc50 and crop is None and (ref is not None or (hi-lo)*video.base >= 20):
                expected = timestamps(lo, hi, interval_ms)
                if len(expected) >= 3:
                    spots.update((expected[len(expected)//2], expected[-1]))
            try:
                with closing(frames(tools, video, lo, hi, download=video.surface, **args)) as stream:
                    for frame in stream:
                        if not count:
                            self.elapsed += monotonic()-started
                            if ref is not None and (frame.pts, frame.digest()) != ref:
                                self.disabled = "reference_mismatch"
                                break
                            self.calibrated.add(width)
                        if frame.pts in spots:
                            self.cancelled()
                            # Seek from the source time, never from a converted
                            # frame number. Do not release a mismatching pixel.
                            with closing(frames(tools, video, frame.pts, min(hi, frame.pts+1000),
                                                width=width)) as probe:
                                check = next(probe, None)
                                if (check is None or frame.pts != check.pts or
                                        frame.digest() != check.digest() or next(probe, None) is not None):
                                    self.disabled = "reference_mismatch"
                                    break
                            self.spot_checks += 1
                            spots.remove(frame.pts)
                        _update(prefix, frame)
                        count += 1
                        self.hardware += 1
                        yield frame
                    else:
                        if count and not spots:
                            return
                        self.disabled = "incomplete_clock" if count else "no_frames"
            except (InputError, OSError):
                # Never absorb a source edit. Recheck before opening the CPU stream.
                self.disabled = "interrupted" if count else "unavailable"
            video.check()
            self.cancelled()

        # Always replay from the original lower bound. Seeking from last_pts+1
        # changes select(prev_selected_pts) on variable-rate input.
        check = sha256()
        with closing(frames(tools, video, lo, hi, **args)) as stream:
            for frame in stream:
                if count:
                    if count % 15 == 0:
                        self.cancelled()
                    _update(check, frame)
                    self.replayed += 1
                    count -= 1
                    if not count and check.digest() != prefix.digest():
                        raise InputError("硬解中断，原片回放与已分析的时刻或图像不一致。请重选 CPU。")
                    continue
                self.software += 1
                yield frame
        if count:
            raise InputError("无法完整核对硬解中断前的画面，请重选 CPU。")


def dense_window(tools, video, lo, hi):
    """Each verification task gets a single-use cache, never shared across hoops."""
    reader = getattr(tools, "full_reader", None)
    if (not isinstance(reader, FullReader) or reader.disabled or not tools.pinned
            or 1344 not in reader.calibrated or not video.surface
            or (video.check_hevc50 and reader.spot_checks < 2)):
        return None
    if video is not reader.video:
        raise InputError("复核任务与原片不一致。")
    if reader.native is None:
        # Calibrate native BGR independently. A crop mismatch must not
        # change the full-frame path used for subsequent player detection.
        reader.native = FullReader(video, None, reader.cancelled)
    if reader.native.disabled:
        return None
    return DenseWindow(reader.native, tools, video, lo, hi)


class DenseWindow:
    """One lossless decoder clock, two exact native crops, no cached predictions."""

    LIMIT = 24 << 20
    FRAME_LIMIT = 2 << 20

    def __init__(self, reader, tools, video, lo, hi):
        self.reader, self.tools, self.video = reader, tools, video
        self.lo, self.hi = lo, hi
        self.stored = None
        self.expected = None
        self.complete = False

    def _cpu(self, crop):
        return frames(self.tools, self.video, self.lo, self.hi, width=4096, crop=crop)

    def primary(self, crop, alternate):
        x, y, width, h = crop
        u, v, w, height = alternate
        top, bottom = min(y, v), max(y+h, v+height)
        if self.expected is not None:
            raise InputError("不能重用其他复核任务的裁区。")
        self.expected = alternate
        if (x != u or width != w or width > 4096 or min(width, h, height) < 32
                or width*(bottom-top)*3 > self.FRAME_LIMIT):
            yield from self._cpu(crop)
            self.complete = True
            return
        union = (x, top, width, bottom-top)
        cache, size = [], 0
        stream = self.reader(self.tools, self.video, self.lo, self.hi, width=4096, crop=union)
        with closing(stream):
            for f in stream:
                if cache is not None:
                    view = f.image[v-top:v-top+height]
                    size += view.nbytes
                    if size > self.LIMIT or len(cache) >= 180:
                        cache = None
                        self.reader.overflows += 1
                    else:
                        # A NumPy slice would retain the entire union. Copy
                        # just the later detector's pixels, including overlap.
                        image = view.copy()
                        image.flags.writeable = False
                        cache.append(Frame(f.pts, image))
                        self.reader.peak = max(self.reader.peak, size)
                yield Frame(f.pts, f.image[y-top:y-top+h])
        # An interrupted stream never publishes a partial alternate view.
        self.stored, self.complete = cache, True

    def secondary(self, crop):
        if not self.complete or crop != self.expected:
            raise InputError("两次复核的原片时钟或范围不一致。")
        self.video.check()
        self.reader.cancelled()
        if self.stored is None:
            yield from self._cpu(crop)
            return
        try:
            for i, f in enumerate(self.stored):
                if i and not i % 15:
                    self.reader.cancelled()
                self.reader.reused += 1
                yield f
        finally:
            self.stored = None
            self.video.check()


def analysis_tools(tools: Tools, video: Video, requested: str, reference, cancelled):
    if requested != "dml" or not tools.pinned or not video.surface:
        return tools
    return replace(tools, full_reader=FullReader(video, reference, cancelled))
