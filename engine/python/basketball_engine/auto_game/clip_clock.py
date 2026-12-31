"""Collect and independently check native video membership of a reviewed cut."""
from __future__ import annotations

from fractions import Fraction
import json

from ..adapters.analysis import PipelineCancelled
from ..adapters.source_cut import SourceCut
from .media import InputError, capture, frames


def _packets(tools, v, start=None, end=None):
    v.check()
    window = []
    if start is not None:
        # Leave room for keyframe seeking and reordered packets on either side.
        window = ["-read_intervals", f"{max(0, start-500)/1000:.6f}%{(end+700)/1000:.6f}"]
    raw, errors = capture._command(tools.ffprobe, [
        "-v", "error", "-protocol_whitelist", "file", "-f", "mov", "-select_streams", "v:0",
        *window, "-show_entries", "packet=pts,dts,flags", "-of", "csv=p=0", str(v.path)
    ], stdout_cap=16 << 20, stderr_cap=8192, timeout=40)
    v.check()
    if errors:
        raise InputError("无法核对导出时间戳。")
    values = []
    previous_dts = None
    for row in raw.splitlines():
        if not row.strip():
            continue
        data = row.split(b",", 3)
        if len(data) < 3 or not data[0].lstrip(b"-").isdigit():
            return None
        if start is None:
            if not data[1].lstrip(b"-").isdigit():
                return None
            dts = int(data[1])
            if previous_dts is not None and previous_dts >= dts:
                return None
            previous_dts = dts
        if b"D" not in data[2]:
            values.append(int(data[0]))
    values.sort()
    if not values or any(x >= y for x, y in zip(values, values[1:])):
        return None
    return values


def _audio(tools, v, first_sample, last_sample, *, output=False):
    """Validate actual decoded audio, including holes hidden by packet durations."""
    start, stop = Fraction(first_sample, 48000), Fraction(last_sample, 48000)
    span = [] if output else ["-read_intervals",
                              f"{max(0., float(start)-.5):.6f}%{float(stop)+.5:.6f}"]
    v.check()
    raw, errors = capture._command(tools.ffprobe, [
        "-v", "error", "-protocol_whitelist", "file", "-f", "mov", "-select_streams", "a:0",
        *span, "-show_entries", "stream=time_base,start_pts,duration_ts,sample_rate:frame=pts,nb_samples",
        "-of", "json", str(v.path)
    ], stdout_cap=32 << 20, stderr_cap=8192, timeout=55)
    v.check()
    problem = "无法核实原声时间或音频中间有断点，已停止导出。"
    if errors:
        raise InputError(problem)
    try:
        data = json.loads(raw)
        stream, = data["streams"]
        time_base, rate = Fraction(stream["time_base"]), int(stream["sample_rate"])
        first = stream["start_pts"] * time_base
        last = first + stream["duration_ts"] * time_base
        if (time_base <= 0 or rate <= 0 or (output and
                (first != 0 or rate != 48000 or abs(last-stop) > Fraction(2, 1000)))):
            raise InputError(problem)
        # A known delayed start or early end can be padded. Never replace a
        # missing original track or an unexplained gap inside the cut.
        lo, hi = max(start, first), min(stop, last)
        covered, expected = None, None
        jitter = max(2*time_base, Fraction(2, rate))
        if lo >= hi or jitter > Fraction(2, 1000):
            raise InputError(problem)
        for row in data["frames"]:
            t = row["pts"] * time_base
            length = Fraction(row["nb_samples"], rate)
            if t+length <= lo or t >= hi:
                continue
            if (length <= 0 or (covered is None and t > lo+jitter) or
                    (covered is not None and (abs(t-covered) > jitter or
                                              abs(t-expected) > Fraction(2, 1000)))):
                raise InputError(problem)
            expected = (t if expected is None else expected) + length
            covered = t+length
        if covered is None or covered < hi-jitter:
            raise InputError(problem)
    except InputError:
        raise
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        raise InputError(problem) from exc


def cuts(tools, video, items, cancelled):
    if video.start != 0:
        raise InputError("此录像需要额外的音画时间校准。")
    result = []
    for item in items:
        if cancelled():
            raise PipelineCancelled
        a, b = item["review_start_ms"], item["review_end_ms"]
        lo = max(video.ticks(a), item.get("source_from_pts", 0))
        hi = min(video.end, video.ticks(b))
        anchors = {e["pts"] for e in item["anchors"]}
        packets = _packets(tools, video, a, b)
        if (not packets or packets[0] > lo or (packets[-1] < hi and hi < video.end) or
                not anchors.issubset(packets)):
            pts = []
            for f in frames(tools, video, lo, hi, width=96):
                if cancelled():
                    raise PipelineCancelled
                pts.append(f.pts)
        else:
            pts = [t for t in packets if lo <= t < hi]
        if not pts or not anchors or not anchors.issubset(pts):
            raise InputError("片段不包含原始进球时刻，请核对所选范围。")
        cut = SourceCut(a, b, video.base, tuple(pts))
        if video.has_audio:
            _audio(tools, video, cut.first_sample, 48*b)
        result.append(cut)
    return result


def verify(tools, stream, spans):
    stamps = _packets(tools, stream)
    if (stream.start != 0 or not stamps or stamps[-1] >= stream.end or
            len(stamps) != sum(len(s.pts) for s in spans)):
        raise InputError("成片起点或帧数与原片不符，已停止导出。")
    offset = Fraction(0)
    i = 0
    for cut in spans:
        for t in cut.pts:
            expected = offset+(t-cut.pts[0])*cut.base
            if abs(stamps[i]*stream.base-expected) > Fraction(1, 1000):
                raise InputError("拼接后画面时刻与原片不符，已停止导出。")
            i += 1
        offset += cut.duration

    if stream.has_audio:
        _audio(tools, stream, 0, sum(s.samples for s in spans), output=True)
