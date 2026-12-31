"""Suggestions about play intervals. Nothing here accepts, rejects, or scores a shot."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import hypot
from statistics import median

from .events import Ball, paths
from .vision import Box


@dataclass(frozen=True)
class Crowd:
    pts: int
    # Positions of visible feet relative to the registered rim. Never store names or faces.
    feet: tuple[tuple[float, float], ...]


def by_hoop(t: int, rims: dict[str, tuple[float, float, float]], people: list[Box]) -> dict[str, Crowd]:
    selected = defaultdict(list)
    for p in people:
        if p.conf < .36:
            continue
        choices = []
        for key, (x, y, w) in rims.items():
            dx, dy = (p.x-x)/w, (p.b-y)/w
            if abs(dx) <= 10 and .9 <= dy <= 13 and 1.45 <= p.h/w <= 11:
                choices.append((abs(dx)+.35*abs(dy-6), key, dx, dy))
        choices.sort()
        if choices and (len(choices) == 1 or choices[1][0]-choices[0][0] > .8):
            _, key, dx, dy = choices[0]
            selected[key].append((dx, dy))
    return {key: Crowd(t, tuple(selected[key])) for key in rims}


def _bursts(rows: list[tuple[int, list[Ball]]], base: Fraction):
    """Synchronous moving observations only. Fence out static balls and ambiguous track switches."""
    by_time = defaultdict(list)
    for tr in paths(rows, base, gap=.21):
        if tr.conflicts:
            continue
        previous = []
        for p in tr.points:
            if not (.24 <= p.d <= .80 and abs(p.x) < 3.2 and -3 <= p.y < 1.8 and p.conf >= .23):
                continue
            previous = [q for q in previous if (p.pts-q.pts)*base < .45]
            if len(previous) >= 2 and any(hypot(q.x-p.x, q.y-p.y) >= .62 for q in previous):
                by_time[p.pts].append(p)
            previous.append(p)
    moving, pairs = [], []
    for t in sorted(by_time):
        if not moving or (t-moving[-1])*base > 1.:
            moving.append(t)
        if any(hypot(p.x-q.x, p.y-q.y) > max(.84, p.d+q.d) for p, q in combinations(by_time[t], 2)):
            pairs.append(t)
    # Demand repeated distinct observations of both objects for every episode.
    episodes = []
    for t in pairs:
        if not episodes or (t-episodes[-1][-1])*base > .24:
            episodes.append([])
        episodes[-1].append(t)
    return moving, [s[0] for s in episodes if len(s) >= 2]


def _displaced(a: Crowd, b: Crowd):
    if min(len(a.feet), len(b.feet)) < 3:
        return None
    def nearest(first, second):
        for x, y in first.feet:
            yield min(hypot(u-x, v-y) for u, v in second.feet)
    return median([*nearest(a, b), *nearest(b, a)])


def participation(crowd: list[Crowd], base: Fraction, origin: int) -> dict:
    """Hold out the same regular samples for every lane, irrespective of shots."""
    bins = defaultdict(lambda: [0, 0, 0])
    previous = None
    for row in crowd:
        bucket = int((row.pts-origin)*base // 15)
        stats = bins[bucket]
        stats[0] += 1
        if (len(row.feet) >= 4 and min(x for x, _ in row.feet) < 0 < max(x for x, _ in row.feet)
                and max(x for x, _ in row.feet)-min(x for x, _ in row.feet) >= 4):
            stats[1] += 1
            if (previous and .55 <= (row.pts-previous.pts)*base <= 1.60
                    and (_displaced(previous, row) or 0) >= .38):
                stats[2] += 1
        previous = row
    return dict(samples=len(crowd), windows=[
        dict(bin=k, samples=n, occupied=wide, active=active)
        for k, (n, wide, active) in sorted(bins.items())])


def _window(crowd, moving, pairs, shots, base):
    counts = [len(r.feet) for r in crowd]
    motion = [delta for a, b in zip(crowd, crowd[1:])
              if .55 <= (b.pts-a.pts)*base <= 1.6 and (delta := _displaced(a, b)) is not None]
    spread = [max(x for x, _ in r.feet)-min(x for x, _ in r.feet) for r in crowd if len(r.feet) >= 3]
    active = sum(d >= .44 for d in motion)
    quiet = sum(d <= .21 for d in motion)
    wide = sum(d >= 5. for d in spread)
    n = len(crowd)
    phase, signal = "unknown", "sparse"
    if n >= 12 and (crowd[-1].pts-crowd[0].pts)*base >= 12:
        if len(pairs) >= 2 and pairs[-1]-pairs[0] > 2/base and len(moving) >= 3 and len(motion) >= n*.60:
            phase, signal = "warmup", "multiball"
        elif not pairs and not any((b-a)*base < 3.0 for a, b in zip(shots, shots[1:])):
            if (moving and active >= n*.52 and wide >= n*.67 and
                    sum(c >= 5 for c in counts) >= n*.67):
                phase, signal = "match", "active_play"
            elif not moving and not shots and quiet >= n*.74 and median(counts) >= 4:
                phase, signal = "pause", "still_players"
    return dict(start=crowd[0].pts, end=crowd[-1].pts, phase=phase, reason=signal, samples=n,
                count=round(median(counts)), active=active, quiet=quiet, runs=len(moving), doubles=len(pairs))


def _classify(crowd, moving, pairs, shots, base):
    # Never extrapolate to the beginning or end of a recording, through a cut, or into a gap.
    windows = []
    first = 0
    for i, row in enumerate(crowd):
        if i < len(crowd)-1 and ((row.pts-crowd[first].pts)*base < 22 or
                                (crowd[-1].pts-row.pts)*base < 13):
            continue
        start, end = crowd[first].pts, row.pts
        def inside(times):
            return [t for t in times if start <= t < end]
        # Keep rapid pairs visible on both sides of a window boundary.
        near = [t for t in shots if start-3/base < t < end+3/base]
        window = _window(crowd[first:i+1], inside(moving), inside(pairs), inside(shots), base)
        if (window["phase"] in {"match", "pause"} and
                any((b-a)*base < 3 and a < end and b >= start for a, b in zip(near, near[1:]))):
            window.update(phase="unknown", reason="rapid_pair")
        windows.append(window)
        first = i
    for left, current, right in zip(windows, windows[1:], windows[2:]):
        if (left["phase"] == right["phase"] == "match" and current["phase"] == "unknown"
                and current["samples"] >= 12 and 1 <= current["count"] <= 3
                and current["count"]*2 <= min(left["count"], right["count"])
                and not current["runs"] and not any(current["start"] <= t < current["end"] for t in shots)):
            current.update(phase="between_games", reason="group_change")
    return windows


def intervals(key, epoch, crowd: list[Crowd], rows, shots, coverage, base: Fraction) -> list[dict]:
    """Evidence for one hoop in one epoch. Exclude all intervals with unassessed samples."""
    moving, pairs = _bursts(rows, base)
    result = []
    runs = []
    for c in coverage:
        if c["epoch"] != epoch or c["state"] != "sampled" or key not in c["hoops"]:
            continue
        if runs and runs[-1][1] == c["start"]:
            runs[-1][1] = c["end"]
        else:
            runs.append([c["start"], c["end"]])
    for lo, hi in runs:
        if (hi-lo)*base < 12:
            continue
        series = []
        for row in crowd:
            if lo <= row.pts < hi:
                if not series or (row.pts-series[-1][-1].pts)*base > 1.65:
                    series.append([])
                series[-1].append(row)
        for part in series:
            for v in _classify(part, moving, pairs, shots, base):
                if v["phase"] == "unknown":
                    continue
                if result and result[-1]["phase"] == v["phase"] and result[-1]["end"] == v["start"]:
                    previous = result[-1]
                    previous["end"] = v["end"]
                    for k in ("active", "quiet", "runs", "doubles", "samples"):
                        previous[k] += v[k]
                    previous["samples"] -= 1
                else:
                    v.pop("count")
                    result.append(dict(v, hoop=key, epoch=epoch))
    return result


def rapid(events: list[dict], base: Fraction) -> list[dict]:
    """Keep near-simultaneous passages as separate physical proposals with uncertain context."""
    pairs = []
    last = {}
    for e in sorted(events, key=lambda row: row["pts"]):
        if e["result"] != "likely" or e["conflicts"]:
            continue
        key = (e["epoch"], e["hoop"])
        if key in last and 0 < (e["pts"]-last[key]["pts"])*base < 3:
            pairs.append(dict(first=last[key]["id"], second=e["id"], hoop=e["hoop"]))
        last[key] = e
    return pairs
