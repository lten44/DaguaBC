"""A short, diagonal passage with only one distinct exposure at the iron.

The original event and measured path stay intact. An alternate detector pass
must corroborate both ends. Only the native pixels can resolve the occlusion.
"""
from __future__ import annotations

from fractions import Fraction
from math import ceil, hypot
from statistics import median

import numpy as np

from . import cords, lateral
from .events import Ball
from .passage import Transit, Witness
from .time_guard import stationary
from .vision import is_repeat


_BEFORE = Fraction(405, 1000)
_AFTER = Fraction(315, 1000)


def local_lock(game, hoop, rows, tick, base):
    """Certify only the exposures used by this test, never the camera epoch.

    A distant pan must not discard a complete, registered release. The
    detector refreshes straddle the event. A cut or motion anywhere in the
    source pass still blocks the test, including unused lead-in or follow-up.
    """
    if not rows or not game.get("motion_intervals"):
        return None
    first, last = rows[0][0], rows[-1][0]
    if (any(lo <= last and hi >= first for lo, hi, _ in game["motion_intervals"])
            or any(first <= item["pts"] <= last for item in game.get("transitions", ()))):
        return None
    start, end = tick-ceil(_BEFORE/base), tick+ceil(_AFTER/base)
    if (first-start)*base > .043 or (end-last)*base > .043:
        return None
    proof = stationary(game, hoop, start, end, base)
    if not proof or not proof["observations"][0] < tick < proof["observations"][-1]:
        return None
    return proof


def eligible(e):
    if (e["result"] != "review" or e["reason"] != "edge_or_side" or e["conflicts"]
            or e.get("projection") or e.get("passage") or e.get("shot_anchor")
            or e["cross_x"] is None or abs(e["cross_x"]) > .20
            or e["channels"] not in (["ball"], ["ball", "motion"])
            or not 1 <= len(e["seeds"]) <= 2 or any(s.get("hold") for s in e["seeds"])
            or any(p["direction"] not in ("unknown", "edge") for p in e["pixels"])):
        return False
    balls = [s for s in e["seeds"] if s["channel"] == "ball"]
    if len(balls) != 1 or len(balls[0]["evidence"]) != 2:
        return False
    path = [Ball(*p) for p in e["path"]]
    approached = [p for p in path if p.pts < e["pts"] and p.y < -.17 and p.conf >= .34]
    below = [p for p in path if p.pts >= e["pts"] and .48 <= p.y < 1.45 and p.conf >= .34]
    return (len(approached) >= 3 and len(below) >= 3 and
            abs(approached[-2].x) > .22 and abs(approached[-1].x) < .26 and
            -.52 < approached[-1].y and
            abs(below[-1].x) > .42 and below[-1].x*approached[-2].x < 0)


def _fixed(images, rims, tick, base):
    samples = {q: im for q, im in images.items() if -_BEFORE <= (q-tick)*base <= _AFTER}
    stamps = list(samples)
    if (tick not in samples or len(samples) < 19 or
            any(not .025 <= (b-a)*base <= .043 for a, b in zip(stamps, stamps[1:]))):
        return None
    if any(t not in rims for t in samples):
        return None
    grid = rims[stamps[0]]
    x, y, w = grid
    if not 49 <= w <= 110:
        return None
    series, copies = {}, {}
    last = None
    for q, image in samples.items():
        u, v, d = rims[q]
        if hypot(u-x, v-y) > .06*w or abs(d-w) > .08*w or image.shape != images[tick].shape:
            return None
        if last is not None and is_repeat(series[last], image):
            if (q-last)*base > .045:
                return None
            copies[q] = last
        else:
            series[q] = image
            last = q
    if tick not in series:
        return None
    early = [q for q in series if (q-tick)*base < -.165]
    if len(early) < 5:
        return None
    reference = np.median([series[q] for q in early], axis=0).astype(np.uint8)
    return series, copies, grid, reference, early


def _route(event, series, copies, rows, other, rims, grid, base):
    """Two scales must describe the same measured approach and departure."""
    path = {p[0]: Ball(*p) for p in event["path"]}
    stamps = list(series)
    index = stamps.index(event["pts"])
    center = path.get(event["pts"])
    if center is None or not -.13 <= center.y <= .45:
        return None
    if center.y > .18:
        index -= 1
    if not 4 <= index <= len(stamps)-7:
        return None
    before, cross, entered = stamps[index-1:index+2]
    approach = stamps[index-3:index]
    exit_at = next((i for i in range(index+3, len(stamps))
                    if stamps[i] in path and path[stamps[i]].y >= .95), None)
    if exit_at is None or exit_at > len(stamps)-3:
        return None
    exit_ticks = stamps[index+1:exit_at+1]
    route = approach + [cross] + exit_ticks
    if (any(not .022 < (q-p)*base < .075 for p, q in zip(route, route[1:])) or
            (exit_ticks[-1]-cross)*base > .32):
        return None
    path_ticks = [q for q in route if q in path]
    if any(q not in path for q in approach+exit_ticks):
        return None
    points = {q: lateral._project(path[q], rims[q], grid) for q in path_ticks}
    a, f, z = points[before], points[entered], points[exit_ticks[-1]]
    sign = 1 if z.x > 0 else -1
    if (not -.51 < a.y < -.16 or abs(a.x) > .23 or points[approach[0]].y > -.73
            or sign*points[approach[0]].x > -.31 or not .18 < f.y < .45
            or not .08 < sign*f.x < .43 or not .42 < sign*z.x < .91):
        return None
    ordered = list(points.values())
    # A slightly inflated box at the iron is possible. A different diameter
    # on the other side, or an unrelated restart at speed, is not a match.
    size = median(p.d for p in ordered[:3])
    outer = [p for p in ordered if p.pts not in (cross, entered)]
    if (any(not .83 < p.d/size < 1.17 for p in outer) or
            any(not .75 < p.d/size < 1.33 for p in ordered)):
        return None

    def speed(p, q):
        return hypot(q.x-p.x, q.y-p.y)/float((q.pts-p.pts)*base)

    initial = speed(ordered[0], a)
    if (initial <= 0 or not .40 < speed(a, f)/initial < 1.4
            or not .25 < speed(f, z)/initial < 1.25):
        return None
    for p, q in zip(ordered, ordered[1:]):
        dt = float((q.pts-p.pts)*base)
        if (not .022 <= dt <= .11 or not .8 < sign*(q.x-p.x)/dt < 10.
                or not 1.5 < (q.y-p.y)/dt < 14.):
            return None
    # Do not accept a reversal or a nearby unrelated track. A copied frame
    # cannot supply a missing observation on either side of the iron.
    rivals = []
    matches = []
    for view, seq in enumerate((rows, other)):
        data = dict(seq)
        if len(data) != len(seq) or [q for q in data if q in series] != stamps:
            return None
        for t in sorted(set(series) | set(copies)):
            if t not in data:
                return None
            q = copies.get(t, t)
            close = [p for p in data[t] if abs(p.x)-p.d/2 < 1.25 and -1.35-p.d/2 < p.y < 1.4+p.d/2]
            if any(p.pts != t or p.d <= 0 for p in close):
                return None
            if q not in route:
                if len(close) > 1 or any(t not in path or not lateral._agree(p, path[t]) or
                                         -.65 < p.y < .89 for p in close):
                    return None
                continue
            if q not in points:
                if close:
                    return None
                continue
            acceptable = [p for p in close if lateral._agree(p, path[q])]
            if len(acceptable) != 1:
                return None
            p = acceptable[0]
            if (not .36 < p.d < .68 or p.conf < (.13 if q in (cross, entered) else .32)
                    or (t != q and (t not in path or not lateral._agree(p, path[t])))):
                return None
            if len(close) > 1:
                if (not view or q != t or q not in (cross, entered) or len(close) != 2):
                    return None
                rival = next(b for b in close if b is not p)
                rivals.append((lateral._project(p, rims[t], grid),
                               lateral._project(rival, rims[t], grid), rival.compact()))
            if view and t == q:
                matches.append(p)
    if (len(matches) != len(points) or len(rivals) not in (0, 2)
            or any(not .39 < p.d < .69 for p in points.values())):
        return None
    seeds = [s for s in event["seeds"] if s["channel"] == "ball"][0]["evidence"]
    if copies.get(seeds[0][0], seeds[0][0]) >= copies.get(seeds[1][0], seeds[1][0]):
        return None
    for raw in seeds:
        anchor = Ball(*raw)
        original = copies.get(anchor.pts, anchor.pts)
        if original not in series or anchor.conf < .28:
            return None
        for t in {original, anchor.pts}:
            if (t not in path or not lateral._agree(anchor, path[t])
                    or not all(len([p for p in dict(seq)[t] if lateral._agree(anchor, p)]) == 1
                               for seq in (rows, other))):
                return None
    observed = approach + ([cross] if cross in path else [])
    tr = Transit(tuple(path[t] for t in observed), tuple(path[t] for t in exit_ticks),
                 True, corroboration=tuple(matches))
    return tr, (before, cross, entered), sign, points, rivals


def candidate(batch, rows, coverage, hoop):
    if len(batch) != 1 or not rows or not eligible(batch[0]):
        return False
    start, end = rows[0][0], rows[-1][0]
    return any(r["state"] == "sampled" and r["start"] <= start <= end < r["end"]
               and hoop in r["hoops"] for r in coverage)


def check(event, images, rims, rows, other, base):
    if not eligible(event) or not other:
        return None
    settled = _fixed(images, rims, event["pts"], base)
    if not settled:
        return None
    series, copies, grid, ref, early = settled
    result = _route(event, series, copies, rows, other, rims, grid, base)
    if not result:
        return None
    tr, times, sign, points, rivals = result
    audit = cords.verify(series, ref, grid, times, sign, points, rivals, base)
    if not audit:
        return None
    audit.update(references=early, copies=[[t, q] for t, q in copies.items()])
    return Witness(tr, dict(fast_exit=audit), True)
