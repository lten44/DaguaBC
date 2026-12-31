"""A single fast rim visit can break a velocity-based track at the iron.

The extra detector pass must see the same isolated visit on every exposure.
Do not repair the tracker or alter any competing events. The trajectory on
each side and the measured ordering of ball, rail and net must all agree.
"""
from __future__ import annotations

from copy import deepcopy
from math import hypot

from . import lateral, launch_trace, swing_pixels
from .events import crossings, paths
from .media import frames
from .passage import Transit, Witness
from .vision import Box, is_repeat


def eligible(visit, rows, info, coverage, maps, changes, base):
    e = visit.event
    if (visit.rebound or e["id"] != visit.seed or e["result"] != "review"
            or e["reason"] != "no_crossing" or e["path"] or e["conflicts"]
            or e["channels"] != ["ball"] or e["hoop"] != info["id"]
            or any(e.get(k) for k in ("passage", "shot_anchor", "projection", "launch_probe"))
            or len(e["seeds"]) != 1 or e["seeds"][0].get("hold")
            or not e["pixels"] or any(p["direction"] != "unknown" for p in e["pixels"])
            or not info["competition_ready"] or info.get("conflicts") or info.get("rim_checks")
            or not 30 <= len(rows) <= 54):
        return False
    times = [t for t, _ in rows]
    lo, hi = times[0], times[-1]
    if (not .46 <= (visit.contact-lo)*base <= .75 or not .43 <= (hi-visit.contact)*base <= .75
            or any(not .025 <= (b-a)*base <= .043 for a, b in zip(times, times[1:]))
            or any(a <= hi and b >= lo for a, b, _ in changes)):
        return False
    # A distant basket may disappear from the frame. The target must remain
    # unambiguously covered at every instant, including the boundary.
    cursor = lo
    for row in coverage:
        if row["end"] <= lo or row["start"] > hi:
            continue
        if (row["start"] > cursor or row["state"] != "sampled" or row["epoch"] != e["epoch"]
                or e["hoop"] not in row["hoops"]):
            return False
        cursor = row["end"]
    if cursor <= hi:
        return False
    origin = Box(*e["box"])
    for h in maps.values():
        if (h["id"] == info["id"] or h["epoch"] != e["epoch"]
                or h["start"] > hi or h["verified"] < lo):
            continue
        prior = next((r for r in reversed(h["roi_updates"]) if r[0] <= lo), None)
        nearby = ([prior] if prior else [])+[r for r in h["roi_updates"] if lo < r[0] <= hi]
        if not nearby or any(origin.distance(Box(*coords)) < 3*max(origin.w, Box(*coords).w)
                             for _, *coords in nearby):
            return False
    after = [v for t, ps in rows if t > visit.contact and (t-visit.contact)*base < .44 for v in ps]
    return any(abs(p.x) > 1. and 0 < p.y < .55 for p in after)


def _duplicates(images, grids, base):
    """Require the detector evidence on both copies, then try either timestamp."""
    series, copies = {}, {}
    last = None
    for t, im in images.items():
        if last is not None and is_repeat(series[last], im):
            if (t-last)*base > .045:
                return None
            for g in grids:
                if len(g[t]) != len(g[last]) or any(
                        hypot(p.x-q.x, p.y-q.y) > .06*min(p.d, q.d) or not .9 < p.d/q.d < 1.12
                        for p, q in zip(g[t], g[last])):
                    return None
            copies[t] = last
        else:
            series[t] = im
            last = t
    return series, copies


def _chain(main, other, images, rims, cross, base):
    times = list(images)
    if (not times or times != [t for t, _ in main] or times != [t for t, _ in other]
            or any(not .025 <= (b-a)*base <= .043 for a, b in zip(times, times[1:]))):
        return None
    fixed = rims[times[0]]
    grids = []
    for data in (main, other):
        grid = {}
        for t, ps in data:
            if any(p.pts != t or p.d <= 0 for p in ps):
                return None
            # Only a box entirely below this native patch may be out of play.
            live = []
            for p in ps:
                q = lateral._project(p, rims[t], fixed)
                if q.y-.5*q.d <= 2.10:
                    live.append(p)
            if len(live) > 1 or any(not .40 <= p.d <= .70 for p in live):
                return None
            grid[t] = live
        grids.append(grid)
    data = _duplicates(images, grids, base)
    if not data:
        return None
    series, copies = data
    if cross not in series or cross in copies.values():
        return None
    start = next((t for t in times if grids[0][t]), None)
    if start is None or start >= cross or start not in series:
        return None
    # A conflict caused by two timestamps on one image must disappear with
    # either representative. Preserve conflicts from distinct images.
    for omit in (set(copies), set(copies.values())):
        for g in grids:
            traces = paths([(t, ps) for t, ps in g.items() if t not in omit], base, gap=.15)
            if (len(traces) != 2 or any(tr.conflicts for tr in traces) or crossings(traces, base)
                    or traces[0].points[-1].pts != cross or traces[1].points[0].pts <= cross):
                return None
    pairs, raw = {}, {}
    for t in times:
        if t < start:
            if any(p.y > -1.4 for p in grids[1][t]):
                return None
            continue
        ps = [p for g in grids for p in g[t]]
        if (len(ps) != 2 or not lateral._agree(*ps) or min(p.conf for p in ps) < (.14 if t == cross else .32)
                or max(p.conf for p in ps) < .40):
            return None
        if t in series:
            raw[t] = ps
            pairs[t] = [lateral._project(p, rims[t], fixed) for p in ps]
    ticks = list(pairs)
    i = ticks.index(cross)
    if (i < 3 or len(ticks)-i < 11 or any(not .023 <= (v-u)*base <= .075 for u, v in zip(ticks, ticks[1:]))):
        return None
    side = 1 if pairs[ticks[-1]][0].x > 0 else -1
    for seq in zip(*pairs.values()):
        u, v, z = seq[i-1:i+2]
        if (seq[0].y > -1. or not -.62 < u.y < -.25 or not -.23 < side*v.x < -.05
                or abs(v.y) > .12 or not .23 < z.y < .44 or not .09 < side*z.x < .31
                or side*seq[-1].x < 1.6 or seq[-1].y < 1.2):
            return None
        peak = min(range(i+3, len(seq)), key=lambda j: seq[j].y)
        if (not .15 <= (seq[peak].pts-cross)*base <= .39 or not .01 < seq[peak].y < .22
                or side*seq[peak].x < .8 or seq[i+2].y-seq[peak].y < .16):
            return None
        for j, (a, b) in enumerate(zip(seq, seq[1:]), 1):
            across, down = side*(b.x-a.x), b.y-a.y
            if (hypot(across, down) > 1.23*min(a.d, b.d) or
                    (j <= i and (not -.53 < across < -.045 or not .18 < down < .56)) or
                    (j == i+1 and not .20 < across < .48) or
                    (j == i+2 and (not .12 < across < .42 or abs(down) > .14)) or
                    (j > i+2 and (not .025 < across < .25 or not -.15 < down < .39 or
                                  (j <= peak and down > .065) or (j > peak and down < -.03)))):
                return None
    return series, copies, pairs, raw, side


def inspect(main, other, images, rims, grid, cross, base):
    chain = _chain(main, other, images, rims, cross, base)
    if not chain:
        return None
    series, copies, pairs, raw, side = chain
    evidence = swing_pixels.verify(images, series, pairs, grid, cross, side, base)
    if not evidence:
        return None
    fixed = rims[min(rims)]
    evidence.update(copies=sorted(copies.items()), rim=list(fixed),
                    origin=[fixed[0]-grid[0], fixed[1]-grid[1]])
    outside = next(t for t, ps in pairs.items() if t > cross and side*ps[0].x > 1.35)
    tr = Transit(tuple(p for t, (p, _) in raw.items() if t <= cross),
                 tuple(p for t, (p, _) in raw.items() if t >= outside), True,
                 tuple(p for t, (p, _) in raw.items() if cross < t < outside),
                 tuple(q for _, q in raw.values()))
    return Witness(tr, {"net_swing": evidence})


def check(rows, other, rim_at, probe, tools, video, tick):
    if (not video.square or not rows or not other or not probe or probe["rebound"]
            or len(rows) > 54 or [t for t, _ in rows] != [t for t, _ in other]):
        return None
    stamps = [t for t, _ in rows]
    rims = {t: rim_at(t) for t in stamps}
    x, y, w = rims[stamps[0]]
    if not 48 <= w <= 96 or any(hypot(a-x, b-y) > .06*w or abs(d-w) > .06*w for a, b, d in rims.values()):
        return None
    left, top = 2*round((x-2.5*w)/2), 2*round((y-2.6*w)/2)
    width, height = 2*round(2.5*w), 2*round(2.33*w)
    if (min(left, top) < 0 or left+width > video.width or top+height > video.height
            or width*height*len(rows)*3 > 30*1024**2):
        return None
    images = {}
    for f in frames(tools, video, stamps[0], stamps[-1]+1, width=4096, crop=(left, top, width, height)):
        if len(images) % 10 == 0:
            tick()
        if len(images) >= len(stamps) or f.pts != stamps[len(images)]:
            return None
        images[f.pts] = f.image
    return inspect(rows, other, images, rims, (x-left, y-top, w), probe["contact"], video.base)


def attach(e, events, witness, base):
    """Keep the measured proposal ID and its earlier release-only lookup."""
    if (e["result"] != "review" or e["reason"] != "no_crossing" or e["path"] or e["conflicts"]
            or e.get("passage") or e.get("projection") or e.get("shot_anchor")
            or any(other is not e and abs((other["pts"]-witness.transit.contact.pts)*base) <= .70
                   for other in events)):
        return
    probe = e.get("launch_probe")
    if probe and (not launch_trace.isolated(e, events, base) or probe["seed"] != e["id"]
                  or probe["rebound"] or probe["contact"] != witness.transit.contact.pts):
        return
    passage = witness.evidence()
    passage.update(previous=e["reason"], original=deepcopy(e))
    e.update(result="likely", reason="lateral_passage", passage=passage)
