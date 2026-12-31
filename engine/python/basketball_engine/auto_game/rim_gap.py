"""Corroborate a single hidden crossing before extending a visible straight exit.

A short loss of the ball and a real reversal share a diagnostic code. Never
promote either on a second detector's vote. Both measured paths must agree
up to and after the missing exposure, and the uncovered net must react.
"""
from __future__ import annotations

from dataclasses import replace
from math import hypot
from statistics import median
from types import SimpleNamespace

import cv2
import numpy as np

from . import cords, lateral, net_swing, passage, silhouette, weave
from .depth import _heat
from .events import Ball, paths
from .media import frames


def _outlet(rows, base):
    routes = passage.transits(rows, base)
    if len(routes) != 1:
        return None
    tr, = routes
    if tr.lateral or tr.dwell or tr.corroboration or tr.lead_in:
        return None
    last = tr.exit[-1]
    # The normal exit crop terminates at 2.25 rim widths. Only a measured
    # continuation below it, still within the native image, can add time.
    following = next((ps for t, ps in rows if t > last.pts), [])
    if len(following) != 1:
        return None
    p, = following
    if (not 0 < (p.pts-last.pts)*base <= .045 or not 2.25 < p.y <= 2.5
            or not .14 < p.y-last.y < .52 or p.conf < .50 or abs(p.x-last.x) > .11
            or not .8*last.d < p.d < 1.24*last.d):
        return None
    return replace(tr, exit=(*tr.exit, p))


def pair(event, main, other, base):
    ticks = [t for t, _ in main]
    if (event["result"] != "review" or event["reason"] != "gap_or_reversal"
            or event["conflicts"] or not event["path"] or event.get("passage")
            or "ball" not in event["channels"] or any(s.get("hold") for s in event["seeds"])
            or any(p["direction"] not in ("unknown", "center") for p in event["pixels"])
            or not 30 <= len(main) <= 65 or ticks != [t for t, _ in other]
            or any(not .025 <= (b-a)*base <= .043 for a, b in zip(ticks, ticks[1:]))
            or any(p.pts != t or p.d <= 0 for src in (main, other) for t, ps in src for p in ps)):
        return None
    a, b = _outlet(main, base), _outlet(other, base)
    if not a or not b:
        return None
    start = a.approach[0].pts
    before, after, end = a.contact.pts, event["pts"], a.exit[-1].pts
    gap = [t for t in ticks if before < t < after]
    if (not .095 < (after-before)*base <= .125 or not gap
            or not -.35 < a.contact.y < -.14 or end <= after
            or not .55 <= (gap[0]-ticks[0])*base <= .95 or (ticks[-1]-end)*base < .16
            or any([p.pts for p in seq] != [p.pts for p in peer] for seq, peer in
                   ((a.approach, b.approach), (a.exit, b.exit)))):
        return None
    route = [p for t, ps in main if start <= t <= end for p in ps]
    if (not route or [p.compact() for p in route] !=
            [r for r in event["path"] if start <= r[0] <= end]):
        return None
    lead = []
    for src in (main, other):
        carrier = [s for s in paths(src, base, gap=.15) if s.points[-1].pts == end
                   and s.points[0].pts <= start and not s.conflicts]
        if len(carrier) != 1:
            return None
        lead.append({p.pts: p for p in carrier[0].points if p.pts < start})
    paired = {}
    for (t, left), (_, right) in zip(main, other):
        if t in gap:
            # Neither a second ball nor a low-confidence alias of plausible
            # ball size may be substituted for the missing primary sample.
            if left or len(right) > 1 or any(p.conf >= .10 or p.d < .74 or p.d > 1.15
                                            or hypot(p.x, p.y) > .40 for p in right):
                return None
        elif start <= t <= end:
            if len(left) != 1 or len(right) != 1:
                return None
            p, q = left[0], right[0]
            if (hypot(p.x-q.x, p.y-q.y) > .105 or not .81 < p.d/q.d < 1.25
                    or any(r.conf < .35 or abs(r.x) > .31 or not .36 < r.d < .67 for r in (p, q))):
                return None
            paired[t] = p, q
        elif t < start and any(abs(p.x) < 1.3 and -.70 <= p.y < 1.6 for p in left+right):
            if (len(left) != 1 or len(right) != 1 or left[0] != lead[0].get(t)
                    or right[0] != lead[1].get(t) or min(abs(left[0].x), abs(right[0].x)) < .56
                    or hypot(left[0].x-right[0].x, left[0].y-right[0].y) > .10):
                return None
        elif any(p.conf >= .20 and abs(p.x) < .87 and -.60 <= p.y < 1.6 for p in left+right):
            return None
    if after not in paired or not .14 < paired[after][0].y < .37:
        return None
    # A coarse trigger can be linked by just one close timestamp. Both
    # ends of *each* such trigger must be on this same measured descent.
    triggers = [s for s in event["seeds"] if s["channel"] == "ball"]
    if not triggers or any(s["channel"] not in ("ball", "motion") for s in event["seeds"]):
        return None
    for s in triggers:
        evidence = s.get("evidence", ())
        if len(evidence) != 2:
            return None
        u, v = (Ball(*p) for p in evidence)
        if not (u.pts < v.pts and u.y < v.y and s["pts"] in (u.pts, v.pts)):
            return None
        for p in (u, v):
            if (p.pts not in paired or p.conf < .18 or
                    any(not .78*q.d < p.d < 1.28*q.d or hypot(p.x-q.x, p.y-q.y) > .24*q.d
                        for q in paired[p.pts])):
                return None
    return a, gap, paired, event["pixels"]


def _order(images, refs, grid, dx, dy, paired, points, hidden):
    """The near rail remains over this ball and the rear rail reappears.
    Require a strand over the shrinking disk and two further links as it exits.
    """
    w = grid[2]
    upper, before, after, below, _ = points
    anchors = {}
    common, strands = None, None
    for t in hidden:
        times = [before, t, after, below]
        for ref in refs:
            centers = cords.footprints(images, ref, dx, dy, w, times, {q: pair[0] for q, pair in paired.items()})
            if not centers:
                return None
            (_, a, h, first), (_, u, v, size), (_, b, j, low), (_, c, k, _) = centers
            if (not -.46 < h < -.18 or not -.105 < v < .15 or not .14 < j < .43
                    or not .11 < j-v < .41 or not .10 < k-j < .35 or not .15 < v-h < .52
                    or abs(u) > .19 or max(abs(a-u), abs(u-b), abs(b-c)) > .15
                    or not .50*first < size < 1.22*first or not .47*low < size < .90*low):
                return None
            check = cords._thread(images, ref, grid, [upper, t, after], centers[1])
            if not check:
                return None
            visible = set(check["visible"])
            wires = set(check["strands"])
            common = visible if common is None else common & visible
            strands = wires if strands is None else strands & wires
            if len(common) < .08*w or not strands:
                return None
            # During the approach the ball first changes the top edge.
            # As it goes behind that edge the change must shift to the rear.
            lip, back = check["rails"]
            cols = sorted(visible)
            def band(stamp, row):
                change = cv2.absdiff(images[stamp][row-1:row+2, cols], ref[row-1:row+2, cols])
                return float(np.median(change.max(axis=2)))
            entry = band(before, back)
            if (entry < 8 or band(before, lip) < entry+3 or band(t, back) < band(t, lip)+5
                    or band(after, back) >= entry):
                return None
            for stamp, cx, cy, _ in centers:
                if stamp in anchors and hypot(cx-anchors[stamp][0], cy-anchors[stamp][1]) > .045:
                    return None
                anchors[stamp] = (cx, cy)
    return anchors, sorted(common), sorted(strands)


def _obscured(im, refs, zone, width):
    # An overlapping object can lie partly inside the measured ball mask.
    # Reject solid changes inconsistent with the ball, including coloured
    # objects that are neither neutral nor redder than both other channels.
    change = np.minimum(*(cv2.absdiff(im, ref).max(axis=2) for ref in refs))
    b, g, r = cv2.split(im.astype(np.int16))
    other = (change > 20) & ((r-b < 28) | (r-g <= 9)) & zone
    return cv2.distanceTransform(other.astype(np.uint8), cv2.DIST_L2, 5).max() >= .095*width


def _verify_images(images, refs, grid, pairs, anchors, points, hidden, end):
    """Check foreground independently, including the unobserved detector sample."""
    x, y, w = grid
    upper, before, after, below, free = points
    yy, xx = np.indices(refs[0].shape[:2])
    dx, dy = (xx-x)/w, (yy-y)/w
    # Keep the full sides at the basket. Well below the net the guard
    # follows the central outlet so players on its flanks cannot look like
    # a second ball. Additional detector observations veto the entire crop.
    core = (abs(dx) < 1.15) & (dy > -1.) & (dy < 2.65) & ((dy < 1.65) | (abs(dx) < .90))
    rim = (abs(dx) < .65) & (dy > -.38) & (dy < .90)
    net = (abs(dx) < .32) & (dy > .25) & (dy < .84)
    diameter = median(p.d for p, _ in pairs.values())
    center = (abs(dx) < .85) & (dy > -.48) & (dy < 1.)
    links = []
    for t, im in images.items():
        if t <= hidden[-1] and cv2.absdiff(im, refs[0]).max(axis=2)[net].mean() > 5:
            return None
        if t < upper:
            continue
        if _obscured(im, refs, center, w):
            return None
        heat = np.minimum(*(_heat(im, ref) for ref in refs))
        b, g, r = cv2.split(im.astype(np.int16))
        warm = (heat > .37) & (r-b > 26) & (r-g > 9)
        dist = cv2.distanceTransform(warm.astype(np.uint8), cv2.DIST_L2, 5)
        solid = dist > .045*w
        if t > end:
            if (solid & core & (dy < 1.83)).sum() > .009*w*w or not weave._clear(im, refs, heat, rim, w):
                return None
            continue
        p = pairs[t][0] if t in pairs else None
        u, v = anchors[t] if t in anchors else (p.x, p.y)
        radius = np.hypot(dx-u, dy-v)
        support = core & solid & (radius < .39)
        if ((core & solid & ~support).sum() > .004*w*w or support.sum() < .038*w*w
                or dist[support].max() < .098*w or hypot(dx[support].mean()-u, dy[support].mean()-v) > .12
                or not weave._clear(im, refs, heat, rim & (radius > .38), w)):
            return None
        if before <= t <= free:
            strength = cords._on_ball(im, SimpleNamespace(x=u, y=v), dx, dy, w, diameter)
            if strength is None or (before < t < free and strength < .005) or (
                    t in (before, free) and strength > .003):
                return None
            links.append([t, round(strength, 5)])
    return links


def _agree(profiles, pairs, anchors, rims, fixed):
    """Audit the actual component coordinates in both crops, not just 'center' labels."""
    for profile in profiles:
        traces = profile.get("evidence", {})
        if profile["direction"] == "unknown" and not traces:
            continue
        if (profile["direction"] != "center" or set(traces) != {"center"}
                or len(traces["center"]) != 3):
            return False
        last = None
        for t, u, v, _ in traces["center"]:
            if (last is not None and t <= last) or t not in rims or t not in pairs and t not in anchors:
                return False
            last = t
            p = lateral._project(Ball(t, u, v, 0., 0.), rims[t], fixed)
            if t in anchors and hypot(p.x-anchors[t][0], p.y-anchors[t][1]) > .12:
                return False
            if any(hypot(p.x-q.x, p.y-q.y) > .26*q.d for q in pairs.get(t, ())):
                return False
    return True


def inspect(raw, main, other, images, rims, grid, base, *, extra_profiles=()):
    tr, gap, pairs, profiles = raw
    ticks = list(images)
    before, end = tr.contact.pts, tr.exit[-1].pts
    if (not ticks or ticks != [t for t, _ in main] or ticks != [t for t, _ in other]
            or not all(t in rims for t in ticks)):
        return None
    distinct = net_swing._duplicates(images, [dict(main), dict(other)], base)
    if not distinct:
        return None
    series, copies = distinct
    if gap[0] in copies or any(copies.get(t) != gap[0] for t in gap[1:]):
        return None
    fixed = rims[ticks[0]]
    pairs = {t: tuple(lateral._project(p, rims[t], fixed) for p in pair) for t, pair in pairs.items()}
    stamps = [t for t in pairs if t in series]
    if (before not in stamps or stamps.index(before) < 4 or len(stamps)-stamps.index(before) < 7
            or end not in stamps):
        return None
    i = stamps.index(before)
    points = stamps[i-1:i+4]
    for track in zip(*(pairs[t] for t in stamps)):
        for p, q in zip(track, track[1:]):
            if (not .012 < q.y-p.y < (.69 if p.pts == before else .49)
                    or abs(q.x-p.x) > .14 or not .8 < p.d/q.d < 1.23):
                return None
    cross = gap[0]
    windows = [[im for t, im in series.items() if lo <= (t-cross)*base <= hi]
               for lo, hi in ((-.67, -.39), (-.37, -.16))]
    if min(map(len, windows)) < 5:
        return None
    refs = [np.median(group, axis=0).astype(np.uint8) for group in windows]
    scope = {t: im for t, im in images.items() if -.52 <= (t-cross)*base and (t-end)*base < .18}
    lock = weave._locked(scope, refs[0], grid, tr.approach[0].pts)
    if not lock:
        return None
    x, y, w = grid
    yy, xx = np.indices(refs[0].shape[:2])
    order = _order(images, refs, grid, (xx-x)/w, (yy-y)/w, pairs, points, gap)
    if not order:
        return None
    anchors, common, strands = order
    if not _agree([*profiles, *extra_profiles], pairs, anchors, rims, fixed):
        return None
    links = _verify_images(scope, refs, grid, pairs, anchors, points, gap, end)
    if not links:
        return None
    gray = {t: silhouette.patch(im, grid) for t, im in images.items()}
    if any(p is None for p in gray.values()):
        return None
    # Mesh measurements and control masks share the static crop. Preserve
    # the original per-frame detector route in the returned witness.
    fixed_rows = {t: [lateral._project(p, rims[t], fixed) for p in row] for t, row in main}
    proofs = []
    for skip in (set(copies), set(copies.values())):
        unique = replace(tr, approach=tuple(pairs[p.pts][0] for p in tr.approach if p.pts not in skip),
                         exit=tuple(pairs[p.pts][0] for p in tr.exit if p.pts not in skip))
        if unique.contact.pts != before or unique.exit[-1].pts != end:
            return None
        proof = passage.response([(t, im) for t, im in gray.items() if t not in skip],
                                 unique, base, fixed_rows)
        if not proof:
            return None
        proofs.append(proof)
    centers = [[t, round(u, 5), round(v, 5)] for t, (u, v) in sorted(anchors.items())]
    local = lateral._project(Ball(before, *anchors[before], 0., 0.), fixed, rims[before])
    proof = dict(contact_local=[before, round(local.x, 5), round(local.y, 5)], fixed=list(fixed),
                 at_contact=list(rims[before]), missing=gap, copies=sorted(copies.items()),
                 visible=common, strands=strands, centers=centers, links=links,
                 registration=lock, end=end, late=proofs[1],
                 paired=[[p.compact(), q.compact()] for p, q in pairs.values()])
    return passage.Witness(tr, dict(**proofs[0], rim_gap=proof))


def check(events, main, other, rim_at, coverage, tools, video, tick, *, extra_profiles=()):
    if len(events) != 1 or not video.square or not other:
        return None
    event, = events
    raw = pair(event, main, other, video.base)
    if not raw:
        return None
    stamps = [t for t, _ in main]
    cursor = stamps[0]
    for row in coverage:
        if row["end"] <= stamps[0] or row["start"] > stamps[-1]:
            continue
        if (row["start"] > cursor or row["state"] != "sampled" or row["epoch"] != event["epoch"]
                or event["hoop"] not in row["hoops"]):
            return None
        cursor = row["end"]
    if cursor <= stamps[-1]:
        return None
    rims = {t: rim_at(t) for t in stamps}
    x, y, w = rims[stamps[0]]
    if not 48 <= w <= 96 or any(hypot(a-x, b-y) > .065*w or abs(d-w) > .06*w for a, b, d in rims.values()):
        return None
    size = 6*round(w)
    left, top = (2*round((v-size/2)/2) for v in (x, y))
    if (min(left, top) < 0 or left+size > video.width or top+size > video.height
            or size*size*len(stamps)*3 > 32 << 20):
        return None
    images = {}
    for frame in frames(tools, video, stamps[0], stamps[-1]+1, crop=(left, top, size, size)):
        if len(images) % 10 == 0:
            tick()
        if len(images) >= len(stamps) or stamps[len(images)] != frame.pts:
            return None
        images[frame.pts] = frame.image
    return inspect(raw, main, other, images, rims, (x-left, y-top, w), video.base,
                   extra_profiles=extra_profiles)


def entrance(event):
    """Return the last real approach observation, never the weak competing lid box."""
    proof = event.get("passage") or {}
    short = proof.get("mesh", {}).get("rim_gap")
    if (not short or event["result"] != "likely" or event["reason"] != "net_passage"
            or proof.get("previous") != "gap_or_reversal" or event["conflicts"]
            or not proof.get("approach") or not proof.get("exit") or not short.get("missing")
            or not short.get("visible") or not short.get("strands") or not short.get("late")):
        return None
    end, after = proof["contact"], event["pts"]
    gap = short["missing"]
    seen = {r[0] for r in event["path"]}
    if (end not in seen or after not in seen or proof["approach"][-1][0] != end
            or proof["exit"][-1][0] != short["end"] or any(t in seen or not end < t < after for t in gap)
            or any(dict(short["copies"]).get(t) != gap[0] for t in gap[1:])):
        return None
    centers = short["centers"]
    if ([p[0] for p in centers[:-1]] != [end, *gap, after]
            or any(abs(x) > .19 or not -.105 < y < .15 for _, x, y in centers[1:-2])):
        return None
    local = short.get("contact_local")
    fixed, rim = short.get("fixed"), short.get("at_contact")
    if not local or local[0] != end or not fixed or not rim or min(fixed[2], rim[2]) <= 0:
        return None
    projected = lateral._project(Ball(*local, 0., 0.), rim, fixed)
    if hypot(projected.x-centers[0][1], projected.y-centers[0][2]) > .0001:
        return None
    return end, tuple(local[1:])
