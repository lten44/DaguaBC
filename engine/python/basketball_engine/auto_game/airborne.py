"""Reobserve a lost, already airborne ball before using any launch evidence."""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot, sqrt
from statistics import median

import numpy as np

from .contact import _pixels
from .events import Ball
from .flight import Arc, _arrival, localize
from .media import frames


@dataclass(frozen=True)
class Gap:
    left: int
    right: int
    before: tuple[Ball, ...]
    after: tuple[Ball, ...]
    challenge: Ball | None = None

    @property
    def anchors(self):
        return self.before[-3:] + self.after[:3]


def _gap(flights, pts, base, route):
    """Select without using a player, either by distance or by release score."""
    arrivals = [i for i, f in enumerate(flights) if _arrival(f, pts, base, route) is not None]
    if not route or len(arrivals) != 1:
        return None
    j, = arrivals
    final = flights[j]
    if final.contests or len(final.points) < 3:
        return None
    options = []
    for i, flight in enumerate(flights):
        if flight.contests or len(flight.points) < 9:
            continue
        challenge = None
        if i == j:
            holes = [k for k, (a, b) in enumerate(zip(flight.points, flight.points[1:]), 1)
                     if (b.pts-a.pts)*base > .19]
            if len(holes) != 1:
                continue
            k, = holes
            before, after = flight.points[:k], flight.points[k:]
        else:
            before, after = flight.points, final.points
            # A single isolated weak endpoint may request a reread. Neither
            # its position nor its diameter is allowed to define the crop.
            tail = before[-1]
            if (not flight.breaks and tail.conf < .12 and tail.y < -1.70 and
                    100 < (tail.pts-before[-2].pts)*base*1000 <= 190 and
                    190 < (after[0].pts-tail.pts)*base*1000):
                challenge, before = tail, before[:-1]
        if len(before) < 9 or len(after) < 3:
            continue
        a, b = before[-1], after[0]
        dt = float((b.pts-a.pts)*base)
        if (not .19 < dt <= .64 or a.y > -1.70 or b.y > -.80 or
                not .60 < b.d/a.d < 1.52 or not .8 < b.y-a.y < 19*dt or
                not 1. < abs(a.x-b.x) < 19*dt or abs(a.x) <= abs(b.x) or
                any(q.y <= p.y or (q.x-p.x)*(b.x-a.x) <= 0 or (q.pts-p.pts)*base > .081
                    for end in (before[-3:], after[:3]) for p, q in zip(end, end[1:]))):
            continue
        if any((q.pts-p.pts)*base > .19 for part in (before, after) for p, q in zip(part, part[1:])):
            continue
        options.append(Gap(i, j, tuple(before), tuple(after), challenge))
    return options[0] if len(options) == 1 else None


def _crop(video, sample, pad):
    x, y = min(p.x for p in sample), min(p.y for p in sample)
    side = round(max(max(p.x for p in sample)-x, max(p.y for p in sample)-y)+2*pad)
    left, top = round(x-pad), round(y-pad)
    if (not 112 <= side <= min(1248, video.width, video.height) or min(left, top) < 0
            or left+side > video.width or top+side > video.height):
        return None
    return left, top, side, side


def _projection(train, test, base, rim, *, complete=False):
    """Perspective flight with common depth factor for position and diameter.

    Estimate centre motion without diameter measurements. The observed scale
    must separately agree with the estimated depth on the airborne section.
    """
    x0, y0, w = rim

    def coords(seq):
        return np.array([[float((p.pts-train[0].pts)*base), (p.x-x0)/w,
                          (p.y-y0)/w, p.d/w] for p in seq]).T

    t, x, y, d = coords(train)
    matrix = np.vstack((np.column_stack((np.ones_like(t), t, -t*x, np.zeros((len(t), 3)))),
                        np.column_stack((np.zeros((len(t), 2)), -t*y, np.ones_like(t), t, t*t))))
    coeff, _, rank, sv = np.linalg.lstsq(matrix, np.r_[x, y], rcond=None)
    ax, bx, depth, ay, by, gravity = coeff
    # Only an entire measured ascent, apex and descent can use the longer
    # depth range. The short gap verifier retains its original limits.
    if (rank < 6 or sv[0] > 1e4*sv[-1] or not 1 < gravity < 38
            or not .63 < 1+depth*t[-1] < (2.1 if complete else 1.65)):
        return None
    u, a, b, diameter = coords(train + test)
    factor = 1+depth*u
    dx = (ax+bx*u)/factor-a
    dy = (ay+by*u+gravity*u*u)/factor-b
    error = np.hypot(dx, dy)/diameter
    scale = np.median(d*(1+depth*t))/(diameter*factor)
    # A rim occluding a ball close to arrival biases its apparent diameter.
    # Do not use the final contact silhouette as an airborne diameter test.
    air = scale[b < -.90]
    hold = error[len(train):]
    if (len(air) < 8 or np.median(abs(air-1)) > .11 or min(air) < .80 or max(air) > 1.24
            or np.median(hold) > .20 or max(hold) > .40 or max(error) > .40):
        return None
    stats = dict(depth=round(float(depth), 5), gravity=round(float(gravity), 5),
                 scale_error=round(float(np.median(abs(air-1))), 4),
                 median_error=round(float(np.median(hold)), 4), max_error=round(float(max(hold)), 4))
    if not complete:
        return stats

    def deviation(p: Ball):
        # A trajectory can disprove a release. It can never supply a ball.
        dt = float((p.pts-train[0].pts)*base)
        f = 1+depth*dt
        if dt < -.32 or f < .52 or p.d <= 0:
            return float("inf")
        u, v = (ax+bx*dt)/f, (ay+by*dt+gravity*dt*dt)/f
        return hypot(u*w+x0-p.x, v*w+y0-p.y)/p.d

    return stats, deviation


def _agree(a, b):
    return hypot(a.x-b.x, a.y-b.y) <= .20*min(a.d, b.d) and .76 <= a.d/b.d <= 1.32


def _crosscheck(primary, wider, sample, source, base, rim, *, challenge=None):
    """Check the two crops, unused native frames and original observations."""
    times = set(primary) | set(wider)
    if any(not _agree(primary[n], wider[n]) for n in primary.keys() & wider.keys()):
        return None
    reliable = [primary[n] for n in sorted(times) if n in primary and n in wider and
                min(primary[n].conf, wider[n].conf) >= .17 and max(primary[n].conf, wider[n].conf) >= .30]
    points = {p.pts: p for p in reliable}
    if any(p.pts not in points or not _agree(points[p.pts], p) for p in sample):
        return None
    lo, hi = sample[2].pts, sample[3].pts
    train = [p for p in reliable if p.pts in source]
    unused = [p for p in reliable if p.pts not in source and lo < p.pts < hi]
    if not unused and all(n in source for n in times):
        # If every native PTS was sampled, reserve alternating interior points.
        unused = [p for p in train if lo < p.pts < hi][::2]
        train = [p for p in train if p not in unused]
    if challenge:
        t = challenge.pts
        if (t not in points or not _agree(challenge, points[t]) or not _agree(challenge, wider[t])
                or not any(0 < (t-u)*base*1000 <= 45 for u in points)
                or not any(0 < (u-t)*base*1000 <= 45 for u in points)):
            return None
        if points[t] not in unused:
            unused.append(points[t])
            train = [p for p in train if p.pts != t]
    if (len(train) < 9 or len(unused) < 5 or
            {int(3*(p.pts-lo)/(hi-lo)) for p in unused} != {0, 1, 2}):
        return None
    sign = 1 if sample[-1].x > sample[0].x else -1
    for p, q in zip(reliable, reliable[1:]):
        dt = float((q.pts-p.pts)*base)
        if (not 0 < dt <= .060 or (q.x-p.x)*sign <= 0 or q.y <= p.y or
                hypot(q.x-p.x, q.y-p.y) > dt*max(22*rim[2], 32*p.d) or
                not .81 < p.d/q.d < 1.24):
            return None
    # Veto a switch even if a global fit could absorb a short kink.
    for a, p, q in zip(reliable, reliable[1:], reliable[2:]):
        u = (p.pts-a.pts)/(q.pts-a.pts)
        if hypot(p.x-a.x-u*(q.x-a.x), p.y-a.y-u*(q.y-a.y)) > .18*p.d:
            return None
    fit = _projection(train, unused, base, rim)
    if fit is None:
        return None
    return points, dict(fit=fit, held_out=[p.pts for p in unused],
                        measured=[p.compact() for p in reliable],
                        wider=[wider[p.pts].compact() for p in reliable])


def _measure(model, tools, video, scenes, gap):
    table = {r.pts: r for r in scenes}
    start, stop = gap.anchors[0].pts, gap.anchors[-1].pts
    if any(p.pts not in table for p in gap.anchors):
        return None
    interval = [t for t in table if start <= t <= stop]
    x, y, w = table[start].rim
    if any(hypot(a-x, b-y) > .08*w or abs(c-w) > .08*w
           for a, b, c in (table[t].rim for t in interval)):
        return None
    sample = [Ball(p.pts, *_pixels(p, table[p.pts].rim), p.conf) for p in gap.anchors]
    side = median(table[t].rim[2] for t in interval)
    crops = [_crop(video, sample, pad*side) for pad in (1.34, 2.25)]
    if None in crops:
        return None
    grids = []
    for (left, top, width, height), size in zip(crops, (512, 640)):
        observed = {}
        for f in frames(tools, video, start, stop+1, crop=(left, top, width, height), width=4096):
            rows = [b for b in model.objects(f.image, size=size)[0] if b.conf >= .12
                    and .17*w < sqrt(b.w*b.h) < 1.64*w and .48 < b.w/b.h < 2.1]
            if len(rows) > 1:
                return None
            if rows:
                p, = rows
                observed[f.pts] = Ball(f.pts, p.x+left, p.y+top, sqrt(p.w*p.h), p.conf)
        grids.append(observed)
    challenge = gap.challenge
    if challenge:
        if challenge.pts not in table:
            return None
        challenge = Ball(challenge.pts, *_pixels(challenge, table[challenge.pts].rim), challenge.conf)
    audit = _crosscheck(*grids, sample, table, video.base, (x, y, w), challenge=challenge)
    if audit is None:
        return None
    points, proof = audit
    if challenge:
        proof["weak_endpoint"] = challenge.compact()
    lo, hi = gap.before[-1].pts, gap.after[0].pts
    left, top, width, height = crops[1]
    for n in interval:
        for p in table[n].balls:
            if (.12 <= p.conf and .17*w < p.d < 1.64*w and left <= p.x <= left+width
                    and top <= p.y <= top+height and (n not in points or not _agree(points[n], p))):
                return None
    for n, p in points.items():
        if lo <= n <= hi:
            near = min(interval, key=lambda q: abs(q-n))
            if (abs(n-near)*video.base > .045 or
                    any(o.box.conf >= .15 and o.box.l-p.d <= p.x <= o.box.r+p.d and
                        o.box.t-p.d <= p.y <= o.box.b+p.d for o in table[near].people)):
                return None
    added = []
    for n in interval:
        if lo < n < hi and n in points and n not in proof["held_out"]:
            u, v, a = table[n].rim
            p = points[n]
            added.append(Ball(n, (p.x-u)/a, (p.y-v)/a, p.d/a, p.conf))
    line = [gap.before[-1], *added, gap.after[0]]
    if len(added) < 3 or any((q.pts-p.pts)*video.base > .091 for p, q in zip(line, line[1:])):
        return None
    return added, dict(proof, crops=list(map(list, crops)), gap=[lo, hi],
                       anchors=[p.compact() for p in sample], added=[p.pts for p in added])


def reobserve(model, tools, video, scenes, tracks, pts, route, flights, initial):
    if (initial.reason not in ("no_departure", "interrupted_flight") or len(initial.choices) > 1 or
            any(initial.diagnostics.get(k) for k in ("disputed_hold", "competing_ball"))):
        return None
    gap = _gap(flights, pts, video.base, route)
    if gap is None:
        return None
    audit = _measure(model, tools, video, scenes, gap)
    if not audit:
        return None
    added, proof = audit
    revised = [f for i, f in enumerate(flights) if i not in (gap.left, gap.right)]
    merged = Arc([*gap.before, *added, *gap.after],
                 breaks=[pair for i in sorted({gap.left, gap.right}) for pair in flights[i].breaks
                         if pair != (gap.before[-1].pts, gap.after[0].pts)])
    revised.append(merged)
    result = localize(scenes, tracks, pts, video.base, route=route, flights=revised)
    p = result.selected
    if (not p or p.ball != len(revised)-1 or len(result.choices) != 1 or
            len(p.held) < 3 or len(p.depart) < 3 or p.score < .86 or
            any(u.key != p.key or u.pts != p.pts for u in initial.choices) or
            p.depart[-1] >= gap.before[-1].pts or p.arrival < gap.after[0].pts):
        return None
    return result, revised, dict(proof, baseline=initial.reason, stage="verified_airborne")
