"""A bounded challenge for a measured descent with an under-observed exit."""
from __future__ import annotations

from dataclasses import replace
from math import hypot

from .depth import pixels
from .events import crossings, normalized, paths
from .media import frames
from .passage import NetWindow


def _clear(observed):
    for step in observed:
        if step.reason not in {"no_exit", "gap_or_reversal", "weak_observation", "weak_exit", "observed_descent"}:
            return False
        if step.result == "outside" or any(q.y < p.y-.11 for p, q in zip(step.route, step.route[1:])):
            return False
    return True


def _independent(rows, tr):
    """Do not borrow an exit after a reversal, a rival or a traveller on the side."""
    a, z = tr.contact, tr.exit[0]
    for t, obs in rows:
        if t < tr.approach[0].pts or t > tr.exit[-1].pts:
            continue
        near = [p for p in obs if abs(p.x) < 1.46 and -1.48 < p.y < 1.88 and
                .20 < p.d < .90 and p.conf >= .16]
        if len(near) > 1:
            return False
        if a.pts < t < z.pts and any(
                abs(p.x) > .46 or p.y < a.y-.15 or p.y > z.y+.16 for p in near):
            return False
    return True


def matching(seq, rows):
    return sum(any(q.conf >= .17 and hypot(p.x-q.x, p.y-q.y) <= .2*min(p.d, q.d)
                   and .70 < p.d/q.d < 1.4 for q in rows.get(p.pts, ())) for p in seq if p.conf >= .17)


def _clipped(t):
    return -.36 <= t.y < -.25 and abs(t.x) <= .16 and .36 <= t.d <= .62 and t.conf >= .30


def _partial(t, alt):
    """Only an exposed upper part of the ball, never a lateral disagreement."""
    return _clipped(t) and any(
        q.pts == t.pts and q.conf >= .30 and abs(t.x-q.x) <= .06 and
        1.15*t.d <= q.d <= min(1.55*t.d, .78) and t.y < q.y <= .04 and
        abs((q.y-.5*q.d)-(t.y-.5*t.d)) < .14
        for q in alt.approach)


def eligible(tr, primary, secondary, observed, group, base):
    if (tr.lateral or tr.corroboration or abs(tr.contact.x) > .18 or
            not (-.25 <= tr.contact.y <= .10 or _clipped(tr.contact)) or
            not .075 <= (tr.exit[0].pts-tr.contact.pts)*base <= .42 or
            max(abs(q.x) for q in tr.exit) > .40 or len(tr.exit) < 4 or len(group) > 3 or
            any(s.hold or s.channel not in ("motion", "ball", "gap") for s in group) or
            not _clear(observed) or len(primary) > 110 or
            any(not _independent(rows, tr) for rows in (primary, secondary))):
        return False
    grid = dict(primary)
    return matching(tr.approach, grid) >= 4 and matching(tr.exit, grid) < 2


def common_seeds(group, tr, secondary, third, base):
    """Require two distinct crop observations at every coarse ball sample."""
    a, z = tr.contact.pts, tr.exit[0].pts
    if not group or sum(s.channel == "motion" for s in group) > 1:
        return False
    for s in group:
        if s.channel == "motion":
            if (len(s.evidence) != 3 or abs(s.pts-a)*base > .20 or
                    abs(s.evidence[0][0]-a)*base > .13 or
                    abs(s.evidence[2][0]-z)*base > .14):
                return False
            continue
        if s.channel not in {"ball", "gap"} or len(s.evidence) != 2:
            return False
        for t, x, y, d, _ in s.evidence:
            if (not -.27 <= (t-a)*base or t > tr.exit[-1].pts or
                    any(sum(q.conf >= .14 and .68 <= q.d/d <= 1.48 and
                            hypot(q.x-x, q.y-y) <= .20 for q in grid.get(t, ())) != 1
                        for grid in (secondary, third))):
                return False
    return True


def check(model, tools, video, lo, hi, rim_at, primary, secondary, sole, group, tick, log):
    """Run just one prescribed crop. The model scales are not independent votes."""
    tr, base = sole.transit, video.base
    x0, y0, w0 = rim_at(lo)
    x, y, w = rim_at(tr.contact.pts)
    side = round(6.8*w0)
    left, top = round(x0-.5*side), round(y0-3.05*w0)
    a, b = int(x-1.85*w), int(y-.75*w)
    cw, ch = round(3.7*w), round(3.6*w)
    if (not 48 <= w <= 110 or left < 0 or top < 0 or
            left+side > video.width or top+side > video.height or
            not left <= a <= left+side-cw or not top <= b <= top+side-ch or
            any(not .012 < (r[0]-l[0])*base <= .046 for l, r in zip(primary, primary[1:]))):
        return None
    crop = left, top, side, side
    log.update(crop=list(crop), size=416, accepted=False)
    net = NetWindow(base)
    rows, series = [], {}
    for frame in frames(tools, video, lo, hi, width=4096, crop=crop):
        t = frame.pts
        if len(rows) % 12 == 0:
            tick()
        u, v, d = rim_at(t)
        if hypot(u-x, v-y) > .12*w or not .90 <= d/w <= 1.10:
            return None
        balls, _ = model.objects(frame.image, size=416)
        r = u-left, v-top, d
        obs = normalized(t, balls, r)
        rows.append((t, obs))
        net.observe(frame.image, r, t, obs)
        series[t] = frame.image[b-top:b-top+ch, a-left:a-left+cw].copy()
    found = net.finish()
    log.update(frames=len(rows), witnesses=len(found))
    if (len(found) != 1 or list(series) != [t for t, _ in primary] or
            list(series) != [t for t, _ in secondary] or not _independent(rows, tr) or
            not _clear(crossings(paths(rows, base, gap=.15), base))):
        return None
    alt = found[0].transit
    third = dict(rows)
    if (alt.lateral or abs(alt.contact.pts-tr.contact.pts)*base > .045 or
            abs(alt.exit[0].pts-tr.exit[0].pts)*base > .06 or
            matching(tr.approach, third) < 4 or matching(tr.exit, third) < 3 or
            not common_seeds(group, tr, dict(secondary), third, base)):
        return None
    t = tr.contact
    clipped = None
    if _partial(t, alt):
        clipped = (dict(primary), dict(secondary), third)
    elif t.y < -.25 or not any(
            q.pts == t.pts and q.conf >= .30 and hypot(q.x-t.x, q.y-t.y) <= .20*t.d
            for q in alt.approach):
        return None
    proof = pixels(series, (x-a, y-b), w, tr, alt, base, clipped=clipped)
    if proof is None:
        return None
    proof.update(crop=list(crop), offset=[a, b], confirmation=found[0].evidence(),
                 triggers=[[s.pts, s.channel] for s in group])
    log["accepted"] = True
    return replace(sole, mesh=dict(sole.mesh, depth=proof), alternate=True)
