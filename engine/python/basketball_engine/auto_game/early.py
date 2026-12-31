"""Hold out the first two separating observations to verify a launch before an occlusion.

Only validates a previously selected shooter for anonymous appearance comparison.
A rejected localization is never reconsidered here. Later people do not vote.
"""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
from math import hypot
from statistics import median

import numpy as np

from .events import Ball
from .flight import Arc, Release, _relative
from .groups import trusted_span
from .tracks import Scene, Tracks, associate


def _forecast(now: Ball, held, early, later, base: Fraction):
    """Fit only later, observed airborne points in registered rim coordinates."""
    if (len(later) < 5 or (later[-1].pts-later[0].pts)*base < .15 or
            (later[0].pts-now.pts)*base > .19 or
            any((q.pts-p.pts)*base > .102 for p, q in zip(later, later[1:]))):
        return None
    t = np.array([float((p.pts-now.pts)*base) for p in later])
    xy = np.array([(p.x, p.y) for p in later])
    coeff = np.linalg.lstsq(np.stack((t*0+1, t, t*t), axis=1), xy, rcond=None)[0]
    acceleration = np.clip(coeff[2], [-5., 1.5], [5., 35.])
    origin, velocity = np.linalg.lstsq(np.stack((t*0+1, t), axis=1),
                                        xy-t[:, None]**2*acceleration, rcond=None)[0]

    def error(p):
        dt = float((p.pts-now.pts)*base)
        x, y = origin+dt*velocity+dt*dt*acceleration
        return hypot(x-p.x, y-p.y)/now.d

    observed = [error(p) for p in later]
    prior = [error(p) for p in held if .09 <= (now.pts-p.pts)*base <= .25]
    withheld = [error(p) for p in early]
    if (len(prior) < 2 or velocity[1] > -2. or max(observed) > .24 or
            median(observed) > .12 or max(withheld) > .32 or
            median(prior) < max(1., 4*max(withheld)) or error(now) > .85):
        return None
    return dict(fitted=[p.pts for p in later], residual=round(median(observed), 4),
                separate=[p.pts for p in early], errors=[round(x, 4) for x in withheld],
                coupled=[p.pts for p in held], prior=round(median(prior), 4))


def before_cover(scenes: list[Scene], joint: Tracks, strict: Tracks, p: Release,
                 guard: Release | None, arc: Arc, base: Fraction):
    """Require the same observed person in three passes that end before the obstruction."""
    if (guard is None or p.pts != guard.pts or p.ball != guard.ball or p.score < .86 or
            guard.score < .86 or not p.held or not guard.held):
        return None
    times = set(p.held) & set(guard.held)
    held = [q for q in arc.points if q.pts in times and q.conf >= .30]
    now = next((q for q in arc.points if q.pts == p.pts and q.conf >= .4), None)
    if (not now or len(held) < 3 or (now.pts-held[0].pts)*base < .14 or
            (now.pts-held[-1].pts)*base > .075 or
            any(held[0].pts <= t <= p.arrival for t in arc.contests) or
            any(a < p.arrival and b > held[0].pts for a, b in arc.breaks)):
        return None
    trace = joint.traces[p.key].points
    frames = {s.pts: s for s in scenes}
    early = []
    for q in arc.points:
        if not .045 <= (q.pts-p.pts)*base < .12 or q.conf < .4 or q.pts not in trace:
            continue
        body = trace[q.pts]
        _, y, _ = _relative(body.box, q, frames[q.pts].rim)
        if y < -.12 and now.y-q.y >= .95*now.d:
            early.append(q)
    if (len(early) < 2 or (early[-1].pts-early[0].pts)*base < .028 or
            early[0].y-early[-1].y < .35*now.d or
            abs(early[-1].x) > abs(now.x)+.35):
        return None
    cutoff = early[-1].pts
    before = [s for s in scenes if s.pts <= cutoff]
    # A brief loss, second plausible holder, or an abrupt shrink of the
    # person box is not evidence of separation.
    source = {q.pts: q for q in arc.points}
    for frame in before:
        t = frame.pts
        if t < held[0].pts:
            continue
        body = trace.get(t)
        if (body is None or strict.traces[guard.key].points.get(t) is not body or
                body.box.conf < .4 or body.occlusion > .155 or
                not .75 <= body.box.h/p.box.h <= 1.27 or (t, p.key) in joint.ambiguous or
                (t, guard.key) in strict.ambiguous):
            return None
        q = source.get(t)
        if q is None or q.conf < .2 or not .68 <= q.d/now.d <= 1.42:
            return None
        for other in frame.people:
            if other is body or other.box.conf < .22:
                continue
            dx, dy, r = _relative(other.box, q, frame.rim)
            if (abs(dx) < .55*other.box.w/other.box.h+.08 and -.25 < dy < .68 and .055 < r < .25):
                return None
    later = [q for q in arc.points if .12 <= (q.pts-p.pts)*base <= .42 and q.pts < p.arrival
             and q.conf >= .3 and q.y < now.y-.75*now.d]
    proof = _forecast(now, held, early, later, base)
    if not proof:
        return None
    x, y, _ = _relative(p.box, now, frames[p.pts].rim)
    score = (min(proof["prior"], 1.7)*.38 + min(5, len(held))*.055 + min(3, len(early))*.075
             + .18*p.box.conf - .45*abs(x) - .43*abs(y-.04) - proof["residual"])
    if score < .86:
        return None
    values = dict(held=tuple(proof["coupled"]), depart=tuple(proof["separate"]), score=score)
    checked = replace(p, **values)
    reverse = associate([Scene(-s.pts, s.people, [], s.rim) for s in reversed(before)], base, joint=True)
    reliable = trusted_span(joint, checked, strict, replace(guard, **values), reverse, base)
    if not set(proof["coupled"]+proof["separate"]) <= reliable:
        return None
    proof["score"] = round(score, 3)
    return checked, reliable, proof
