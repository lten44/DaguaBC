"""A shallow, nearly constant-scale flight can disprove a projected hand-off.

Use only a *separate* previously established crossing and measured exposures.
The reverse extrapolation supplies no missing ball or scoring evidence.
"""
from __future__ import annotations

from math import hypot
from statistics import median

import numpy as np

from . import arm_lift, flight, release_check
from .events import Ball


def _throw(points: list[Ball], period) -> list[dict]:
    """Five pre-release exposures and a complete short ascent, apex and descent."""
    air = points[5:]
    if not 13 <= len(air) <= 32 or not .43 <= (len(air)-1)*period <= 1.2:
        return []
    values = np.array([[p.x, p.y] for p in points])
    sizes = np.array([p.d for p in points])
    scale = float(np.median(sizes))
    if (not .33 < scale < .84 or np.max(abs(sizes/scale-1)) > .2
            or np.max(np.abs(np.diff(values[:, 0]))) > .47*scale
            or not np.all(np.diff(values[:7, 1]) < -.22*scale)):
        return []
    apex = 5+int(np.argmin(values[5:, 1]))
    if (not 10 <= apex <= len(points)-4 or values[apex, 1] > -.45
            or values[-1, 1]-values[apex, 1] < .55*scale
            or values[5, 1]-values[apex, 1] < 2*scale):
        return []
    # Independent, uniformly timed exposures only. Require all three fits
    # to rule out a free pass through the first two observed positions.
    ticks = np.arange(len(points))-5
    times = ticks*float(period)
    evidence, residuals, earlier = [], [], []
    for offset in range(3):
        train = (ticks >= 0) & (ticks % 3 != offset)
        coeff = np.polyfit(times[train], values[train], 2)
        predicted = np.column_stack([np.polyval(c, times) for c in coeff.T])
        # Challenge the release by starting free flight on the first
        # supposed palm contact. Compare out-of-sample errors only.
        rival = (ticks >= -3) & (ticks % 3 != offset)
        alt = np.polyfit(times[rival], values[rival], 2)
        other = np.column_stack([np.polyval(c, times) for c in alt.T])
        early_error = np.linalg.norm(other-values, axis=1)/sizes
        earlier.extend(early_error[(ticks >= -3) & ~rival])
        dy = (predicted[:, 1]-values[:, 1])/sizes
        error = np.linalg.norm(predicted-values, axis=1)/sizes
        residuals.extend(error[(ticks >= 0) & ~train])
        if (not 5 < coeff[0, 1] < 23 or abs(coeff[0, 0]) > .30*coeff[0, 1]
                or max(error[5:]) > .23 or error[4] > .38
                or error[2] <= max(.23, 1.5*max(error[5:]))
                or dy[0] <= dy[1]+.24 or dy[1] < .36 or dy[1] < dy[2]+.18):
            return []
        evidence.append(dict(max_error=round(float(max(error[5:])), 4),
                             pre=[round(float(v), 4) for v in dy[:3]]))
    if np.mean(np.square(earlier)) <= 1.2**2*np.mean(np.square(residuals)):
        return []
    return evidence


def _isolated_exit(at, route, start, end):
    # The actual crossing can be too occluded for a full-court box.
    # A displaced second ball still matters, even on one weak frame.
    for t, scene in at.items():
        if not start <= t <= end:
            continue
        q = route.get(t)
        if not q or q.d <= 0:
            return False
        ref = release_check._position(scene, q)
        for p in scene.balls:
            if p.conf >= .06 and .45*ref.d <= p.d <= 1.8*ref.d:
                distance = hypot(p.x-ref.x, p.y-ref.y)/ref.d
                if .34 <= distance <= 5:
                    return False
    return True


def _crossing(arc, event, at, base):
    """Both sides of a previously observed descent need independent strong support."""
    contact = event["pts"]
    route = {p[0]: Ball(*p) for p in event["path"]}
    if len(route) != len(event["path"]) or contact not in route:
        return []
    matches = []
    for p in arc.points:
        q = route.get(p.pts)
        if not q or min(p.conf, q.conf) < .30:
            continue
        if p.pts not in at:
            return []
        if not arm_lift._one(at[p.pts], p):
            # Exclude a post-contact exposure entirely if it has a second
            # weak box on the same silhouette. A separate ball still vetoes.
            b = release_check._position(at[p.pts], p)
            nearby = [a for a in at[p.pts].balls if a.conf >= .10 and .45*b.d <= a.d <= 1.8*b.d
                      and hypot(a.x-b.x, a.y-b.y) < 5*b.d]
            if (p.pts <= contact or len(nearby) != 2 or min(a.conf for a in nearby) > .15
                    or min(hypot(a.x-b.x, a.y-b.y) for a in nearby) > .01
                    or any(hypot(a.x-b.x, a.y-b.y) > .32*min(b.d, a.d) for a in nearby)):
                return []
            continue
        if (min(p.d, q.d) <= 0
                or hypot(p.x-q.x, p.y-q.y) > .24*min(p.d, q.d) or not .78 < p.d/q.d < 1.28):
            return []
        matches.append(p)
    before = [p for p in matches if p.pts < contact]
    after = [p for p in matches if p.pts > contact]
    if (len(before) < 5 or len(after) < 2 or before[-1].y > -.12 or before[0].y > -.6
            or before[-1].y-before[0].y < .32 or after[0].y < .24
            or (contact-before[-1].pts)*base > .11 or (after[0].pts-contact)*base > .14
            or not _isolated_exit(at, route, before[-1].pts, after[-1].pts)
            or abs(route[contact].x) > .40 or abs(route[contact].y) > .26
            or any(not 0 < (b.pts-a.pts)*base <= .09 or b.y < a.y-.05
                   for group in (before, after) for a, b in zip(group, group[1:]))):
        return []
    return [p.pts for p in matches]


def window(event, arcs, scenes, seed, repeats, base):
    if (event["result"] != "likely" or event["conflicts"] or not event.get("path")
            or not event.get("passage") or event["passage"].get("contact") != event["pts"]
            or any(event.get(k) for k in ("projection", "shot_anchor", "launch_probe"))):
        return None
    route = [Ball(*p) for p in event["path"]]
    choices = [f for f in arcs if flight._arrival(f, event["pts"], base, route) is not None]
    if not 0 <= seed.ball < len(arcs) or len(choices) != 1 or choices[0] is not arcs[seed.ball]:
        return None
    arc = choices[0]
    at = {s.pts: s for s in scenes}
    points = {p.pts: p for p in arc.points}
    if (arc.contests or arc.breaks or arc.exit_pts or len(points) != len(arc.points)
            or len(at) != len(scenes)):
        return None
    pairs = _crossing(arc, event, at, base)
    if not pairs:
        return None
    last = max(t for t in pairs if t < event["pts"])
    ticks = [t for t in at if t <= last]
    found = []
    for i, t in enumerate(ticks):
        if not .025 <= (t-seed.pts)*base <= .18 or i < 5 or i+4 > len(ticks):
            continue
        times = ticks[i-5:]
        step = release_check._clock(times, repeats, base)
        through = [k for k in at if times[0] <= k <= pairs[-1]]
        if (not step or not .024 <= step <= .05 or release_check._clock(through, repeats, base) != step
                or any(k not in points or points[k].conf < .18
                or not arm_lift._one(at[k], points[k]) for k in times)
                or release_check._second_ball(at, times, points)):
            continue
        obs = [points[k] for k in times]
        tests = _throw(obs, step)
        if not tests:
            continue
        balls = [release_check._position(at[k], points[k]) for k in times[:9]]
        d = median(p.d for p in balls)
        if (not 21 <= d <= 74 or min(p.conf for p in balls) < .3 or
                any(not .2*d <= p.y-q.y <= 1.25*d or abs(p.x-q.x) > .4*d
                    for p, q in zip(balls, balls[1:]))):
            continue
        found.append((balls, dict(overlap=pairs, fits=tests, pts=times,
                                  period=[step.numerator, step.denominator])))
    return found[0] if len(found) == 1 else None
