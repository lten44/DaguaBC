"""Seek an observed basketball on the incoming rise, independently of player identity."""
from __future__ import annotations

from math import hypot
from statistics import median

from .events import Ball
from .flight import _arrival


def _support(scene, point):
    """Require a real source measurement and reject another nearby ball."""
    u, v, width = scene.rim
    x, y, d = u+point.x*width, v+point.y*width, point.d*width
    other = [q for q in scene.balls if q.conf >= .06 and .42*d <= q.d <= 2.1*d
             and hypot(q.x-x, q.y-y) <= 3*d]
    if len(other) != 1:
        return None
    q, = other
    if q.pts != point.pts or hypot(q.x-x, q.y-y) > .05 or abs(q.d-d) > .05:
        return None
    return q


def _near_player(scene, q):
    # Existence only. A nearby defender is not evidence about the shooter's identity.
    return any(b.conf >= .27 and .05*b.h < q.d < .25*b.h
               and b.l-q.d <= q.x <= b.r+q.d and b.t-.30*b.h <= q.y < b.t+.48*b.h
               for b in (p.box for p in scene.people))


def _upper_gap(a, b, by_time, base):
    """Only the high arc can use otherwise unused detections to bound a short gap."""
    if ((b.pts-a.pts)*base > .18 or max(a.y, b.y) > -2*max(a.d, b.d)
            or hypot(b.x-a.x, b.y-a.y) > 2.5*min(a.d, b.d)):
        return False
    last = a.pts
    for t, scene in by_time.items():
        if not a.pts < t < b.pts:
            continue
        f = (t-a.pts)/(b.pts-a.pts)
        u, v, w = scene.rim
        x, y = u+w*(a.x+f*(b.x-a.x)), v+w*(a.y+f*(b.y-a.y))
        d = w*(a.d+f*(b.d-a.d))
        if any(o.box.conf >= .2 and o.box.l-d <= x <= o.box.r+d and
               o.box.t-d <= y <= o.box.b+d for o in scene.people):
            return False
        near = [q for q in scene.balls if hypot(q.x-x, q.y-y) < 2.5*d]
        if not near:
            continue
        if (len(near) != 1 or near[0].pts != t or hypot(near[0].x-x, near[0].y-y) > .20*d
                or not .77*d <= near[0].d <= 1.3*d or not 0 < (t-last)*base <= .11):
            return False
        last = t
    return last != a.pts and (b.pts-last)*base <= .11


def locate(event, scenes, flights, base, changes):
    """Return a measured ball point for replay, never a shooter or a release estimate."""
    target = event["pts"]
    if (event["result"] != "likely" or event.get("conflicts") or not event.get("path")
            or any(event.get(k) for k in ("projection", "launch_probe", "shot_anchor"))):
        return None
    route = [Ball(*row) for row in event["path"]]
    refs = {p.pts: p for p in route}
    options = [a for a in flights if _arrival(a, target, base, route) is not None]
    if len(options) != 1 or len(refs) != len(route):
        return None
    arc, = options
    if arc.contests or arc.breaks or arc.exit_pts:
        return None
    points = [p for p in arc.points if p.pts <= target]
    by_time = {s.pts: s for s in scenes}
    if (len(points) < 7 or len(by_time) != len(scenes)
            or any(p.pts not in by_time or not .12 < p.d < 1.6 for p in points)
            or any(a.pts >= b.pts for a, b in zip(points, points[1:]))):
        return None
    overlap = [p for p in points if p.pts in refs and (target-p.pts)*base <= .48
               and min(refs[p.pts].conf, p.conf) >= .24]
    if (len(overlap) < 3 or (target-overlap[-1].pts)*base > .18
            or (overlap[-1].pts-overlap[0].pts)*base < .06):
        return None
    for p in overlap:
        q = refs[p.pts]
        if not (.65*p.d < q.d < 1.54*p.d and hypot(q.x-p.x, q.y-p.y) <= .37*p.d):
            return None
    apex = min(range(len(points)), key=lambda i: points[i].y)
    if apex < 2 or points[apex].y > -.18:
        return None
    # A view near two ball diameters below the rim frequently includes the lift.
    # This selects a replay frame only. Require measured points on both sides.
    eligible = [i for i in range(1, apex) if .3 <= (target-points[i].pts)*base <= 2.2
                and points[i].conf >= .35 and .6*points[i].d <= points[i].y <= 3.6*points[i].d]
    if not eligible:
        return None
    k = min(eligible, key=lambda i: abs(points[i].y/points[i].d-2))
    point = points[k]
    prior, following = points[k-1], points[k+1]
    if (not .22 <= point.d <= 1.22 or prior.y-point.y < .1*point.d
            or point.y-following.y < .1*point.d or point.y-points[apex].y < 1.6*point.d
            or (points[apex].pts-point.pts)*base < .115 or (target-points[apex].pts)*base < .08
            or any(start <= target and end >= prior.pts for start, end, _ in changes)):
        return None
    tail = points[k-1:]
    size = median(p.d for p in tail)
    if not .23 < size < 1.2 or any(not .62*size < p.d < 1.55*size for p in tail):
        return None
    for a, b in zip(tail, tail[1:]):
        dt = (b.pts-a.pts)*base
        if ((dt > .11 and not _upper_gap(a, b, by_time, base))
                or (b.pts <= points[apex].pts and b.y-a.y > .28*size)
                or (a.pts >= points[apex].pts and a.y-b.y > .32*size)):
            return None
    # A previous downward passage before this rise may be a rebound.
    if any(a.y <= 0 < b.y and abs(a.x) < 1 and abs(b.x) < 1
           for a, b in zip(points[:k], points[1:k+1])):
        return None
    measured = {p.pts: _support(by_time[p.pts], p) for p in tail}
    if any(not measured[p.pts] for p in tail):
        return None
    if any(p.conf < .12 for p in (prior, point, following)):
        return None
    q = measured[point.pts]
    if not _near_player(by_time[point.pts], q):
        return None
    return dict(pts=q.pts, x=round(q.x, 3), y=round(q.y, 3), diameter=round(q.d, 3),
                before=prior.pts, after=following.pts, apex=points[apex].pts,
                support=[p.pts for p in overlap])


def display(cue, video, lo, target):
    """Validate archived data again before asking a player to seek to it."""
    if (not isinstance(cue, dict) or type(cue.get("pts")) is not int
            or not lo <= cue["pts"] < target or not .30 <= (target-cue["pts"])*video.base <= 2.2):
        return None
    x, y, d = (cue.get(key) for key in ("x", "y", "diameter"))
    if any(type(z) not in (int, float) or not (0 < z <= max(video.width, video.height)) for z in (x, y, d)):
        return None
    if not (d > 0 and d <= x <= video.width-d and d <= y <= video.height-d):
        return None
    return dict(pts=cue["pts"], box=[x-d, y-d, x+d, y+d])
