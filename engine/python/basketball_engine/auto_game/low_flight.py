"""Check a low arc independently of who seems to be at its origin.

The first flight ends *before* a potential rim collision. Where full-court
tracking loses a bouncing ball we require a new, visible top on every frame.
No interpolated ball, new score or second shot is produced here.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import hypot
from statistics import median

import cv2
import numpy as np

from . import arm_lift, flight, reach, release_check, short_flight
from .events import Ball
from .tracks import Scene


@dataclass(frozen=True)
class Window:
    stamps: list[int]
    balls: list[Ball]   # two coupled, last contact, two separated; actual source pixels
    size: int
    period: Fraction
    flight: list[int]
    fits: list[dict]
    overlap: list[int]
    bridge: list[int]
    points: dict[int, Ball]


def _fit(air: list[Ball], period, d):
    """Short, nearly constant scale, with a measurable apex and a held-out descent."""
    if not 15 <= len(air) <= 30 or not .44 <= (len(air)-1)*period <= 1:
        return []
    values = np.array([(p.x, p.y, p.d) for p in air])/d
    x, y, scale = values.T
    apex = int(np.argmin(y))
    if (max(abs(scale-1)) > .25 or np.median(abs(scale-1)) > .10
            or not 6 <= apex <= len(y)-4 or y[-1]-y[apex] < .38 or y[0]-y[apex] < 2.2
            or np.max(abs(np.diff(x))) > .55 or np.max(abs(np.diff(y))) > .95):
        return []
    time = np.arange(len(air))*float(period)
    fits = []
    for i in range(3):
        test = np.arange(len(air)) % 3 == i
        dx = np.polyfit(time[~test], x[~test], 1)
        dy = np.polyfit(time[~test], y[~test], 2)
        error = np.hypot(np.polyval(dx, time)-x, np.polyval(dy, time)-y)
        if (not 11 <= dy[0] <= 33 or max(error) > .235 or np.median(error[test]) > .13
                or not .20 <= -dy[1]/(2*dy[0]) <= time[-1]-.09):
            return []
        fits.append(dict(max_error=round(float(max(error[test])), 4),
                         curvature=round(float(dy[0]), 4)))
    return fits


def _handoff(points, native, at, end, base):
    """A run of exact timestamps shared with a separate close-up, up to the drop."""
    tail = [p for t, p in native.items() if t <= end]
    if (len(tail) < 6 or tail[-1].pts != end or abs(tail[-1].x) > .36 or abs(tail[-1].y) > .21
            or any(p.pts not in at or not .28 < p.d < .76 or abs(p.x) > 1 or not -1 < p.y < .25
                   for p in tail)
            or any(not 0 < (q.pts-p.pts)*base <= .049 or hypot(p.x-q.x, p.y-q.y) > .30
                   for p, q in zip(tail, tail[1:]))
            or not short_flight._isolated_exit(at, native, tail[0].pts, end)):
        return []
    common = []
    for q in tail:
        p = points.get(q.pts)
        if p is None:
            continue
        if not .73 < p.d/q.d < 1.31 or hypot(p.x-q.x, p.y-q.y) > .3*min(p.d, q.d):
            return []
        if min(p.conf, q.conf) >= .30 and arm_lift._one(at[q.pts], p):
            common.append(q.pts)
    if (len(common) < 5 or (end-common[-1])*base > .19 or (common[-1]-common[0])*base < .12
            or any((b-a)*base > .078 for a, b in zip(common, common[1:]))):
        return []
    return common


def _clean(at, points, times, d):
    """Even a single plausible competitor or a raised defender vetoes the link."""
    for i, t in enumerate(times):
        scene = at[t]
        x, y, w = scene.rim
        p = points.get(t)
        if p is None:
            if any(a.box.conf >= .10 and a.box.t < y+w and a.box.l-w < x < a.box.r+w for a in scene.people):
                return False
            if any(b.conf >= .055 and .45*d < b.d < 1.9*d and hypot(b.x-x, b.y-y) < 3*w
                   for b in scene.balls):
                return False
            continue
        main = release_check._position(scene, p)
        local = [b for b in scene.balls if b.conf >= .055 and .45*d < b.d < 1.9*d
                 and hypot(b.x-main.x, b.y-main.y) < 5*d]
        if len(local) != 1 or hypot(local[0].x-main.x, local[0].y-main.y) > .01:
            return False
        if i >= 3 and any(a.box.conf >= .1 and a.box.t < main.y+1.45*d
                          and a.box.l-1.4*d < main.x < a.box.r+1.4*d for a in scene.people):
            return False
    return True


def windows(scenes: list[Scene], arcs: list[flight.Arc], event, base) -> list[Window]:
    if event["result"] != "likely" or event["conflicts"] or event["reason"] != "observed_descent":
        return []
    end = event["pts"]
    route = [Ball(*row) for row in event["path"]]
    native = {p.pts: p for p in route}
    at = {s.pts: s for s in scenes if s.pts <= end}
    times = list(at)
    if (not route or len(native) != len(route) or end not in at
            or len(times) != sum(s.pts <= end for s in scenes) or times != sorted(times)):
        return []
    hits = [a for a in arcs if flight._arrival(a, end, base, route) is not None]
    if len(hits) != 1:
        return []
    arc, = hits
    points = {p.pts: p for p in arc.points}
    if (arc.breaks or arc.contests or arc.exit_pts or len(points) != len(arc.points)
            or list(points) != sorted(points) or list(native) != sorted(native)
            or any(p.d <= 0 for p in arc.points)):
        return []
    common = _handoff(points, native, at, end, base)
    if (not common or any(a.box.conf >= .1 and a.box.t < s.rim[1]+s.rim[2]
                          and a.box.l-s.rim[2] < s.rim[0] < a.box.r+s.rim[2]
                          for t, s in at.items() if common[0] <= t <= end for a in s.people)):
        return []
    found = []
    for i in range(8, len(times)-14):
        t = times[i]
        p = points.get(t)
        if (not p or not .55 < p.y < 2.1 or not .65 < abs(p.x) < 3.8
                or not .55 < (end-t)*base < 1.48):
            continue
        seq = times[i-8:i+3]
        period = release_check._clock(times[i-8:], [], base)
        hold = seq[-5:]
        if (not period or any(u not in points for u in hold)
                or points[hold[0]].conf < .055 or min(points[u].conf for u in hold[1:]) < .26
                or any(abs(q.x) < 1.1 and q.y < .15 for u, q in points.items() if u < t)):
            continue
        # First re-entry near the ring. A bounce or a fall before this point
        # must not be explained by fitting a second ballistic segment.
        air = []
        for u in times[i+1:]:
            q = points.get(u)
            if not q or q.conf < .20 or (abs(q.x) < .85 and q.y >= -.41 and air and
                                         min(v.y for v in air) < -.51):
                break
            air.append(q)
        if not air or min(v.y for v in air) >= -.51 or air[-1].pts >= end:
            continue
        strike = i+1+len(air)
        if (strike >= len(times) or times[strike] not in points or abs(points[times[strike]].x) >= .85
                or not -.41 <= points[times[strike]].y < .08 or air[-1].y > -.38):
            continue
        balls = [release_check._position(at[u], points[u]) for u in hold]
        flight_balls = [release_check._position(at[q.pts], q) for q in air]
        size = round(median(b.d for b in flight_balls))
        if (not 23 <= size <= 48 or any(not .75*size <= b.d <= 1.35*size for b in balls)
                or any(not .24*size < a.y-b.y < 1.05*size or abs(a.x-b.x) > .80*size
                       for a, b in zip(balls, balls[1:]))
                or np.max(np.ptp([at[u].rim for u in times[i-8:]], axis=0)) > .16*size):
            continue
        if sum(t >= times[strike] for t in common) < 2:
            continue
        handoff = times.index(common[0])
        through = times[i-2:max(handoff, strike)+1]
        if not _clean(at, points, through, size):
            continue
        bridge = times[strike-1:handoff+2] if strike < handoff else []
        if (len(bridge) > 15 or sum(u not in points for u in bridge) > 1
                or any(abs(points[u].x) > .72 or not -.78 < points[u].y < .06
                       for u in bridge if u in points)):
            continue
        fits = _fit(flight_balls, period, size)
        if fits:
            found.append(Window(seq, balls, size, period, [q.pts for q in air], fits, common, bridge, points))
    return found if len(found) <= 6 else []

def _tops(images, at, points, origin, d):
    """Follow the exposed arc of the ball above the iron through a short rebound."""
    result = []
    for t, im in images.items():
        x, y, w = at[t].rim
        rows = round(y-origin[1]-.22*w)
        if rows <= d or rows > im.shape[0]:
            return []
        b, g, r = cv2.split(im[:rows].astype(np.int16))
        warm = ((r-b > 35) & (r-g > 24) & (r > 60)).astype(np.uint8)
        _, _, boxes, _ = cv2.connectedComponentsWithStats(warm, 8)
        seen = [(int(a), int(c), int(u), int(v), int(s)) for a, c, u, v, s in boxes[1:]
                if s >= .11*d*d and min(u, v) > .24*d]
        if len(seen) != 1:
            return []
        a, c, u, v, s = seen[0]
        if (not .68*d <= u <= 1.18*d or not .34*d <= v <= 1.18*d or s < .56*u*v
                or c < 1 or a < 1 or a+u >= im.shape[1]):
            return []
        mid, top = origin[0]+a+u/2, origin[1]+c
        if abs(mid-x) > .75*w or result and hypot(mid-result[-1][1], top-result[-1][2]) > .49*d:
            return []
        p = points.get(t)
        if p:
            # An occluding rail biases a full-court box downwards. This
            # comparison is a veto only; no extrapolated box goes into the arc.
            diff = hypot(mid-x-p.x*w, top+.46*d-y-p.y*w)
            if diff > (.29 if p.conf >= .23 else .50)*d:
                return []
        result.append([t, mid, top, u, v])
    return result


def bridge(tools, video, window, scenes, check):
    if not window.bridge:
        return []
    at = {s.pts: s for s in scenes}
    stamps = window.bridge
    x, y, w = at[stamps[0]].rim
    left, top = 2*round((x-1.7*w)/2), 2*round((y-1.55*w)/2)
    width, height = 2*round(1.7*w), 2*round(w)
    if (min(left, top) < 0 or left+width > video.width or top+height > video.height
            or width*height*len(stamps)*3 > 5*1024**2):
        return None
    images = reach._sample(tools, video, stamps, (left, top, width, height), check)
    if not images:
        return None
    return _tops(images, at, window.points, (left, top), window.size) or None
