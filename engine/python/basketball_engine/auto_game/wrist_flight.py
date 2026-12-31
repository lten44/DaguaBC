"""Confirm a single shallow launch after the body detector lost the shooter.

The ball must be re-observed throughout the lift to the rim, then handed to
the existing close-up of the basket. This path cannot create a basket.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot
from statistics import median

import numpy as np

from . import flight, jump_ball, low_flight, reach, wrist_motion, wrist_shoulder
from .events import Ball
from .vision import Box


@dataclass(frozen=True)
class Window:
    stamps: list[int]
    start: int
    crop: tuple[int, int, int, int]
    size: int
    side: int
    arc: dict[int, Ball]
    overlap: list[int]


def request(scenes, arcs, event, base):
    if (event["result"] != "likely" or event["reason"] != "observed_descent"
            or event["conflicts"] or not event["path"] or not scenes
            or any(event.get(k) for k in ("projection", "launch_probe", "shot_anchor"))):
        return None
    route = [Ball(*p) for p in event["path"]]
    end = event["pts"]
    hits = [a for a in arcs if flight._arrival(a, end, base, route) is not None]
    if len(hits) != 1 or len(hits[0].points) < 20:
        return None
    arc, = hits
    p = arc.points[0]
    x, y, w = scenes[0].rim
    d = round(median(q.d*w for q in arc.points[:6]))
    if (not 22 <= d <= 44 or not .35*w < d < .68*w or not 2 < abs(p.x) < 6
            or not 1 < p.y < 3.5 or p.x*(p.x-arc.points[5].x) <= 0
            or not .66 < (end-p.pts)*base < 1.6 or arc.breaks or arc.contests or arc.exit_pts):
        return None
    stamps = [s.pts for s in scenes if -.22 < (s.pts-p.pts)*base <= .55]
    full = [s for s in scenes if -.22 < (s.pts-p.pts)*base and s.pts <= end]
    if (not 17 <= len(stamps) <= 29 or p.pts not in stamps or (p.pts-stamps[0])*base < .15
            or not full or full[-1].pts != end or np.max(np.ptp([s.rim for s in full], axis=0)) > .14*d
            or any(not .024 < (b.pts-a.pts)*base < .046 for a, b in zip(full, full[1:]))):
        return None
    points = {q.pts: q for q in arc.points}
    at = {s.pts: s for s in full}
    native = {q.pts: q for q in route}
    if len(native) != len(route) or any(b.pts <= a.pts for a, b in zip(route, route[1:])):
        return None
    # Require uninterrupted full-scene evidence at the end of the patch
    # until the close-up of this same ball has taken over.
    overlap = low_flight._handoff(points, native, at, end, base)
    tail = [t for t in at if t >= stamps[-3]]
    if (len(points) != len(arc.points) or not overlap
            or overlap[0] < stamps[-1] or not low_flight._clean(at, points, tail, d)
            or any(t not in points and (t <= overlap[0] or t not in native) for t in tail)):
        return None
    chain = [points[t] for t in tail if t <= overlap[0]]
    if (len(chain) < 3 or abs(chain[2].x) > .95 or not -.9 < chain[2].y < -.03
            or any(not .65*d < q.d*at[q.pts].rim[2] < 1.42*d or q.conf < .15 for q in chain)
            or any(hypot(a.x-b.x, a.y-b.y) > .32 for a, b in zip(chain, chain[1:]))):
        return None
    side = 1 if p.x > 0 else -1
    center = x+w*p.x-side*1.45*d
    length = 2*round(8.5*d)
    edge = 2*round((center-side*8.5*d)/2)
    crop = (edge if side > 0 else edge-length, 2*round((y+w*p.y-6.85*d)/2), length, length)
    return Window(stamps, p.pts, crop, d, side, points, overlap)


def _measure(model, window, images, bg, scenes, check):
    d, (l, t, _, _) = window.size, window.crop
    at = {s.pts: s for s in scenes}
    shots = []
    backed = 0
    for tick in window.stamps[window.stamps.index(window.start):]:
        check()
        im = images[tick]
        a = jump_ball._single(model.objects(im, size=576)[0], im, d)
        b = jump_ball._single(model.objects(im, size=416)[0], im, d)
        if (not a or not b or min(a.conf, b.conf) < .32 or hypot(a.x-b.x, a.y-b.y) > .14*d
                or abs(a.w+a.h-b.w-b.h) > .30*d):
            return []
        p = Ball(tick, a.x, a.y, (a.w+a.h)*.5, a.conf)
        x, y = l+p.x, t+p.y
        s = at[tick]
        u, v, w = s.rim
        q = window.arc.get(tick)
        if q:
            if hypot(x-u-w*q.x, y-v-w*q.y) > .23*d or not .7 < w*q.d/p.d < 1.32:
                return []
            backed += 1
        near = abs(x-u) < 1.25*w and y < v and q and q.conf >= .30
        if (not jump_ball._visible(im, bg, p, d, covered=near)
                or any(r.conf >= .055 and .41*d < r.d < 1.92*d
                       and .27*d < hypot(r.x-x, r.y-y) < 5*d for r in s.balls)
                or len(shots) >= 4 and any(c.box.conf >= .1 and c.box.t < y+1.32*d
                                           and c.box.l-d < x < c.box.r+d for c in s.people)):
            return []
        if shots and (not .12*d < (shots[-1].x-p.x)*window.side < .76*d
                      or not -.09*d < shots[-1].y-p.y < 1.05*d):
            return []
        shots.append(p)
    # A second weak upper-court flight can be too far away to trip a
    # single disk check, yet still arrive during the same drop.
    previous = []
    until = window.overlap[-1]
    samples = [(p.pts, p.x+l, p.y+t) for p in shots]
    for tick, p in window.arc.items():
        if shots[-1].pts < tick <= until:
            u, v, w = at[tick].rim
            samples.append((tick, u+w*p.x, v+w*p.y))
    for tick, x, y in samples:
        extras = [r for r in at[tick].balls if r.conf >= .055 and .41*d < r.d < 1.92*d
                  and hypot(r.x-x, r.y-y) >= 5*d and r.y < y+1.45*d]
        if any(hypot(q.x-r.x, q.y-r.y) < 1.7*d for q in previous for r in extras):
            return []
        previous = extras
    if backed < len(shots)-1:
        return []
    return shots


def _curve(shots, d, base):
    """Fit the detached flight on measured PTS, withholding every third ball."""
    if not 10 <= len(shots) <= 22:
        return None
    ts = np.array([float((p.pts-shots[0].pts)*base) for p in shots])
    x, y = np.array([(p.x, p.y) for p in shots]).T/d
    if not .30 < ts[-1] < .56 or y[0]-y[-1] < 2.1 or abs(x[0]-x[-1]) < 2.4:
        return None
    fits = []
    for i in range(3):
        test = np.arange(len(shots)) % 3 == i
        dx = np.polyfit(ts[~test], x[~test], 1)
        dy = np.polyfit(ts[~test], y[~test], 2)
        err = np.hypot(np.polyval(dx, ts)-x, np.polyval(dy, ts)-y)
        if (not 11 < dy[0] < 33 or not ts[-1]-.08 < -dy[1]/(2*dy[0]) < ts[-1]+.10
                or err.max() > .18 or np.median(err[test]) > .09):
            return None
        fits.append(dict(max_error=round(float(err[test].max()), 4), curvature=round(float(dy[0]), 4)))
    return fits


def verify(model, tools, video, scenes, arcs, event, check):
    window = request(scenes, arcs, event, video.base)
    if not window:
        return None
    l, t, w, h = window.crop
    if (min(l, t) < 0 or l+w > video.width or t+h > video.height
            or len(window.stamps)*w*h*3 > 27 << 20):
        return None
    images = reach._sample(tools, video, window.stamps, window.crop, check)
    if not images:
        return None
    bg = reach._reference(list(images.values())[:3])
    shots = _measure(model, window, images, bg, scenes, check)
    if not shots:
        return None
    seq = wrist_motion.observe(images, bg, shots, window.size, window.side)
    if not seq:
        return None
    i, arms = seq
    fits = _curve(shots[i+1:], window.size, video.base)
    if not fits:
        return None
    tick = shots[i].pts
    position = wrist_shoulder.trace(model, images, scenes, shots[i:], arms[2:], window, check)
    if not position:
        return tick, None
    views, landing = position
    x, y = views[0]["sleeve"]
    r = .13*window.size
    release = dict(pts=tick, method="wrist_sleeve", box=Box(x-r, y-r, x+r, y+r).rounded(),
                   coupled=[q.pts for q in shots[i-2:i]], departed=[q.pts for q in shots[i+1:i+5]])
    world = [Ball(p.pts, p.x+l, p.y+t, p.d, p.conf).compact() for p in shots]
    proof = dict(crop=list(window.crop), size=window.size, views=views, source_balls=world,
                 gaps=[round(float(a.gap), 3) for a in arms], landing=landing, fits=fits,
                 overlap=window.overlap)
    return tick, (release, proof)
