"""Connect an exposed short sleeve to a disjoint landing, in both directions.

Do not use a foreground box at release. An independently observed landing
must follow the same shoulder back through every intervening exposure.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import dist

import cv2
import numpy as np

from . import wrist_motion


@dataclass
class Edge:
    gray: np.ndarray
    patch: np.ndarray
    center: np.ndarray
    trim: np.ndarray


def _edge(arm, d, *, exposed):
    x, y = arm.end
    rows, cols = np.ogrid[:len(arm.gray), :arm.gray.shape[1]]
    near = np.hypot(cols-x-.21*d, rows-y-.19*d) < .27*d
    patch = np.float32(np.argwhere(near & arm.sleeve)[:, ::-1])
    if len(patch) < .56*near.sum() or len(patch) == 0:
        return None
    center = patch.mean(axis=0)
    core = np.hypot(cols-center[0], rows-center[1]) <= .13*d
    if (arm.sleeve[core].mean() < .90 or not len(arm.elbow)
            or (wrist_motion._distance(arm.elbow, patch) <= .10*d).sum() < .012*d*d):
        return None
    zone = (cols > x+.31*d) & (cols < x+.93*d) & (rows >= y-.06*d) & (rows < y+.45*d)
    trim = np.float32(np.argwhere(zone & arm.trim)[:, ::-1])
    if exposed and (not .025*d*d < len(trim) < .13*d*d
                    or min(np.ptp(trim, axis=0)) < .18*d
                    or wrist_motion._distance(trim, patch).min() > .105*d):
        return None
    return Edge(arm.gray, patch, center, trim)


def _track(gray, center, d, radius, origin=None):
    axis = np.arange(-4, 5, dtype=np.float32)
    points = np.float32(center)+np.column_stack((np.tile(axis, 9), np.repeat(axis, 9)))*(radius*d/4)
    good = np.ones(len(points), bool)
    history = [points]
    for a, b in zip(gray, gray[1:]):
        points, ok = wrist_motion.move(a, b, points, d, .27)
        good &= ok
        if good.sum() < 4:
            return None
        history.append(points)
    # No replenishment of lost features from a crossing player. Reject
    # outliers using their entire paths, not just the two endpoints.
    xy = np.stack(history)[:, good]
    spread = np.linalg.norm(xy-np.median(xy, axis=1)[:, None, :], axis=2)
    xy = xy[:, spread.max(axis=0) < .35*d]
    if origin is not None:
        # Surviving paths must actually start on this sleeve. Features
        # outside it (often another head) do not support the marker.
        xy = xy[:, wrist_motion._distance(xy[0], origin) < 1.2]
    if xy.shape[1] < 4:
        return None
    path = np.median(xy, axis=1)
    width = float(np.linalg.norm(np.ptp(xy, axis=1), axis=1).min())
    return path, xy.shape[1], width


def _landing(gray, path, people, d):
    matches = []
    for b in people:
        if (b.conf < .12 or not 3.5*d <= b.h <= 12*d or b.w < d
                or abs(b.x-path[-1, 0]) > 5.5*d):
            continue
        for side in (-1, 1):
            seed = b.x+side*.20*b.w, b.t+.21*b.h
            track = _track(gray[::-1], seed, d, .38)
            if not track:
                continue
            rev, count, span = track
            err = np.linalg.norm(rev[::-1]-path, axis=1)
            if np.median(err) < .66*d and max(err[0], err[-1]) < .82*d:
                matches.append((b, seed, side, count, span, float(err.max())))
    if len(matches) != 1:
        return None
    box, seed, side, count, span, delta = matches[0]
    if (side != -1 or count < 7 or span < .19*d or delta > .26*d or dist(path[-1], seed) > .34*d
            or box.conf < .43 or box.h < 4.6*d):
        return None
    return box, count, delta


def _body(path, people, scene, convert, d):
    """Each of the final two shoulders has one independent owner in both views."""
    def choices(boxes):
        return [b for b in boxes if b.conf >= .15 and 4.5*d < b.h < 11*d and b.w > 1.15*d
                and -.14*b.w < b.x-path[0] < .52*b.w
                and .07*b.h < path[1]-b.t < .36*b.h]
    local = choices(people)
    wide = choices(convert(c.box) for c in scene.people)
    if len(local) != 1 or len(wide) != 1:
        return None
    a, b = local[0], wide[0]
    if (a.conf < .42 or b.conf < .23 or a.iou(b) < .42 or abs(a.x-b.x) > .66*d
            or abs(a.t-b.t) > .68*d):
        return None
    return a, b


def _fabric(im, center, d):
    # Optical flow is luminance only. Independently require the dark
    # fabric and its lighter, contiguous jersey border through the occlusion.
    x, y = center
    u, v, r = round(float(x)), round(float(y)), round(.4*d)
    if min(u, v, im.shape[1]-1-u, len(im)-1-v) < r:
        return False
    b, g, red = cv2.split(im[v-r:v+r+1, u-r:u+r+1].astype(np.int16))
    rows, cols = np.ogrid[-r:r+1, -r:r+1]
    near = np.hypot(cols+u-x, rows+v-y) < .36*d
    dark = near & (b < 77) & (g < 61) & (red < 65) & (b-red < 32) & (abs(g-red) < 18)
    pale = near & (red > 90) & (b > 100) & (abs(red-b) < 27) & (g > 93)
    if dark.sum() < .1*d*d or pale.sum() < .01*d*d:
        return False
    return bool((pale & (cv2.dilate(dark.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)).sum()
                >= .006*d*d)


def trace(model, images, scenes, shots, arms, window, check):
    d = window.size
    edges = [_edge(a, d, exposed=i > 0) for i, a in enumerate(arms)]
    if (not all(edges) or len(edges) != 5 or len(shots) < 11
            or any(not wrist_motion.matches(a, b, "patch", "center", d, .35, .13)
                   for a, b in zip(edges, edges[1:]))):
        return None
    l, t, w, _ = window.crop
    mirrored = window.side < 0

    def flip(b):
        if not mirrored:
            return b
        return type(b)(w-1-b.r, b.t, w-1-b.l, b.b, b.conf)

    def world(p):
        return [round(float(l+(w-1-p[0] if mirrored else p[0])), 3), round(float(t+p[1]), 3)]

    gray = [e.gray for e in edges]
    for p in shots[len(edges):]:
        im = images[p.pts]
        gray.append(cv2.cvtColor(cv2.flip(im, 1) if mirrored else im, cv2.COLOR_BGR2GRAY))
    check()
    forward = _track(gray, edges[0].center, d, .20, edges[0].patch)
    if not forward:
        return None
    path, count, span = forward
    shift = np.diff(path, axis=0)/d
    if (count < 8 or span < .18*d or abs(path[0, 0]-path[-1, 0]) < 1.5*d
            or np.max(np.linalg.norm(shift, axis=1)) > .83
            or np.max(np.linalg.norm(np.diff(shift, axis=0), axis=1)) > .29
            or any(dist(p, e.center) > .34*d for p, e in zip(path, edges))):
        return None
    for p, xy in zip(shots[1:], path[1:]):
        im = images[p.pts]
        if not _fabric(cv2.flip(im, 1) if mirrored else im, xy, d):
            return None
    at = {s.pts: s for s in scenes}
    bodies, reverse = [], []
    last = None
    for index in (-2, -1):
        check()
        tick = shots[index].pts
        local = [flip(b) for b in model.persons(images[tick])]
        result = _body(path[index], local, at[tick], lambda b: flip(b.shift(-l, -t)), d)
        if not result:
            return None
        box, wide = result
        if last and last.iou(box) < .62:
            return None
        bodies.append(dict(pts=tick, local=flip(box).shift(l, t).rounded(),
                           wide=flip(wide).shift(l, t).rounded()))
        last = box
        stop = len(gray)+index+1
        back = _landing(gray[:stop], path[:stop], local, d)
        if not back or back[0] != last:
            return None
        reverse.append(back)
    views = [dict(pts=q.pts, wrist=world(a.center), tip=world(a.tip), elbow=world(a.end),
                  sleeve=world(e.center), border=len(e.trim))
             for q, a, e in zip(shots, arms, edges)]
    info = dict(forward=count, reverse=[b[1] for b in reverse],
                error=round(max(b[2] for b in reverse)/d, 4), bodies=bodies,
                shoulder=[[q.pts, *world(p)] for q, p in zip(shots, path)])
    return views, info
