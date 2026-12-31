"""Independent torso, hip and leg motion during loss of a visible print."""
from __future__ import annotations

from math import dist
from statistics import median

import cv2
import numpy as np

from .media import frames
from .vision import is_repeat


def _progress(images, start, end):
    z = min(start.h, end.h)
    rows = np.linspace(.205, .93, 15)
    cols = np.linspace(-.11, .11, 7)
    y, x = np.meshgrid(rows, cols, indexing="ij")
    grid = np.stack((start.x+x*start.h, start.t+y*start.h), axis=-1).reshape(-1, 2).astype(np.float32)
    good = np.ones(len(grid), dtype=bool)
    width = 2*round(.065*z)+1
    options = dict(winSize=(width, width), maxLevel=2, criteria=(3, 14, .02))
    p = grid
    for a, b in zip(images, images[1:]):
        q, ok, err = cv2.calcOpticalFlowPyrLK(a, b, p, None, **options)
        r, back, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **options)
        good &= ((ok.ravel()+back.ravel() == 2) & (err.ravel() < 24)
                 & (np.linalg.norm(r-p, axis=1) < 1.75) & (np.linalg.norm(q-p, axis=1) < .25*z))
        p = q
    late = np.stack((end.x+x*end.h, end.t+y*end.h), axis=-1).reshape(-1, 2)
    keep = good & (np.linalg.norm(p-late, axis=1) < .17*z)
    motion = []
    for indices in np.split(np.arange(len(grid)), 3):
        valid = indices[keep[indices]]
        delta = (p-grid)[valid]
        if len(delta) < 4:
            return None
        shift = np.median(delta, axis=0)
        support = np.count_nonzero(np.linalg.norm(delta-shift, axis=1) < .085*z)
        motion.append((int(support), shift/z))
    return motion


def _interval(images, a, b):
    f, r = _progress(images, a, b), _progress(images[::-1], b, a)
    if not f or not r:
        return None
    use = min(min(t[0] for t in f), min(t[0] for t in r))
    reverse = max(float(np.linalg.norm(u[1]+v[1])) for u, v in zip(f, r))
    bend = max(float(dist(x[1], y[1])) for motion in (f, r) for x, y in zip(motion, motion[1:]))
    if use < 10 or reverse > .065 or bend > .095:
        return None
    return use, reverse, bend


def _seams(part):
    # Check the edge of the shorts independently across the whole turn.
    # A valid hem does not assert that a shoe is visible from this angle.
    groups = [[], [], []]
    for i, v in enumerate(part):
        if v.edge and v.edge[0] >= 11 and 26 <= v.edge[1] <= 52:
            groups[3*i//len(part)].append(v)
    if min(map(len, groups)) < 2 or sum(map(len, groups)) < .6*len(part):
        return None
    heights = [median(v.edge[1] for v in g) for g in groups]
    if max(heights)-min(heights) > 12:
        return None
    return [[v.pts for v in g] for g in groups]


def _crop(part, video):
    def limits(axis, limit):
        start = max(0, 2*int(min(getattr(v.box, axis)-.68*v.box.h for v in part)/2))
        end = min(limit//4*2, 2*int(max(getattr(v.box, axis)+.68*v.box.h for v in part)/2))
        return start, end-start
    x, w = limits("x", video.width)
    y, h = limits("y", video.height)
    if not (64 <= w <= 1536 and 64 <= h <= 1080):
        return None
    return 2*x, 2*y, 2*w, 2*h


def verify(tools, video, part, period, check):
    hem, crop = _seams(part), _crop(part, video)
    if not hem or not crop:
        return None
    x, y, width, _ = crop
    boxes = [q.box.shift(-x/2, -y/2) for q in part]
    samples, stamps, checks = [], [], []
    previous = None
    i = 0
    for f in frames(tools, video, part[0].pts, part[-1].pts+1, width=width//2, crop=crop):
        check()
        if (not stamps and f.pts != part[0].pts or stamps and
                ((f.pts-stamps[-1])*video.base != period or is_repeat(previous, f.image))):
            return None
        previous = f.image
        samples.append(cv2.cvtColor(f.image, cv2.COLOR_BGR2GRAY))
        stamps.append(f.pts)
        if len(samples) > 6 or f.pts > part[i+1].pts:
            return None
        if f.pts == part[i+1].pts:
            obs = _interval(samples, boxes[i], boxes[i+1])
            if not obs:
                return None
            checks.append(obs)
            samples = samples[-1:]
            i += 1
    if i+1 != len(part) or not checks:
        return None
    return dict(start=stamps[0], end=stamps[-1], pts=stamps, seams=hem,
                min_points=min(k for k, _, _ in checks),
                max_reverse=round(max(r for _, r, _ in checks), 4),
                max_bend=round(max(b for _, _, b in checks), 4))
