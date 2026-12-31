"""Attach a jersey patch to actual release pixels, even when a raised hand
changes the detector's estimate of full-body height. Memory only.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import dist

import cv2
import numpy as np

from . import kit_texture
from .media import frames
from .vision import is_repeat


@dataclass
class Burst:
    stamp: int
    origin: tuple
    images: dict
    hues: list


def _follow(images):
    """Successive independent shirt observations after release. A second
    peak, texture loss or inconsistent reverse motion vetoes the handoff.
    """
    for a, b in zip(images, images[1:]):
        offsets = []
        for target, tmpl in ((a, b), (b, a)):
            roi = tmpl[9:43, 9:43]
            score = cv2.matchTemplate(target, roi, cv2.TM_CCOEFF_NORMED)
            _, high, _, pt = cv2.minMaxLoc(score)
            y, x = np.ogrid[:19, :19]
            rival = score[np.hypot(x-pt[0], y-pt[1]) >= 6].max()
            if roi.std() < .15 or high < .79 or high-rival < .10 or dist(pt, (9, 9)) > 6:
                return False
            offsets.append(np.array(pt)-9)
        if np.linalg.norm(sum(offsets)) > 2.5:
            return False
    return True


def burst(tools, video, anchor, lead, check):
    d, x, y = anchor.panel.d, anchor.panel.x, anchor.panel.y
    t = anchor.period/video.base
    before = round(.1/float(anchor.period)) if lead else 0
    start = anchor.pts-before*int(t)
    if t.denominator != 1 or start < video.start:
        return None
    l, top, size = 2*round((x-4*d)/2), 2*round((y-4*d)/2), 2*round(4*d)
    if min(l, top) < 0 or l+size > video.width or top+size > video.height:
        return None
    times = [start+i*int(t) for i in range(before+3)]
    ims = {}
    prior = None
    for f in frames(tools, video, start, times[-1]+1, crop=(l, top, size, size)):
        check()
        if len(ims) >= len(times) or prior is not None and is_repeat(prior, f.image):
            return None
        prior = ims[f.pts] = f.image
    if list(ims) != times:
        return None
    hues, chips = [], []
    for u in times[-3:]:
        center = anchor.views[u][0]-l, anchor.views[u][1]-top
        hue = kit_texture.hue_at(ims[u], center, d)
        if hue is None:
            return None
        hues.append(hue)
        wide = round(2.12*d)
        roi = cv2.getRectSubPix(ims[u], (wide, wide), center)
        chips.append(kit_texture.signal(cv2.resize(roi, (52, 52)), hue))
    if not _follow(chips):
        return None
    return Burst(anchor.pts, (l, top), ims, hues)


def _carry(a, b, grid, d):
    pts = grid[7:-7:3, 6:-6:3].reshape(-1, 2).copy()
    opts = dict(winSize=(13, 13), maxLevel=2, criteria=(3, 15, .01))
    nxt, ok, err = cv2.calcOpticalFlowPyrLK(a, b, pts, None, **opts)
    rev, back, _ = cv2.calcOpticalFlowPyrLK(b, a, nxt, None, **opts)
    good = ((ok.ravel()+back.ravel() == 2) & (np.linalg.norm(rev-pts, axis=1) < 1.4) &
            (err.ravel() < 18) & (np.linalg.norm(nxt-pts, axis=1) < .75*d))
    design = np.c_[pts, np.ones(len(pts))]
    for _ in range(2):
        if good.sum() < 25:
            return None
        affine, _, rank, _ = np.linalg.lstsq(design[good], nxt[good], rcond=None)
        if rank < 3:
            return None
        good &= np.linalg.norm(design@affine-nxt, axis=1) < 2.
    if (good.sum() < 24 or not .68 < np.linalg.det(affine[:2]) < 1.45
            or np.linalg.norm(affine[:2]-np.eye(2)) > .38):
        return None
    return (grid@affine[:2]+affine[2]).astype(np.float32)


def _unchanged(burst, center, d):
    """Check the majority of a dense grid on the mark, not a correlation
    dominated by the surrounding unprinted shirt. Reject a local switch.
    """
    x, y = np.rint(np.array(center)*2-burst.origin).astype(int)
    rx, ry = round(.39*d), round(.32*d)
    gy, gx = np.mgrid[y-ry:y+ry+1, x-rx:x+rx+1]
    points = np.stack((gx, gy), -1).astype(np.float32).reshape(-1, 2)
    width = 2*round(.23*d)+1
    opts = dict(winSize=(width, width), maxLevel=2, criteria=(3, 18, .01))

    def samples(im, pts):
        pos = pts.reshape(-1, 1, 2)
        return cv2.remap(im, pos, None, cv2.INTER_LINEAR).reshape(-1, 3).astype(np.float32)

    images = list(burst.images.values())[-3:]
    for a, b in zip(images, images[1:]):
        ga, gb = (cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in (a, b))
        nxt, ok, _ = cv2.calcOpticalFlowPyrLK(ga, gb, points, None, **opts)
        rev, back, _ = cv2.calcOpticalFlowPyrLK(gb, ga, nxt, None, **opts)
        visible = ((ok.ravel()+back.ravel() == 2) & (np.linalg.norm(rev-points, axis=1) < 1.4)
                   & (np.linalg.norm(nxt-points, axis=1) < .75*d))
        delta = samples(a, points)-samples(b, nxt)
        stable = visible & (np.abs(delta).mean(1) < 20) & (abs(delta[:, 0]-delta[:, 2]) < 14)
        if visible.mean() < .6 or stable.mean() <= .5:
            return False
        points = nxt
    return True


def exposed(anchor, burst, marks, target):
    """Measure the actual release, with a local coordinate grid carried
    forward from within the interval. Never copy an earlier pattern.
    """
    at = {v.pts: v for v in marks}
    d = anchor.panel.d
    first = next(iter(burst.images))
    if (first not in at or anchor.pts not in at or anchor.pts != burst.stamp
            or not _unchanged(burst, at[anchor.pts].center, d)):
        return None
    x, y = np.array(at[first].center)*2-burst.origin
    # Scale from the nearby ball, independent of lifted hands and legs.
    step = 7.5*d/160
    yy, xx = np.mgrid[:38, :42].astype(np.float32)
    grid = np.stack([(xx-20.5)*step+x, (yy-18.5)*step+y], axis=-1).astype(np.float32)
    prev = patch = None
    for t, im in burst.images.items():
        if t not in at:
            return None
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        if prev is not None:
            grid = _carry(prev, g, grid, d)
        if grid is None or grid.min() < 1 or grid.max() >= min(im.shape[:2])-1:
            return None
        if dist(grid.mean(axis=(0, 1))+burst.origin, np.array(at[t].center)*2) > .38*d:
            return None
        observed = kit_texture.signal(cv2.remap(im, grid, None, cv2.INTER_LINEAR), target)
        if observed.std() < .14 or (patch is not None and
                cv2.matchTemplate(observed, patch, cv2.TM_CCOEFF_NORMED)[0, 0] < .74):
            return None
        if t == anchor.pts:
            return observed
        prev, patch = g, observed
    return None
