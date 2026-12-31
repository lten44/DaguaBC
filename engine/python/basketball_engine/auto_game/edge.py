"""Check that a shooter at the edge is the person who subsequently comes into view.

Only features that were already visible while holding the ball can be used.
All local images and point coordinates expire with this short verification.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil, floor

import cv2
import numpy as np

from .media import frames


@dataclass(frozen=True)
class EdgeProof:
    first: tuple[int, ...]
    second: tuple[int, ...]
    evidence: dict


def _seeds(gray, box, top, bottom):
    mask = np.zeros_like(gray)
    # No corners from padding or from the figure's head. Leave space for
    # the full multiscale optical-flow neighbourhood at the image border.
    l = max(26, int(box.x-.36*box.w))
    r = min(gray.shape[1]-26, int(box.x+.36*box.w))
    if l >= r:
        return np.empty((0, 2), np.float32)
    mask[int(box.t+top*box.h):int(box.t+bottom*box.h), l:r] = 255
    points = cv2.goodFeaturesToTrack(gray, 130, .003, max(6., .014*box.h), mask=mask, blockSize=5)
    return points.reshape(-1, 2) if points is not None else np.empty((0, 2), np.float32)


def _survive(points, image):
    h, w = image.shape
    return ((points[:, 0] > 25) & (points[:, 0] < w-25) &
            (points[:, 1] > 25) & (points[:, 1] < h-25))


def _flow(stamps, images, bodies, inward):
    origin = bodies[stamps[0]]
    shirt = _seeds(images[0], origin, .24, .51)
    shorts = _seeds(images[0], origin, .52, .72)
    if min(len(shirt), len(shorts)) < 3:
        return None
    start = np.vstack((shirt, shorts))
    moves = [start]
    live = _survive(start, images[0])
    options = dict(winSize=(17, 17), maxLevel=1,
                   criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 24, .01))
    for j, t in enumerate(stamps[1:], 1):
        prev, now, p = images[j-1], images[j], moves[-1]
        q, status, _ = cv2.calcOpticalFlowPyrLK(prev, now, p, None, **options)
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(now, prev, q, None, **options)
        live &= ((status.ravel() > 0) & (reverse.ravel() > 0) & _survive(q, now) &
                 (np.linalg.norm(back-p, axis=1) < 1.6))
        if t in bodies:
            body = bodies[t]
            u, v = (q[:, 0]-body.l)/body.w, (q[:, 1]-body.t)/body.h
            live &= (u > .025) & (u < .975) & (v > .155) & (v < .84)
        if min(live[:len(shirt)].sum(), live[len(shirt):].sum()) < 3:
            return None
        moves.append(q)
    # Retrace end to start without re-initializing on a new patch.
    p = moves[-1]
    for j in range(len(stamps)-1, 0, -1):
        p, ok, _ = cv2.calcOpticalFlowPyrLK(images[j], images[j-1], p, None, **options)
        live &= ((ok.ravel() > 0) & _survive(p, images[j-1]) &
                 (np.linalg.norm(moves[j-1]-p, axis=1) < .02*origin.h))
    end = moves[-1]
    displacement = inward*(end[:, 0]-start[:, 0])
    live &= displacement > .085*origin.h
    # A reversible flow field alone is not a proof of identity. With two
    # different textured shirts optical flow can map the old corner to a
    # different corner and back. Check adjacent patches AND the original.
    for i in np.flatnonzero(live):
        patches = []
        for image, pts in zip(images, moves):
            block = cv2.getRectSubPix(image, (13, 13), tuple(pts[i])).astype(np.float32)
            block -= block.mean()
            norm = np.linalg.norm(block)
            if norm < 26:
                live[i] = False
                break
            patches.append(block.ravel()/norm)
        if live[i]:
            rows = np.stack(patches)
            adjacent = (rows[1:]*rows[:-1]).sum(axis=1)
            reference = rows @ rows[0]
            if min(adjacent) < .75 or min(reference) < .50 or np.median(reference) < .78:
                live[i] = False
    # The old points have to travel with both garments. Static fence texture
    # and a strip disappearing toward the outside are not evidence.
    shirt_idx = np.flatnonzero(live[:len(shirt)])
    shorts_idx = len(shirt)+np.flatnonzero(live[len(shirt):])
    if min(len(shirt_idx), len(shorts_idx)) < 3:
        return None
    for part in (shirt_idx, shorts_idx):
        if (np.linalg.norm(np.ptp(start[part], axis=0)) < .038*origin.h or
                np.linalg.norm(np.ptp(end[part], axis=0)) < .038*origin.h):
            return None
    for sample in moves:
        upper = np.median(sample[shirt_idx], axis=0)
        lower = np.median(sample[shorts_idx], axis=0)
        if (lower[1]-upper[1] < .105*origin.h or
                abs(lower[0]-upper[0]) > .34*origin.h):
            return None
    upper, lower = (float(np.median(displacement[ids])) for ids in (shirt_idx, shorts_idx))
    if abs(upper-lower) > .10*origin.h:
        return None
    return dict(upper=len(shirt_idx), lower=len(shorts_idx), frames=len(stamps),
                displacement=[round(upper, 1), round(lower, 1)],
                backward_error=round(float(np.max(np.linalg.norm(p[live]-start[live], axis=1))/origin.h), 5))


def _span(tracks, p, trusted, base, width):
    if not trusted or p.pts not in trusted or not p.held or not p.depart:
        return None
    if (p.score < 1.0 or len(p.held) < 4 or len(p.depart) < 3 or p.box.h < 180 or
            not .26 < p.box.w/p.box.h < .74 or min(p.box.l, width-p.box.r) > .015*p.box.h):
        return None
    trace = tracks.traces[p.key].points
    start = max(t for t in p.held)
    if start not in trusted or not 0 < (p.pts-start)*base*1000 <= 65:
        return None
    sign = 1 if p.box.l < width-p.box.r else -1
    valid = []
    entered = None
    for t in sorted(t for t in tracks.at if t >= start):
        if ((t-p.pts)*base*1000 > 1250 or t not in trusted or
                (valid and (t-valid[-1])*base*1000 > 55)):
            break
        body = trace[t]
        box = body.box
        if (body.occlusion > .155 or box.conf < .40 or body.look is None or
                (t, p.key) in tracks.ambiguous or not .64 < box.h/p.box.h < 1.48):
            break
        if entered is None:
            if (t-p.pts)*base*1000 > 500:
                return None
            if min(box.l, width-box.r) >= .085*box.h:
                if (t-p.pts)*base*1000 < 100:
                    return None
                entered = t
        elif min(box.l, width-box.r) < .075*box.h:
            break
        valid.append(t)
    if entered is None:
        return None
    first = tuple(t for t in valid if 0 <= (t-entered)*base*1000 < 360)
    second = tuple(t for t in valid if 360 <= (t-entered)*base*1000 <= 960)
    if (min(len(first), len(second)) < 5 or (second[-1]-second[0])*base*1000 < 240 or
            (first[-1]-first[0])*base*1000 < 240):
        return None
    stop = next(t for t in first if (t-entered)*base*1000 >= 120)
    boxes = {t: trace[t].box for t in valid if t <= stop}
    return first, second, boxes, sign


def verify_entry(tools, video, tracks, p, trusted):
    window = _span(tracks, p, trusted, video.base, video.width)
    if not window:
        return None
    first, second, boxes, sign = window
    left = max(0, floor(min(b.l for b in boxes.values()))-60)
    right = min(video.width, ceil(max(b.r for b in boxes.values()))+60)
    top = max(0, floor(min(b.t for b in boxes.values()))-60)
    bottom = min(video.height, ceil(max(b.b for b in boxes.values()))+60)
    rect = (left, top, right-left, bottom-top)
    if min(rect[2:]) < 96 or rect[2]*rect[3] > 1_000_000:
        return None
    images, stamps = [], []
    for f in frames(tools, video, min(boxes), max(boxes)+1, width=4096, crop=rect):
        if len(images) >= 52 or (stamps and (f.pts-stamps[-1])*video.base*1000 > 45):
            return None
        images.append(cv2.cvtColor(f.image, cv2.COLOR_BGR2GRAY))
        stamps.append(f.pts)
    if not set(boxes).issubset(stamps):
        return None
    check = _flow(stamps, images, {t: box.shift(-left, -top) for t, box in boxes.items()}, sign)
    if not check:
        return None
    return EdgeProof(first, second, dict(check, start=stamps[0], stop=stamps[-1], entered=first[0]))
