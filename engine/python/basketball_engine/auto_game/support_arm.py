"""Trace a visible arm into a moving sleeveless top, independent of numbers and names.

This is deliberately limited to cleanly exposed skin and a contrasting garment.
A bare hand near a person, a printed number or a merged box is never sufficient.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot

import cv2
import numpy as np

from . import reach, sleeve


@dataclass
class Limb:
    wrist: tuple
    lower: tuple
    joint: tuple
    opposite: tuple
    gap: float
    length: float
    width: float
    side: int

    @property
    def center(self):
        return tuple((a+b)/2 for a, b in zip(self.joint, self.opposite))


def _panel(image, skin, joint, scale, level):
    """Look both ways. Require a single exposed opposite arm on the same panel."""
    x, y = joint
    length = round(2.2*scale)
    h = round(.68*scale)
    if min(x, image.shape[1]-1-x) < length or min(y, image.shape[0]-y) < h:
        return []
    dark = (cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) < 62-6*level) & (image[:, :, 0] < 86-5*level) & ~skin
    matches = []
    for direction in (1, -1):
        region = np.s_[y-h:y+h, x:x+direction*length:direction]
        _, labels, clothes, _ = cv2.connectedComponentsWithStats(dark[region].astype(np.uint8), 8)
        fabric = [i for i, (l, _, w, b, n) in enumerate(clothes) if i and
                  l < .15*scale and w > 1.1*scale and b > scale and n > .67*scale**2]
        if len(fabric) != 1:
            continue
        material = labels == fabric[0]
        _, arms, stats, _ = cv2.connectedComponentsWithStats(skin[region].astype(np.uint8), 8)
        options = [(i, int(l), int(t)) for i, (l, t, w, b, n) in enumerate(stats) if i and
                   .95*scale < l < 1.85*scale and -.6*scale < t-h < .35*scale
                   and w > .2*scale and b > .37*scale and n > .14*scale**2]
        if len(options) != 1:
            continue
        index, far, t = options[0]
        inside = material[:, round(.13*scale):round(.36*scale)]
        outside = material[:, far-round(.26*scale):far]
        if (inside.mean() < .23 or outside.mean() < .25 or material[:, round(.18*scale):far].mean() < .43):
            continue
        band = arms[:, far:far+round(.25*scale)] == index
        if band.sum() >= .06*scale**2:
            matches.append((direction, (x+direction*far, y+t-h)))
    return matches


def _anatomy(im, delta, ball, scale, cut, level):
    """Keep competing branches separate. Never close a gap between two arms."""
    blue, green, red = cv2.split(im.astype(np.int16))
    skin = ((red >= 55+level*3) & (red-green >= 6+level) & (green-blue >= -2)
            & (red-blue >= 16+2*level) & (red < 245) & (green > 25))
    yy, xx = np.ogrid[:im.shape[0], :im.shape[1]]
    raw = skin & ((yy >= cut) | (delta >= 18+4*level))
    dx, dy = xx-ball.x, yy-ball.y
    r = np.hypot(dx, dy)/ball.d
    near = raw & (dy >= .4*ball.d) & (dy < 4.4*ball.d) & (abs(dx) < 1.35*ball.d) & (r > .49)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(near.astype(np.uint8), 8)
    candidates = []
    for i, (_, y, _, h, n) in enumerate(stats):
        if not i or n < .09*scale**2 or h < .4*scale:
            continue
        area = labels == i
        gap = float(r[area].min())
        if gap < 1.55:
            candidates.append((area, int(y), int(h), gap))
    if len(candidates) != 1:
        return None
    area, y, h, gap = candidates[0]
    yy, xx = np.nonzero(area)
    lines = np.bincount(yy-y)
    if not .77*scale < h < 3.42*scale or max(lines) > .59*scale or np.quantile(lines, .15) < .09*scale:
        return None
    # A large hole in the middle or a fork can conceal a switch to a defender.
    edge = round(.14*scale)
    starts = np.r_[0, lines.cumsum()[:-1]]
    span = np.maximum.reduceat(xx, starts)-np.minimum.reduceat(xx, starts)+1
    if (lines[edge:-edge].min() < .075*scale or np.max((span-lines)[edge:-edge]) > .09*scale
            or span.max() > .56*scale):
        return None
    # The widest part of a fork cannot stand in for a tip reaching the ball.
    # Erode the narrowest bridges and re-check the component connected to the arm.
    if gap < .71:
        core = cv2.erode(area.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)))
        _, cores, stats, _ = cv2.connectedComponentsWithStats(core, 8)
        if len(stats) < 2:
            return None
        body = cores == 1+int(np.argmax(stats[1:, 4]))
        if r[body].min() > .59 or np.nonzero(body)[0].max() < y+h-.18*scale:
            return None
    mid = np.bincount(yy-y, weights=xx)/lines
    if np.ptp(mid) > .82*scale:
        return None
    origin = (int(round(mid[-3:].mean())), y+h)
    panels = _panel(im, skin, origin, scale, level)
    if len(panels) != 1:
        return None
    side, peer = panels[0]

    def point(f):
        i = round(f*(h-1))
        return float(np.mean(mid[i-2:i+3])), float(y+i)

    return Limb(point(.1), point(.80), origin, peer, gap, h, float(np.median(lines)), side)


def _wrist(grays, limbs, scale):
    # A single tip feature is unreliable when a turning ball crosses a bright
    # wall. Track small patches at the distal arm in each direction. Require
    # local texture to return to the wrist, independent of the shoulder flow.
    step = max(1, round(.06*scale))
    mesh = np.mgrid[-3:4, -1:7].reshape(2, -1).T.astype(np.float32)*step
    win = 2*round(.1*scale)+1
    points = [mesh+np.array(p.wrist, np.float32) for p in limbs]
    def track(i, j, p):
        return cv2.calcOpticalFlowPyrLK(grays[i], grays[j], p, None, winSize=(win, win), maxLevel=2)

    for i in range(1, len(grays)):
        for a, b in ((i-1, i), (i, i-1)):
            moved, ok, err = track(a, b, points[a])
            back, valid, _ = track(b, a, moved)
            supported = ((ok[:, 0] > 0) & (valid[:, 0] > 0) & (err[:, 0] < 25)
                         & (np.linalg.norm(back-points[a], axis=1) < .08*scale)
                         & (np.linalg.norm(moved-points[b], axis=1) < .25*scale)
                         & ((points[a][:, 1]-moved[:, 1])*(b-a) > .07*scale))
            if (supported.sum() < 3 or np.linalg.norm(np.ptp(mesh[supported], axis=0)) < .10*scale):
                return False
    return True


def _moves(frames, limbs, scale):
    """Track both directions at the garment edges and lower end of the lifted arm."""
    grays = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in frames]
    pts = [np.array([p.lower, p.joint, p.opposite, p.center], np.float32) for p in limbs]
    size = 2*round(.24*scale)+1

    def follow(i, k, seeds):
        p, ok, err = cv2.calcOpticalFlowPyrLK(grays[i], grays[k], seeds, None, winSize=(size, size), maxLevel=2)
        return p, bool(ok.all() and err.max() < 25)

    for j in range(1, len(pts)):
        for a, b in ((j-1, j), (j, j-1)):
            tracked, ok = follow(a, b, pts[a])
            if not ok:
                return False
            back, valid = follow(b, a, tracked)
            if (not valid or np.linalg.norm(back-pts[a], axis=1).max() > .08*scale
                    or np.linalg.norm(tracked-pts[b], axis=1).max() > .22*scale):
                return False
    return _wrist(grays, limbs, scale)


def assess(images, balls, scale):
    """Require three prior images, four holds and two clear separations."""
    stamps = list(balls)
    if (not 22 <= scale <= 46 or len(images) != 9 or len(stamps) != 6 or stamps != list(images)[3:]
            or list(images) != sorted(images)):
        return None
    ref = reach._reference(list(images.values())[:3])
    cutoff = round(balls[stamps[0]].y-.18*scale)
    limbs = []
    for j, t in enumerate(stamps):
        b, im = balls[t], images[t]
        delta = cv2.absdiff(im, ref).max(axis=2)
        moving = im.copy()
        moving[delta < 17] = 0
        local = b.x, b.y, b.d, b.conf
        if (not sleeve._orange(im, local) or sleeve._extra(moving, local)
                or (j < 4 and sleeve._extra(im, local))
                or (j and reach.is_repeat(images[stamps[j-1]], im))):
            return None
        a, c = [_anatomy(im, delta, b, scale, cutoff, level) for level in (0, 1)]
        if (not a or not c or a.side != c.side or abs(a.gap-c.gap) > .12
                or max(hypot(x-u, y-v) for (x, y), (u, v) in zip(
                    (a.joint, a.lower, a.wrist, a.opposite), (c.joint, c.lower, c.wrist, c.opposite))) > .18*scale):
            return None
        if (j < 4 and (max(a.gap, c.gap) > .56 or abs(a.wrist[0]-b.x) > .38*scale)
                or j >= 4 and min(a.gap, c.gap) < .71):
            return None
        limbs.append(a)
    if (len({p.side for p in limbs}) > 1 or limbs[-1].gap-limbs[-2].gap < .18
            or limbs[3].length-limbs[0].length < .72*scale
            or limbs[0].joint[1]-limbs[3].joint[1] < .55*scale):
        return None
    for a, b in zip(limbs, limbs[1:]):
        if (a.wrist[1]-b.wrist[1] < .06*scale or abs(a.length-b.length) > .84*scale
                or abs(a.width-b.width) > .18*scale or abs(a.wrist[0]-b.wrist[0]) > .36*scale
                or abs(a.joint[0]-b.joint[0]) > .27*scale
                or not -.16*scale <= a.joint[1]-b.joint[1] <= .65*scale
                or hypot(a.opposite[0]-b.opposite[0], a.opposite[1]-b.opposite[1]) > .54*scale):
            return None
    return limbs if _moves([images[t] for t in stamps], limbs, scale) else None
