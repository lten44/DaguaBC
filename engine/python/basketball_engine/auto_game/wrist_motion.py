"""Require a rotating forearm, wrist band and exposed hand before locating a shot.

This narrow test is for a contrasting wrist band. Other kinds of clothing
remain eligible for the other release checks, never for a guessed owner.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import dist

import cv2
import numpy as np


@dataclass
class Arm:
    center: np.ndarray
    tip: np.ndarray
    end: np.ndarray
    band: np.ndarray
    elbow: np.ndarray
    palm: np.ndarray
    contact: np.ndarray
    gap: float
    sleeve: np.ndarray
    trim: np.ndarray
    gray: np.ndarray

    @property
    def fingers(self):
        return self.palm[len(self.band):]


def _layers(mask, d, lo, hi):
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    for j, (l, t, w, h, n) in enumerate(stats[1:], 1):
        if (lo*d*d <= n <= hi*d*d and min(t, l) > 0
                and t+h < mask.shape[0] and l+w < mask.shape[1]):
            y, x = np.where(labels[t:t+h, l:l+w] == j)
            yield np.float32(np.column_stack((x+l, y+t)))


def _distance(a, b):
    return np.linalg.norm(a[:, None, :]-b[None, :, :], axis=2).min(axis=1)


def _bands(mask, x, y, d):
    small = []
    for z in _layers(mask, d, .015, .12):
        u, v = z.mean(axis=0)
        w, h = np.ptp(z, axis=0)
        if (.07*d <= min(w, h) and max(w, h) < .53*d and .31*d < v-y < 2.67*d
                and -.35*d < u-x < 1.6*d):
            small.append(z)
    groups = []
    while small:
        a = small.pop()
        near = [i for i, q in enumerate(small) if dist(a.mean(axis=0), q.mean(axis=0)) < .43*d]
        if len(near) > 1:
            return []
        if near:
            a = np.vstack((a, small.pop(near[0])))
        if max(np.ptp(a, axis=0)) < .58*d:
            groups.append(a)
    return groups


def _contact(b, g, r, delta, x, y, center, d):
    # In a tight hold the palm can disappear behind the disk. Never
    # count the dark band itself as the exposed skin touching the ball.
    rows, cols = np.ogrid[:len(b), :b.shape[1]]
    dx, dy = center-(x, y)
    length = np.hypot(dx, dy)
    along = ((cols-x)*dx+(rows-y)*dy)/length
    across = ((cols-x)*dy-(rows-y)*dx)/length
    zone = ((abs(across) < .205*d) & (along > .47*d) & (along < length+.005*d)
            & (np.hypot(cols-x, rows-y) > .493*d))
    uncovered = ((r >= 70) & (g >= 52) & (b >= 36) & (b-r <= 13) & (r-g >= -6)
                 & (r-b < 35) & (delta >= 15))
    return max(_layers(uncovered & zone, d, .004, .32), key=len, default=np.empty((0, 2), np.float32))


def _other_touch(changed, radius, body, palm, d):
    mask = np.zeros(changed.shape, np.uint8)
    x, y = np.vstack((body, palm)).T.astype(int)
    mask[y, x] = 1
    remain = changed & (radius > .56) & (radius < 1.75) & (cv2.dilate(mask, np.ones((5, 5), np.uint8)) == 0)
    for part in _layers(remain, d, .022, 10):
        x, y = part.T.astype(int)
        if radius[y, x].min() < .86:
            return True
    return False


def _arms(im, bg, x, y, d, level):
    b, g, r = cv2.split(im.astype(np.int16))
    rows, cols = np.ogrid[:len(b), :b.shape[1]]
    delta = cv2.absdiff(im, bg).max(axis=2)
    radius = np.hypot(cols-x, rows-y)/d
    outside = (radius > .53) & (rows > y-.09*d)
    band = (b < 78-level) & (r < 65-level) & (g < 55-level) & (delta >= 15+level) & outside
    arm = ((r >= 75+level) & (b >= 26) & (r-b >= -11+level) & (r-g >= -4)
           & (delta >= 18+level) & outside)
    # Reject a second changed edge even for dark gloves.
    changed = ((r >= 62) & (b >= 23) & (r-b >= -12) & (r-g >= -7) & (delta >= 14)) | (delta >= 24)
    dark = (b < 77-level) & (r < 65-level) & (g < 61-level) & outside
    light = (r > 94) & (b > 102) & (np.abs(r-b) < 23) & (g > 95) & outside
    parts = list(_layers(arm, d, .03, .95))
    result = []
    for patch in _bands(band, x, y, d):
        cx, cy = center = patch.mean(axis=0)
        for body in parts:
            if (not .20*d*d <= len(body) < .79*d*d or body[:, 1].max()-cy < .64*d
                    or body[:, 1].min() < cy-.22*d):
                continue
            gap = _distance(body, patch)
            if gap.min() > .24*d or np.count_nonzero(gap < .34*d) < .026*d*d:
                continue
            length = np.linalg.norm(body-center, axis=1)
            end = body[length >= np.percentile(length, 90)].mean(axis=0)
            if not .78*d < dist(end, center) < 2.22*d or end[0]-cx < -.55*d:
                continue
            caps = [z for z in parts if z is not body and len(z) < .32*d*d
                    and z[:, 1].mean() < cy and min(_distance(z, patch)) < .23*d]
            palm = np.vstack([patch, *caps])
            if (len(caps) > 1 or max(np.ptp(palm, axis=0)) > 1.07*d
                    or _other_touch(changed, radius, body, palm, d)):
                return []
            radii = np.linalg.norm(palm-[x, y], axis=1)/d
            tip = palm[radii <= radii.min()+.12].mean(axis=0)
            elbow = body[np.linalg.norm(body-end, axis=1) < .61*d]
            contact = _contact(b, g, r, delta, x, y, center, d)
            if len(contact) and np.linalg.norm(contact-[x, y], axis=1).min() > .57*d and radii.min() < .65:
                return []
            result.append(Arm(center, tip, end, patch, elbow, palm, contact, float(radii.min()),
                              dark, light, cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)))
    return result


def move(a, b, pts, d, radius):
    """Unseeded motion with per-point round-trip validation."""
    k = 2*round(radius*d)+1
    cfg = dict(winSize=(k, k), maxLevel=2, criteria=(3, 24, .02))
    q, ok, err = cv2.calcOpticalFlowPyrLK(a, b, pts, None, **cfg)
    back, valid, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **cfg)
    good = ((ok.ravel() > 0) & (valid.ravel() > 0) & (err.ravel() < 25)
            & (np.linalg.norm(back-pts, axis=1) < .09*d)
            & (q[:, 0] >= 0) & (q[:, 0] < a.shape[1]) & (q[:, 1] >= 0) & (q[:, 1] < len(a)))
    return q, good


def matches(a, b, field, mark, d, fraction, limit):
    for left, right in ((a, b), (b, a)):
        pts, target = getattr(left, field), getattr(right, field)
        if not len(pts) or not len(target):
            return False
        mask = np.zeros(right.gray.shape, np.uint8)
        x, y = target.T.astype(int)
        mask[y, x] = 1
        q, good = move(left.gray, right.gray, pts, d, .24)
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
        good &= cv2.remap(mask, q[:, None, :], None, cv2.INTER_NEAREST).ravel() > 0
        if good.sum() < max(6, fraction*len(pts)):
            return False
        actual = np.median(q[good]-pts[good], axis=0)
        expected = getattr(right, mark)-getattr(left, mark)
        if dist(actual, expected) > limit*d:
            return False
    return True


def _separates(seq, d):
    gaps = [a.gap for a in seq]
    if (max(gaps[:3]) > .62 or gaps[3] < .70 or gaps[-1] < 1.8
            or any(y-x < .14 for x, y in zip(gaps[2:], gaps[3:]))
            or any(len(a.palm)-len(a.band) < .06*d*d for a in seq[2:])):
        return False
    # Some palm must be visible even on approach. Require substantial
    # patches and actual joint motion in the final two contact frames.
    if (len(seq[0].contact) < .007*d*d or min(np.ptp(seq[0].contact, axis=0)) < .08*d
            or any(len(a.contact) < .019*d*d or min(np.ptp(a.contact, axis=0)) < .10*d
                   or _distance(a.contact, a.band).min() > .11*d for a in seq[1:3])
            or not matches(seq[1], seq[2], "contact", "center", d, .19, .115)):
        return False
    dx = [(a.end[0]-a.center[0])/d for a in seq]
    if (dx[2] < .55 or dx[-1] > .4 or any(y > x-.07 for x, y in zip(dx[2:], dx[3:]))
            or any(not .83*d < dist(a.center, a.end) < 1.85*d for a in seq)):
        return False
    for i, (a, b) in enumerate(zip(seq, seq[1:])):
        if (i < 2 and not .18*d < a.center[1]-b.center[1] < .91*d
                or not matches(a, b, "band", "center", d, .48, .13)
                or i >= 1 and not matches(a, b, "elbow", "end", d, .57, .15)
                or i >= 2 and not matches(a, b, "palm", "center", d, .18, .22)
                or i in (3, 4) and not matches(a, b, "fingers", "tip", d, .52, .22)):
            return False
    return True


def observe(images, bg, shots, d, side):
    if side < 0:
        bg = cv2.flip(bg, 1)
    seq = []
    for p in shots[:10]:
        im = images[p.pts]
        x = p.x
        if side < 0:
            im, x = cv2.flip(im, 1), im.shape[1]-1-x
        first, other = [_arms(im, bg, x, p.y, d, k) for k in (0, 2)]
        if len(first) > 1 or len(other) > 1:
            return None
        if not first or not other:
            seq.append(None)
            continue
        a, b = first[0], other[0]
        if (max(dist(a.center, b.center), dist(a.end, b.end), dist(a.tip, b.tip)) > .18*d
                or abs(a.gap-b.gap) > .10):
            return None
        seq.append(a)
    valid = [(i, seq[i-2:i+5]) for i in range(2, len(seq)-4)
             if all(seq[i-2:i+5]) and _separates(seq[i-2:i+5], d)]
    return valid[0] if len(valid) == 1 else None
