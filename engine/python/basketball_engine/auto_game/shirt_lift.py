"""Short native-frame checks for a high-contrast top with long dark sleeves.

The proposal is only a visible torso. Never transfer a detector track across
a player overlap. No shirt colour or body size can establish a possession.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import dist
from statistics import median

import cv2
import numpy as np


@dataclass
class Panel:
    mask: np.ndarray
    box: tuple
    center: tuple
    area: float


@dataclass
class Sleeve:
    cuff: tuple
    shoulder: tuple
    gap: float
    mask: np.ndarray


def panels(image, d, level):
    light = image.min(axis=2)
    cloth = (light >= 122+9*level) & (image.max(axis=2)-light < 39-5*level)
    _, labels, stats, centers = cv2.connectedComponentsWithStats(cloth.astype(np.uint8))
    for j, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if (1.1*d*d < area < 4.1*d*d and .85*d < w < 2.65*d and 1.74*d < h < 3.48*d
                and area > .36*w*h and min(x, y) > 0 and x+w < image.shape[1] and y+h < image.shape[0]):
            yield Panel(labels == j, tuple(map(int, (x, y, w, h))),
                        tuple(map(float, centers[j])), float(area/d/d))


def _sleeves(image, ball, panel, d, level):
    y, x = np.ogrid[:image.shape[0], :image.shape[1]]
    radius = np.hypot(x-ball.x, y-ball.y)/d
    cx, cy = panel.center
    zone = (abs(x-cx) < 2.38*d) & (y > cy-4*d) & (y < cy-.04*d)
    dark = (image.max(axis=2) < 30+6*level) & zone
    _, labels, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8))
    distance = cv2.distanceTransform((~panel.mask).astype(np.uint8), cv2.DIST_L2, 5)
    result = []
    for j, (_, _, _, h, area) in enumerate(stats[1:], 1):
        if area < .23*d*d or h < .63*d:
            continue
        part = labels == j
        anchor = part & (distance < .16*d)
        if anchor.sum() < .026*d*d:
            continue
        gap = float(radius[part].min())
        yc, xc = np.nonzero(part & (radius <= gap+.15))
        ys, xs = np.nonzero(anchor)
        cuff = (float(np.median(xc)), float(np.median(yc)))
        shoulder = (float(np.median(xs)), float(np.median(ys)))
        result.append(Sleeve(cuff, shoulder, gap, part))
    return sorted(result, key=lambda a: a.gap)


def _hand(images, ball, arm, d, *, final):
    """A single moving warm hand must span the space from the cuff to the ball."""
    first, im, last = images
    delta = np.minimum(*(cv2.absdiff(k, im).max(axis=2) for k in (first, last)))
    b, g, r = cv2.split(im.astype(np.int16))
    y, x = np.ogrid[:im.shape[0], :im.shape[1]]
    radius = np.hypot(x-ball.x, y-ball.y)/d
    hand = ((r-g > 6) & (r-b > 8) & (r < 248) & (r > 52) & (delta > 10)
            & (radius >= .475) & (radius <= 1.45))
    distance = cv2.distanceTransform((~arm.mask).astype(np.uint8), cv2.DIST_L2, 5)
    # The support has to reach this particular cuff, not merely somewhere
    # on a connected dark silhouette such as the back of the head.
    u, v = arm.cuff[0]-ball.x, arm.cuff[1]-ball.y
    length = np.hypot(u, v)
    if length <= 0:
        return False
    along = ((x-ball.x)*u+(y-ball.y)*v)/length
    across = abs((x-ball.x)*v-(y-ball.y)*u)/length
    line = (hand & (distance < .23*d) & (along > .475*d) & (along < .87*d) & (across < .22*d))
    if line.sum() < .011*d*d or distance[line].min() > .085*d or radius[line].min() > .55:
        return False
    n, labels, stats, _ = cv2.connectedComponentsWithStats(hand.astype(np.uint8))
    reaches = []
    for j in range(1, n):
        if stats[j, 4] < .025*d*d:
            continue
        part = labels == j
        if radius[part].min() > .55 or radius[part].max() < .72:
            continue
        # A second guide hand may still support the gather. At release no
        # other hand can be making contact, even from the opposite side.
        if not np.any(line & part):
            if final:
                return False
            continue
        # A palm touching an extended second arm is not an isolated release.
        if radius[part].max() > 1.26:
            return False
        reaches.append(distance[part].min()/d)
    return len(reaches) == 1 and reaches[0] < .085


def _flow(left, right, p, q, start, end, d):
    # Suppress glare above the board. Initialise with the observed displacement,
    # then reject disagreement, including when tracing back to the original arm.
    y, x = np.nonzero(start)
    pts = np.column_stack((x, y)).astype(np.float32)
    pts = pts[np.linalg.norm(pts-p, axis=1) < .29*d][::2].copy()
    if len(pts) < 12:
        return False
    radius = 2*round(.22*d)+1
    opts = dict(winSize=(radius, radius), maxLevel=0, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    shift = np.float32(np.subtract(q, p))
    dst, ok, err = cv2.calcOpticalFlowPyrLK(left, right, pts, pts+shift, **opts)
    back, valid, _ = cv2.calcOpticalFlowPyrLK(right, left, dst, dst-shift, **opts)
    hit = cv2.remap(end.astype(np.uint8), dst[:, None, :], None, cv2.INTER_NEAREST)[:, 0] > 0
    good = ((np.linalg.norm(pts-back, axis=1) < .10*d) & hit & (np.linalg.norm(dst-q, axis=1) < .34*d)
            & (ok[:, 0] > 0) & (valid[:, 0] > 0) & (err[:, 0] < 29))
    return good.sum() >= 8 and good.mean() >= .25


def _moves(a, b, left, right, d):
    for m, n, u, v in ((a, b, left, right), (b, a, right, left)):
        for p, q in ((m.shoulder, n.shoulder), (m.cuff, n.cuff)):
            if dist(p, q) > .85*d or not _flow(u, v, p, q, m.mask, n.mask, d):
                return False
    return True


def _profile(images, balls, grays, d, level, contested):
    samples = []
    for i, (im, p) in enumerate(zip(images, balls)):
        choices = [q for q in panels(im, d, level) if abs(q.center[0]-p.x) < 3.45*d
                   and 1.65*d < q.center[1]-p.y < 5.4*d]
        if len(choices) != 1:
            return None
        q, = choices
        arms = _sleeves(im, p, q, d, level)
        if not arms:
            return None
        a = arms[0]
        if (not .65*d <= dist(a.cuff, a.shoulder) <= 2.8*d or a.shoulder[1] < a.cuff[1]+.50*d
                or (i <= 3 and not .34 <= a.gap <= .77)
                or (i >= 4 and a.gap < 1.07)):
            return None
        if contested:
            # The shooting arm and the guide on the opposite shoulder are
            # tracked through contact and separation. A bare reaching arm
            # or the alternate side of the defender's kit cannot supply one.
            peers = [arm for arm in arms[1:] if arm.gap < (1.22 if i <= 3 else 2.8)]
            if len(peers) != 1:
                return None
            b, = peers
            if (not .59*d < dist(a.shoulder, b.shoulder) < 1.83*d
                    or not .49*d < dist(a.cuff, b.cuff) < 1.65*d
                    or min(a.shoulder[0], b.shoulder[0]) >= q.center[0]-.20*d
                    or max(a.shoulder[0], b.shoulder[0]) <= q.center[0]+.20*d
                    or (a.cuff[0]-b.cuff[0])*(a.shoulder[0]-b.shoulder[0]) <= 0
                    or i < 3 and b.gap > .8 or i >= 3 and b.gap-a.gap < .23):
                return None
        else:
            b = None
        if samples:
            last, prev, guide = samples[-1]
            if (dist(last.center, q.center) > .62*d or not .64 < q.area/last.area < 1.55
                    or (i >= 4 and a.gap-prev.gap < .35)
                    or not _moves(prev, a, grays[i-1], grays[i], d)):
                return None
            if contested and ((prev.shoulder[0]-guide.shoulder[0])*(a.shoulder[0]-b.shoulder[0]) <= 0
                              or not _moves(guide, b, grays[i-1], grays[i], d)):
                return None
        samples.append((q, a, b))

    def contact(i):
        return _hand((images[0], images[i], images[-1]), balls[i], samples[i][1], d, final=i == 3)

    if not contact(3) or not any(contact(i) for i in (1, 2)):
        return None
    return samples


def locate(images, balls, contested):
    """Exactly four observed lift samples followed by two separating ones."""
    if len(images) != 6 or len(balls) != 6:
        return None
    d = median(p.d for p in balls)
    gray = [cv2.GaussianBlur(np.clip(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), 8, 64), (3, 3), .55)
            for im in images]
    a, b = [_profile(images, balls, gray, d, level, contested) for level in (0, 1)]
    if not a or not b:
        return None
    for (q, arm, guide), (alt, other, peer) in zip(a, b):
        if (dist(q.center, alt.center) > .20*d or dist(arm.cuff, other.cuff) > .28*d
                or dist(arm.shoulder, other.shoulder) > .34*d or abs(arm.gap-other.gap) > .25
                or (contested and (dist(guide.cuff, peer.cuff) > .24*d
                                   or dist(guide.shoulder, peer.shoulder) > .30*d))):
            return None
    return a
