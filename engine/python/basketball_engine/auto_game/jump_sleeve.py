"""Check a visible jumping short sleeve independently of its track number.

Two sleeves may support one basketball. Both have to lead to the same
moving shirt. Foreground kit, body centres and tracks cannot create a hand.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import dist, hypot

import cv2
import numpy as np

from .vision import Box


@dataclass
class View:
    center: tuple
    tip: tuple
    cuff: tuple
    gap: float
    local: Box
    source: Box
    arms: int
    arm: np.ndarray
    cloth: np.ndarray
    support: tuple | None


def _parts(im, bg, q, d, level):
    b, g, r = cv2.split(im.astype(np.int16))
    y, x = np.ogrid[:len(b), :b.shape[1]]
    m = cv2.absdiff(im, bg).max(axis=2)
    radius = np.hypot(x-q.x, y-q.y)/d
    skin = ((r-b >= 14+level) & (r-g >= 5+level) & (g-b >= -8) & (r > 52) & (m >= 13+level)
            & (y > q.y+.18*d) & (radius > .575))
    fabric = ((b > 106+level) & (np.maximum(r, np.maximum(g, b))-np.minimum(r, np.minimum(g, b)) < 36-level)
              & (r-b < 18) & (g-r < 12) & ~skin)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*round(.075*d)+1,)*2)
    cloth = cv2.morphologyEx(fabric.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    _, masks, sizes, centers = cv2.connectedComponentsWithStats(cloth, 8)
    _, limbs, spans, _ = cv2.connectedComponentsWithStats(skin.astype(np.uint8), 8)
    return masks, sizes, centers, limbs, spans, radius


def _person(boxes, point, d):
    x, y = point
    plausible = [b for b in boxes if b.conf >= .14 and b.h >= 4.2*d
                 and b.l < x < b.r and b.t+.64*d < y < b.b-.76*d and abs(b.x-x) <= .76*d]
    if len(plausible) != 1:
        return None
    b, = plausible
    if (b.conf < .18 or not 1.2*d < b.w < 4.6*d or abs(b.x-x) > .64*d
            or y-b.t > 3.95*d):
        return None
    return b


def _through(raw, tip, cuff, d):
    """Forbid tiny bridges, including ones across neighbouring players."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.erode(raw, kernel), 8)
    for i, (_, _, _, _, area) in enumerate(stats[1:], 1):
        if area < .05*d*d:
            continue
        y, x = np.where(labels == i)
        if all(np.hypot(x-a, y-b).min() < .145*d for a, b in (tip, cuff)):
            return True
    return False


def _arm(mask, rows, cols, radius, d):
    # No closing or interpolation. One connected foreground component
    # needs physical support at a visible garment and at the distal hand.
    gap = radius[rows, cols]
    near = gap < gap.min()+.135
    if near.sum() < .009*d*d:
        return None
    tip = float(np.mean(cols[near])), float(np.mean(rows[near]))
    distances = cv2.distanceTransform(1-mask, cv2.DIST_L2, 5)[rows, cols]
    seam = (distances < .237*d) & (rows > tip[1]+.40*d)
    if (seam.sum() < .008*d*d or distances[seam].min() > .15*d):
        return None
    # Prefer the first cloth contact. The other forearm can overlap only
    # after the palm has already been traced through an exposed section.
    adjacent = np.hypot(cols-tip[0], rows-tip[1])
    seam &= adjacent <= adjacent[seam].min()+.25*d
    cuff = float(np.mean(cols[seam])), float(np.mean(rows[seam]))
    if not .5*d < dist(tip, cuff) < 3.20*d:
        return None
    return tip, cuff


def _view(im, bg, q, d, level, local, source, offset, hold, side):
    masks, sizes, centers, limbs, spans, radius = _parts(im, bg, q, d, level)
    arms = []
    for j, (_, _, w, h, n) in enumerate(spans[1:], 1):
        if n < .12*d*d or h < .43*d:
            continue
        rows, cols = np.where(limbs == j)
        gap = float(radius[rows, cols].min())
        if gap < 2.65:
            arms.append((gap, rows, cols))
    if not arms:
        return None
    first = min(a[0] for a in arms)
    if (first <= .70) != hold:
        return None
    near = [a for a in arms if a[0] <= (.70 if hold else first+.24)]
    if len(near) > (2 if hold else 1):
        return None
    # Check every arm separately. A second reachable neutral garment
    # makes the proposed sleeve owner ambiguous even without another box.
    panels = {}
    for i, (x, y, w, h, n) in enumerate(sizes[1:], 1):
        if (n < 1.1*d*d or min(x, y) <= 0 or x+w >= im.shape[1] or y+h >= im.shape[0]
                or not 1.1*d < w < 3.5*d or not 1.5*d < h < 4.5*d or
                not .6*d < y-q.y < 5*d or abs(centers[i][0]-q.x) > 3.6*d):
            continue
        panels[i] = np.uint8(masks == i)
    contacts = []
    for gap, rows, cols in near:
        matches = [(i, link) for i, panel in panels.items()
                   if (link := _arm(panel, rows, cols, radius, d))]
        if len(matches) != 1:
            return None
        i, (tip, cuff) = matches[0]
        arm = np.zeros_like(limbs, np.uint8)
        arm[rows, cols] = 1
        if not _through(arm, tip, cuff, d):
            return None
        contacts.append((i, gap, tip, cuff, arm))
    if len({m[0] for m in contacts}) != 1:
        return None
    if len(contacts) == 2:
        left, right = sorted(a[2][0] for a in contacts)
        if not left+.075*d < q.x < right-.075*d:
            return None
    i, gap, tip, cuff, arm = max(contacts, key=lambda item: side*item[2][0])
    center = tuple(map(float, centers[i]))
    a = _person(local, center, d)
    b = _person([p.box for p in source], (center[0]+offset[0], center[1]+offset[1]), d)
    if (a is None or b is None or a.conf < .53 or abs(a.x+offset[0]-b.x) > .65*d
            or abs(cuff[0]-center[0]) > 1.46*d or not .40*d < center[1]-cuff[1] < 2.2*d):
        return None
    support = next(((hand, seam, pixels) for _, _, hand, seam, pixels in contacts
                    if pixels is not arm), None)
    return View(center, tip, cuff, gap, a, b, len(near), arm, panels[i], support)


def _flow(left, right, src, dest, point, target, d, cloth):
    """Independent unseeded forward/backward tracking on the same layer."""
    y, x = np.where(src)
    keep = ((x % 3 == 0) & (y % 3 == 0) &
            (np.hypot(x-point[0], y-point[1]) < (1.2 if cloth else .85)*d))
    if keep.sum() < 12:
        return None
    pts = np.column_stack((x[keep], y[keep])).astype(np.float32).reshape(-1, 1, 2)
    v = 2*round(.22*d)+1
    opts = dict(winSize=(v, v), maxLevel=2,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, .015))
    end, a, error = cv2.calcOpticalFlowPyrLK(left, right, pts, None, **opts)
    back, b, _ = cv2.calcOpticalFlowPyrLK(right, left, end, None, **opts)
    movement = (end-pts)[:, 0, :]/d
    shift = (np.float32(target)-np.float32(point))/d
    active = (cv2.remap(dest, end, None, cv2.INTER_NEAREST).ravel() > 0)
    ok = ((a.ravel() & b.ravel() & active).astype(bool) &
          (np.linalg.norm((back-pts)[:, 0, :], axis=1) < .105*d) & (error.ravel() < 25) &
          (np.linalg.norm(movement-shift, axis=1) < .44))
    if ok.sum() < (22 if cloth else 9) or ok.mean() < (.36 if cloth else .135):
        return None
    vector = np.median(movement[ok], axis=0)
    if np.linalg.norm(vector-shift) > .32:
        return None
    return vector


def _match(seq, images, d):
    gray = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in images]
    # The opposite sleeve is an independent check while the supporting
    # elbow is still visible. Never substitute the nearer bystander's arm.
    (_, cuff, arm), (_, other_cuff, other_arm) = [v.support for v in seq[:2]]
    f = _flow(gray[0], gray[1], arm, other_arm, cuff, other_cuff, d, False)
    r = _flow(gray[1], gray[0], other_arm, arm, other_cuff, cuff, d, False)
    if f is None or r is None or np.linalg.norm(f+r) > .24 or dist(cuff, other_cuff) > .65*d:
        return False
    shifts = []
    for i, (a, b) in enumerate(zip(seq, seq[1:])):
        f = _flow(gray[i], gray[i+1], a.cloth, b.cloth, a.center, b.center, d, True)
        r = _flow(gray[i+1], gray[i], b.cloth, a.cloth, b.center, a.center, d, True)
        if f is None or r is None or np.linalg.norm(f+r) > .20:
            return False
        shifts.append((f-r)*.5)
        # The first elbow may still be flexed against the supporting hand.
        # From the extension onwards the cuff must track independently.
        if i:
            f = _flow(gray[i], gray[i+1], a.arm, b.arm, a.cuff, b.cuff, d, False)
            r = _flow(gray[i+1], gray[i], b.arm, a.arm, b.cuff, a.cuff, d, False)
            if f is None or r is None or np.linalg.norm(f+r) > .25:
                return False
    # On the last two frames the free hand is no longer on the ball.
    # Its measured endpoint must move with its own pixels, not shrink
    # toward the elbow when part of the wrist disappears.
    a, b = seq[-2:]
    f = _flow(gray[-2], gray[-1], a.arm, b.arm, a.tip, b.tip, d, False)
    r = _flow(gray[-1], gray[-2], b.arm, a.arm, b.tip, a.tip, d, False)
    if (f is None or r is None or np.linalg.norm(f+r) > .20 or
            np.linalg.norm(.5*(f-r)-(np.array(b.tip)-a.tip)/d) > .18 or
            abs(dist(a.tip, a.cuff)-dist(b.tip, b.cuff)) > .30*d):
        return False
    return (all(q[1] < -.07 for q in shifts[:2]) and
            np.linalg.norm(sum(shifts)-(np.array(seq[-1].center)-seq[0].center)/d) < .37)


def _connected(seq, points, d):
    if ([p.arms for p in seq] != [2, 2, 1, 1, 1] or
            not .89 < seq[3].gap < seq[4].gap-.35 or
            seq[0].center[1]-seq[2].center[1] < .24*d or
            seq[0].tip[1]-seq[2].tip[1] < .9*d):
        return False
    for i, (a, b) in enumerate(zip(seq, seq[1:])):
        if (dist(a.center, b.center) > .48*d or dist(a.cuff, b.cuff) > .69*d or
                abs(a.local.x-b.local.x) > .51*d or abs(a.source.x-b.source.x) > .59*d):
            return False
        delta = np.subtract(b.tip, a.tip)/d
        ball = (points[i+1].x-points[i].x, points[i+1].y-points[i].y)
        if i == 0:
            support = np.subtract(b.support[0], a.support[0])/d
            if support[1] > -.20 or np.linalg.norm(support-np.array(ball)/d) > .41:
                return False
        if i < 2:
            if delta[1] > -.20 or np.linalg.norm(delta-np.array(ball)/d) > .41:
                return False
        elif np.linalg.norm(delta) > .5:
            return False
    return True


def _witness(points, images, bg, window, local, at):
    d = window.size
    offset = window.crop[:2]
    side = 1 if points[-1].x > points[0].x else -1
    if abs(points[-1].x-points[0].x) < .45*d:
        return None
    seq = []
    for i, p in enumerate(points):
        views = [_view(images[p.pts], bg, p, d, level, local[p.pts], at[p.pts].people,
                       offset, i < 3, side) for level in (0, 2)]
        a, b = views
        if (not a or not b or a.arms != b.arms or a.local != b.local or a.source != b.source or
                dist(a.center, b.center) > .18*d or dist(a.tip, b.tip) > .18*d or
                dist(a.cuff, b.cuff) > .18*d or abs(a.gap-b.gap) > .15):
            return None
        if a.support is not None:
            # A folded support sleeve can expose a broad seam. Both
            # masks must describe the same limb, from wrist to fabric.
            (tip, cuff, arm), (other, seam, second) = a.support, b.support
            shared = arm & second
            middle = tuple(.5*(np.array(cuff)+seam))
            if (dist(tip, other) > .18*d or dist(cuff, seam) > .42*d or
                    shared.sum() < .78*max(arm.sum(), second.sum()) or
                    not _through(shared, tip, middle, d)):
                return None
            a.support = tip, middle, shared
        seq.append(a)
    if not _connected(seq, points, d) or not _match(seq, [images[p.pts] for p in points], d):
        return None
    return seq


def identify(model, window, images, bg, shots, scenes, base, check):
    """Locate the measured torso. Never name a player or enter an appearance gallery."""
    d = window.size
    local, at = {}, {s.pts: s for s in scenes}
    found = []
    for i in range(2, len(shots)-2):
        p = shots[i]
        if (abs(p.pts-window.early[0].pts)*base > .105 or
                (window.joint[0]-p.pts)*base < .10):
            continue
        group = shots[i-2:i+3]
        for q in group:
            if q.pts not in local:
                check()
                local[q.pts] = model.persons(images[q.pts])
        views = _witness(group, images, bg, window, local, at)
        if views:
            found.append((group, views))
    if len(found) != 1:
        return None
    group, views = found[0]
    l, t = window.crop[:2]

    def location(pt):
        return [round(float(pt[0]+l), 3), round(float(pt[1]+t), 3)]

    x, y = location(views[2].center)
    info = [dict(pts=q.pts, center=location(v.center), tip=location(v.tip), cuff=location(v.cuff),
                 support=[location(p) for p in v.support[:2]] if v.support else [],
                 gap=round(v.gap, 3), arms=v.arms, source=v.source.rounded(),
                 local=v.local.shift(l, t).rounded()) for v, q in zip(views, group)]
    release = dict(pts=group[2].pts, box=Box(x-.53*d, y-.54*d, x+.53*d, y+.54*d).rounded(),
                   method="jump_sleeve", coupled=[q.pts for q in group[:2]],
                   departed=[q.pts for q in group[3:]])
    return release, info
