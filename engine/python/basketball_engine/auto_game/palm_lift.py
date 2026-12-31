"""Witness an exposed arm, its supporting torso and the separation of the ball.

Motion, colour and panel geometry below are frame-local tests. They carry
no player identity and must not be used to fill a gallery or release track.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import dist, hypot

import cv2
import numpy as np

from . import low_flight, reach, sleeve
from .events import Ball


@dataclass(frozen=True)
class Arm:
    tip: tuple
    joint: tuple
    gap: float
    height: int
    area: int
    pixels: np.ndarray


@dataclass(frozen=True)
class Contact:
    ball: tuple
    arm: Arm
    center: tuple
    side: int
    panel: tuple | None = None


def _disk(image, ref, ball, d):
    """A weak detector proposal alone cannot establish a coupled ball."""
    b, g, r = cv2.split(image.astype(np.int16))
    warm = ((r-b >= 51) & (r-g > 32) & (r > 77) & (b > 13) & (b < 130)).astype(np.uint8)
    _, labels, stats, centers = cv2.connectedComponentsWithStats(warm, 8)
    changed = cv2.absdiff(image, ref).max(axis=2) >= 15
    moving_area = np.bincount(labels[changed], minlength=len(stats))
    centers = [(tuple(map(float, pt)), w, h, area) for i, ((_, _, w, h, area), pt) in
               enumerate(zip(stats[1:], centers[1:]), 1) if area >= .15*d*d
               and (moving_area[i] >= .13*area or max(w, h) <= 1.4*d) and hypot(pt[0]-ball.x, pt[1]-ball.y) < 2.65*d]
    if len(centers) != 1:
        return None
    pos, w, h, area = centers[0]
    if (not changed[round(pos[1]), round(pos[0])]
            or dist(pos, (ball.x, ball.y)) > (.35 if ball.conf < .26 else .21)*d
            or min(w, h) < .61*d or max(w, h) > 1.3*d or not .33*d*d <= area <= .91*d*d):
        return None
    moving = image.copy()
    moving[~changed] = 0
    disk = (*pos, d, ball.conf)
    return pos if sleeve._orange(image, disk) and not sleeve._extra(moving, disk) else None


def _arms(image, delta, pos, d, level):
    b, g, r = cv2.split(image.astype(np.int16))
    yy, xx = np.ogrid[:len(g), :g.shape[1]]
    radius = np.hypot(xx-pos[0], yy-pos[1])/d
    mask = ((r >= 52+level) & (r-b >= 14+level) & (r-g >= 5+level) & (g-b >= -3)
            & (b < 183) & (g > 26) & (delta >= 15+3*level) & (radius > .49)
            & (yy > pos[1]+.18*d)).astype(np.uint8)
    # Remove small flecks and the residual orange outline *before* closing.
    _, labels, boxes, _ = cv2.connectedComponentsWithStats(mask, 8)
    for i, (x, y, w, h, _) in enumerate(boxes[1:], 1):
        if max(w, h) < .2*d or (h < .43*d and y+h < pos[1]+.72*d):
            cut = np.s_[y:y+h, x:x+w]
            mask[cut][labels[cut] == i] = 0
    width = 2*round(.115*d)+1
    filled = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width)))
    filled[radius < .49] = 0
    _, labels, boxes, _ = cv2.connectedComponentsWithStats(filled, 8)
    arms = []
    for i, (x, y, w, h, area) in enumerate(boxes[1:], 1):
        if area < .11*d*d or h < .4*d:
            continue
        rows, cols = np.where((labels == i) & (mask == 1))
        if not rows.size:
            continue
        distances = radius[rows, cols]
        gap = float(min(distances))
        if gap > 2.55:
            continue
        tip = distances <= gap+.2
        joint = rows >= rows.max()-.18*d

        def mid(keep):
            return round(float(cols[keep].mean())), round(float(rows[keep].mean()))

        arms.append(Arm(mid(tip), mid(joint), gap, int(h), len(rows), np.column_stack((cols, rows))))
    return arms


def _cloth(image, d):
    """Find light cloth independently of any number or person detector."""
    b, g, r = cv2.split(image.astype(np.int16))
    low, high = np.minimum(b, np.minimum(g, r)), np.maximum(b, np.maximum(g, r))
    light = ((low >= 100) & (high-low < 48) & (r-b < 12)).astype(np.uint8)
    size = 2*round(.065*d)+1
    union = cv2.morphologyEx(light, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    _, labels, boxes, centers = cv2.connectedComponentsWithStats(union, 8)
    for i, (x, y, w, h, area) in enumerate(boxes[1:], 1):
        if (.96*d*d < area < 5.6*d*d and 1.1*d < w < 3.4*d and 1.55*d < h < 5.25*d
                and x > 0 and y > 0 and x+w < light.shape[1] and y+h < len(light)):
            yield tuple(map(float, centers[i])), np.where((labels == i) & (light == 1))


def _attached(arm, panels, d):
    x, y = arm.joint
    for center, (rows, cols) in panels:
        dx, dy = center[0]-x, center[1]-y
        if not .30*d <= abs(dx) <= 1.23*d or not .30*d < dy < 1.95*d:
            continue
        offset = np.hypot(cols-x, rows-y)
        if min(offset) < .31*d and np.count_nonzero(offset < .48*d) >= .075*d*d:
            yield center, (rows, cols)


def _connected(image, delta, pos, arm, d):
    """Closing may nominate a limb, never join two overlapping players."""
    b, g, r = cv2.split(image.astype(np.int16))
    x, y = arm.pixels.T
    region = np.zeros(b.shape, np.uint8)
    region[y, x] = 1
    region = cv2.dilate(region, np.ones((5, 5), np.uint8))
    yy, xx = np.ogrid[:len(b), :b.shape[1]]
    raw = ((region > 0) & (r-b >= 11) & (r-g >= 4) & (g-b >= -10) & (delta >= 13)
           & (np.hypot(xx-pos[0], yy-pos[1]) > .48*d))
    n, labels = cv2.connectedComponents(raw.astype(np.uint8), 8)
    ids = labels[y, x]
    if n <= 1:
        return False
    keep = ids == np.argmax(np.bincount(ids, minlength=n)[1:])+1
    if np.count_nonzero(keep) < .90*len(ids):
        return False
    return all(np.min(np.hypot(x[keep]-a, y[keep]-b)) < .20*d for a, b in (arm.tip, arm.joint))


def _contact(image, ref, pos, d, phase, level):
    delta = cv2.absdiff(image, ref).max(axis=2)
    arms = _arms(image, delta, pos, d, level)
    if not arms:
        return None
    arms.sort(key=lambda a: a.gap)
    arm = arms[0]
    if phase <= 0:
        near = [a for a in arms if a.gap <= .63]
        if not near or len(near) > (2 if phase == -2 else 1):
            return None
    else:
        if arm.gap < .66 or len(arms) > 1 and arms[1].gap < arm.gap+.24:
            return None
        near = [arm]
    if any(not _connected(image, delta, pos, a, d) for a in near):
        return None
    if phase == 2:
        if arm.gap <= 1.02:
            return None
        if arm.height <= 1.5*d:
            # A visible forearm may disappear behind a dark occluder.
            # It supplies separation, never the torso or a shoulder.
            x, y = arm.joint
            r = round(.15*d)
            cut = image[y+r:y+3*r, x-r:x+r]
            if (arm.height < 1.06*d or cut.shape[:2] != (2*r, 2*r)
                    or np.mean(cut.max(axis=2) < 56) < .65):
                return None
            return [Contact(pos, arm, (), 0)]
    panels = list(_cloth(image, d))
    links = []
    for limb in near:
        roots = list(_attached(limb, panels, d))
        if (len(roots) != 1 or not 1.5*d < limb.height < 3.9*d
                or not .44*d*d <= limb.area <= 1.48*d*d
                or not 1.32*d < limb.joint[1]-limb.tip[1] < 3.35*d):
            return None
        (center, panel), = roots
        links.append(Contact(pos, limb, center, 1 if center[0] > limb.joint[0] else -1, panel))
    if len(links) == 2 and (links[0].center != links[1].center or links[0].side == links[1].side):
        return None
    return links


def _match(frames, poses, d):
    """Require forward-backward motion on the visible shoulder and the cloth.

    The tip can cross a high-contrast wall, so measure the fingers separately
    on both sides of the earliest *free* frame rather than tracking the ball.
    """
    gray = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in frames]
    grid = np.mgrid[-5:6, -5:6].reshape(2, -1).T.astype(np.float32)*max(1, round(d*.065))
    size = 2*round(.16*d)+1
    params = dict(winSize=(size, size), maxLevel=1, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)

    def mask(j, cloth):
        plane = np.zeros(gray[j].shape, np.uint8)
        rows, cols = poses[j].panel if cloth else poses[j].arm.pixels.T[::-1]
        plane[rows, cols] = 1
        return cv2.dilate(plane, np.ones((5, 5), np.uint8))

    def supported(i, j, raw, delta, minimum, *, tip=False, cloth=False):
        expected = raw+np.array(delta, np.float32)
        options = dict(params, winSize=(size-2, size-2)) if tip else params
        moved, ok, error = cv2.calcOpticalFlowPyrLK(gray[i], gray[j], raw, expected.copy(), **options)
        back, valid, _ = cv2.calcOpticalFlowPyrLK(gray[j], gray[i], moved, raw.copy(), **options)
        good = ((ok[:, 0] > 0) & (valid[:, 0] > 0) & (error[:, 0] < 22)
                & (np.linalg.norm(back-raw, axis=1) < .08*d)
                & (np.linalg.norm(moved-expected, axis=1) < .28*d))
        for frame, xy in ((i, raw), (j, moved)):
            good &= cv2.remap(mask(frame, cloth), xy.reshape(-1, 1, 2), None, cv2.INTER_NEAREST).ravel() == 1
        return good.sum() >= minimum and np.linalg.norm(np.ptp(raw[good], axis=0)) >= .18*d

    for k in range(4):
        for i, j in ((k, k+1), (k+1, k)):
            p, q = poses[i], poses[j]
            if k < 3:
                for a, b, cloth in ((p.arm.joint, q.arm.joint, False), (p.center, q.center, True)):
                    if not supported(i, j, grid+np.float32(a), np.subtract(b, a), 12, cloth=cloth):
                        return False
            if k >= 2:
                xy = p.arm.pixels
                near = ((np.linalg.norm(xy-p.arm.tip, axis=1) < .80*d)
                        & (np.linalg.norm(xy-p.ball, axis=1) > .66*d))
                seeds = xy[near].astype(np.float32)
                if len(seeds) < 8 or not supported(i, j, seeds, np.subtract(q.arm.tip, p.arm.tip), 12, tip=True):
                    return False
    return True


def _chain(images, ref, disks, d, level):
    roots = [_contact(im, ref, pos, d, i-2, level) for i, (im, pos) in enumerate(zip(images, disks))]
    if not all(roots):
        return None
    # If there were two guiding hands, only the one under the released ball
    # is eligible. Both must originate from the same shirt.
    side = roots[2][0].side
    arms = [next((p for p in options if p.side == side), None) for options in roots[:4]]
    last = roots[-1][0]
    if not all(arms):
        return None
    for i, (p, q) in enumerate(zip(arms, arms[1:])):
        a, b = p.arm, q.arm
        if (dist(p.center, q.center) > .48*d or dist(a.joint, b.joint) > .48*d
                or dist(a.tip, b.tip) > .89*d or abs(a.height-b.height) > .86*d
                or dist(np.subtract(a.joint, p.center), np.subtract(b.joint, q.center)) > .41*d
                or not .29*d < p.ball[1]-q.ball[1] < .94*d):
            return None
        if i < 2 and (a.tip[1]-b.tip[1] < .24*d or dist(
                np.subtract(a.tip, p.ball), np.subtract(b.tip, q.ball)) > .37*d):
            return None
    if last.side:
        if (last.side != side or dist(last.arm.joint, arms[-1].arm.joint) > .48*d
                or dist(last.center, arms[-1].center) > .48*d):
            return None
    elif (abs(last.arm.joint[0]-arms[-1].center[0]) > .95*d
          or not 1.35*d < arms[-1].center[1]-last.arm.joint[1] < 3*d):
        return None
    if (arms[2].arm.height-arms[0].arm.height < .42*d
            or arms[0].arm.joint[1]-arms[2].arm.joint[1] < .12*d
            or dist(last.arm.tip, arms[-1].arm.tip) > .73*d
            or last.arm.gap < arms[-1].arm.gap+.29
            or last.ball[1] > arms[-1].ball[1]-.24*d):
        return None
    # The same patches must stay on the same shaft, not just on an
    # isolated fingertip that a crossing arm could also supply.
    for depth in (.25, .55, .85):
        span = []
        for limb in (arms[-1].arm, last.arm):
            x, y = limb.pixels.T
            row = x[abs(y-limb.tip[1]-depth*d) < .09*d]
            if len(row) < 3:
                return None
            span.append(np.median(row)-limb.tip[0])
        if abs(span[0]-span[1]) > .32*d:
            return None
    return arms+[last]


def _nested(boxes):
    if len(boxes) != 2:
        return False
    a, b = sorted(boxes, key=lambda p: p.w*p.h)
    return (a.conf > b.conf and b.w > 1.35*a.w and b.h > a.h and
            min(a.r, b.r)-max(a.l, b.l) >= .89*a.w and min(a.b, b.b)-max(a.t, b.t) >= .89*a.h)


def _bodies(poses, last_image, window, origin, at, tracks, strict, reverse):
    """Use the newly separated torso, never the earlier overlapping track."""
    d = window.size
    centers = [center for center, _ in _cloth(last_image, d) if dist(center, poses[-2].center) <= .52*d]
    if len(centers) != 1 or poses[-1].side and poses[-1].center != centers[0]:
        return None
    ids, views = set(), []

    def source(xy):
        return [round(float(a+b), 2) for a, b in zip(xy, origin)]

    for i, (p, ball) in enumerate(zip(poses, window.balls)):
        t = ball.pts
        x, y = source(p.center or centers[0])
        view = dict(pts=t, center=[x, y], ball=source(p.ball), tip=source(p.arm.tip),
                    joint=source(p.arm.joint) if p.side else None, gap=round(p.arm.gap, 4))
        views.append(view)
        joint = view["joint"] or [x, y]

        def claims(rect):
            if rect.h < 4.8*d or not rect.t < y < rect.b:
                return False
            if abs(rect.x-x) < .94*d or rect.l < x < rect.r:
                return True
            if not rect.l < joint[0] < rect.r or rect.t >= joint[1]:
                return False
            if i < 4:
                return True
            # At the final (already separated) view require the root inside
            # the box, not merely an edge touching the last row of the arm.
            ax, ay = p.arm.pixels.T
            root = np.hypot(ax-p.arm.joint[0], ay-p.arm.joint[1]) <= .4*d
            columns = origin[0]+ax[root]
            return not len(columns) or np.mean((rect.l < columns) & (columns < rect.r)) >= .75

        if i < 2:
            # A lone early box may represent only a defender. It is never
            # used to bind the release. Separate claimants veto it.
            prior = [a.box for a in at[t].people if claims(a.box) and
                     a.box.l < joint[0] < a.box.r and a.box.t < joint[1]]
            if len(prior) > 1 and not _nested(prior):
                return None
            continue
        people = [a for a in at[t].people if claims(a.box)]
        if len(people) != 1:
            return None
        body, = people
        rect = body.box
        if (rect.conf < (.45 if i == 2 else .24) or not 5.5*d < rect.h < 11*d
                or not 1.48*d < rect.w < 4.45*d or abs(rect.x-x) > .64*d
                or not .13 < (y-rect.t)/rect.h < .58
                or p.side and not rect.l < view["joint"][0] < rect.r):
            return None
        keys = []
        for index, u in ((tracks, t), (strict, t), (reverse, -t)):
            matches = [key for key, a in index.at.get(u, {}).items() if a is body]
            if len(matches) != 1 or (u, matches[0]) in index.ambiguous:
                return None
            keys.append(matches[0])
        ids.add(tuple(keys))
        view["source"] = rect.rounded()
    return views if len(ids) == 1 else None


def _observe(images, window, origin, at, tracks, strict, reverse):
    d = window.size
    ref = reach._reference([images[t] for t in window.stamps[:3]])
    shots = [images[p.pts] for p in window.balls]
    disks = [_disk(im, ref, Ball(p.pts, p.x-origin[0], p.y-origin[1], p.d, p.conf), d)
             for p, im in zip(window.balls, shots)]
    if not all(disks):
        return None
    a, b = [_chain(shots, ref, disks, d, level) for level in (0, 1)]
    if (not a or not b or any(p.side != q.side or abs(p.arm.gap-q.arm.gap) > .12 or
                              dist(p.arm.tip, q.arm.tip) > .18*d or dist(p.arm.joint, q.arm.joint) > .18*d
                              for p, q in zip(a, b))):
        return None
    views = _bodies(a, shots[-1], window, origin, at, tracks, strict, reverse)
    if views and _match(shots, a, d):
        return views
    return None


def _area(found):
    balls = [p for w in found for p in w.balls]
    d = max(w.size for w in found)
    left = 2*round((min(p.x for p in balls)-4*d)/2)
    top = 2*round((min(p.y for p in balls)-2.55*d)/2)
    width = 2*round((max(p.x for p in balls)+4*d-left)/2)
    height = 2*round((max(p.y for p in balls)+6.6*d-top)/2)
    return left, top, width, height


def verify(tools, video, scenes, tracks, strict, reverse, arcs, event, check):
    found = low_flight.windows(scenes, arcs, event, video.base)
    if not found:
        return None
    stamps = sorted({t for w in found for t in w.stamps})
    left, top, width, height = _area(found)
    if (min(left, top) < 0 or left+width > video.width or top+height > video.height
            or len(stamps) > 18 or len(stamps)*width*height*3 > 14*1024**2):
        return None
    images = reach._sample(tools, video, stamps, (left, top, width, height), check)
    if not images:
        return None
    at = {s.pts: s for s in scenes}
    answers = []
    for window in found:
        check()
        views = _observe(images, window, (left, top), at, tracks, strict, reverse)
        if views:
            answers.append((window, views))
    del images
    if len(answers) != 1:
        return None
    window, views = answers[0]
    tops = low_flight.bridge(tools, video, window, scenes, check)
    if tops is None:
        return None
    d = window.size
    x, y = views[2]["center"]
    l, t, r, b = views[2]["source"]
    box = [max(l, x-.82*d), max(t, y-1.38*d), min(r, x+.82*d), min(b, y+.88*d)]
    ticks = [p.pts for p in window.balls]
    return (dict(pts=ticks[2], box=[round(v, 3) for v in box], method="palm_lift",
                 coupled=ticks[:2], departed=ticks[3:]),
            dict(views=views, source_balls=[p.compact() for p in window.balls], size=d,
                 period=[window.period.numerator, window.period.denominator], fits=window.fits,
                 airborne=window.flight, overlap=window.overlap, crowns=tops))
