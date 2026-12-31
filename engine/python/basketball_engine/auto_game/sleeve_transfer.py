"""Resolve a projected foreground bystander using a separate, visible sleeve.

Never binds an appearance or a player identity. A detached, occluded or
ambiguous arm leaves the original foreground veto in place.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import dist, hypot
from statistics import median

import cv2
import numpy as np

from . import reach, short_flight
from .events import Ball
from .vision import Box


@dataclass(frozen=True)
class Arm:
    hand: np.ndarray
    cuff: np.ndarray
    elbow: np.ndarray
    body: np.ndarray
    palm: np.ndarray
    mask: np.ndarray
    gap: float


def _elbow(mask, start, cuff, d):
    """Check transverse sections independently. A fork can hide a second arm."""
    axis = (cuff-start)/d
    length = np.linalg.norm(axis)
    if not 1.55 <= length <= 3.25:
        return None
    axis /= length
    normal = np.array([-axis[1], axis[0]])
    along = np.arange(1., length-.11, .04)
    across = np.arange(-1.6, 1.61, .025)
    xy = start+d*(along[:, None, None]*axis+across[None, :, None]*normal)
    band = cv2.remap(mask.astype('uint8'), xy[:, :, 0].astype('float32'), xy[:, :, 1].astype('float32'),
                     cv2.INTER_NEAREST)
    mid = []
    for line in band:
        edges = np.flatnonzero(np.diff(np.pad(line, (1, 1)).astype(int)))
        parts = [(l, r-1) for l, r in zip(edges[::2], edges[1::2]) if r-l >= 6]
        if len(parts) != 1:
            return None
        l, r = parts[0]
        c = (across[l]+across[r])/2
        if (not .22 <= across[r]-across[l] <= .99 or abs(c) > .86
                or mid and abs(mid[-1]-c) > .17):
            return None
        mid.append(c)
    i = len(mid)//2
    return start+d*(along[i]*axis + mid[i]*normal)


def _parts(im, q, front, d, level):
    b, g, r = cv2.split(im.astype('int16'))
    y, x = np.ogrid[:g.shape[0], :g.shape[1]]
    cloth = ((b < 82-6*level) & (g < 62-6*level) & (r < 65-6*level)
             & (y > q.t-.52*q.h) & (y < q.t+.49*q.h))
    _, labels = cv2.connectedComponents(cloth.astype('uint8'))

    def anchor(body, fraction):
        patch = (abs(x-body.x) < .51*d) & (abs(y-body.t-fraction*body.h) < .44*d)
        counts = np.bincount(labels[patch], minlength=2)
        k = 1+np.argmax(counts[1:])
        return k if counts[k] > .5*counts.sum() else 0

    rear, other = anchor(q, .28), anchor(front, .21)
    if not rear or not other or rear == other:
        return None
    return labels == rear, labels == other


def _arm(im, delta, ball, rear, front, d, level):
    parts = _parts(im, rear, front, ball.d, level)
    if not parts:
        return None
    arm, other = parts
    y, x = np.ogrid[:im.shape[0], :im.shape[1]]
    u, v = (x-ball.x)/ball.d, (y-ball.y)/ball.d
    radius = np.hypot(u, v)
    if radius[other].min() < .86 or radius[arm].min() < .52:
        return None
    b, g, r = cv2.split(im.astype('int16'))
    skin = ((r > 49+5*level) & (r-g > 5+2*level) & (r-b > 10+4*level)
            & (r < 245) & (delta > 12))
    hand = skin & (radius > .48) & (radius < 2.45) & (v > .26) & (abs(u) < 1.11)
    to_arm = cv2.distanceTransform((~arm).astype('uint8'), cv2.DIST_L2, 5)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(hand.astype('uint8'))
    choices = []
    for k, area in enumerate(stats[1:, 4], 1):
        if area < .03*ball.d**2:
            continue
        patch = labels == k
        if to_arm[patch].min() <= .13*ball.d:
            choices.append(patch)
    if len(choices) != 1:
        return None
    palm, = choices
    spare = skin & ~palm & (radius > .58) & (radius < 1.62)
    _, _, extra, _ = cv2.connectedComponentsWithStats(spare.astype('uint8'))
    if (palm.sum() > .34*ball.d**2 or np.ptp(radius[palm]) > .72
            or np.any(extra[1:, 4] > .026*ball.d**2)):
        return None
    dist_hand = cv2.distanceTransform((~palm).astype('uint8'), cv2.DIST_L2, 5)
    rows, cols = np.nonzero(arm & (dist_hand < .21*ball.d))
    if len(rows) < .016*d*d:
        return None
    wrist = np.array([cols.mean(), rows.mean()])
    # Erode the real anti-aliased color transition. White gaps or an unrelated
    # raised hand cannot be filled with dilation or a guessed wrist.
    seam = ((b-r < 22-3*level) & (b-g < 19-2*level) & (g < 145) & (b < 152) & (r < 165)
            & (to_arm < .16*ball.d) & (dist_hand < .16*ball.d))
    layer = cv2.erode((arm | palm | seam).astype('uint8'), cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)))
    _, joint = cv2.connectedComponents(layer)
    torso = np.array([rear.x, rear.t+.265*rear.h])
    body = (abs(x-rear.x) < .51*d) & (abs(y-rear.t-.28*rear.h) < .44*d)
    counts = np.bincount(joint[body], minlength=2)
    k = 1+np.argmax(counts[1:])
    if counts[k] <= .5*counts.sum() or np.sum(palm & (joint == k)) < .016*ball.d**2:
        return None
    elbow = _elbow(arm, torso, wrist, d)
    if elbow is None:
        return None
    yy, xx = np.nonzero(palm)
    return Arm(np.array([xx.mean(), yy.mean()]), wrist, elbow, torso, palm, arm, float(radius[palm].min()))


def _spare(im, later, arm, ball, other):
    """Reject any other plausible actor, including short-lived weak boxes.

    The only exceptions are a tight ball-and-wrist fragment and a box whose
    torso is demonstrably continuous empty wall when the sleeve moves away.
    """
    d = ball.d
    if hypot(max(0., abs(other.x-ball.x)-.45*other.w), other.t+.23*other.h-ball.y) > 4.5*d:
        return False
    if (other.conf >= .45 or abs(other.x-ball.x) > .8*d or not 0 < ball.y-other.t < 1.25*d
            or other.h > 7*d or other.w > 2.8*d):
        return True
    y, x = np.ogrid[:im.shape[0], :im.shape[1]]
    radius = np.hypot(x-ball.x, y-ball.y)/d
    if other.h < 3*d:
        core = (abs(x-other.x) <= .33*other.w) & (y >= other.t+.08*other.h) & (y <= other.t+.7*other.h)
        accounted = (radius < .62) | arm.palm | arm.mask
        return not core.any() or np.mean(accounted[core]) < .7
    middle = (abs(x-other.x) <= .18*other.w) & (y >= other.t+.44*other.h) & (y <= other.t+.66*other.h)
    if middle.sum() < .5*d*d:
        return True
    ref = np.median(im[middle], axis=0)
    empty = (np.max(np.abs(im-ref), axis=2) < 14) & ~arm.mask & ~arm.palm & (radius > .60)
    stable = np.sum([np.max(np.abs(frame-ref), axis=2) < 14 for frame in later], axis=0) >= 3
    _, labels, stats, _ = cv2.connectedComponentsWithStats((empty & stable).astype('uint8'))
    counts = np.bincount(labels[middle], minlength=2)
    k = 1+np.argmax(counts[1:])
    return (counts[k] < .52*counts.sum() or stats[k, 4] < 10*d*d
            or np.count_nonzero((labels == k) & (radius < 1.3)) < .85*d*d)

def _motion(images, arms, d):
    """Re-track hand, wrist, mid-sleeve and chest from each side without initial flow."""
    gray = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in images]
    w = 2*round(.26*d)+1
    options = dict(winSize=(w, w), maxLevel=2, criteria=(3, 24, .02))
    mesh = np.mgrid[-7:8:2, -7:8:2].reshape(2, -1).T*(d/35)
    support = []
    for i in range(1, len(arms)):
        for a, b in ((i-1, i), (i, i-1)):
            for field in ("hand", "cuff", "elbow", "body"):
                u, v = getattr(arms[a], field), getattr(arms[b], field)
                hand = field == "hand"
                pts = np.column_stack(np.nonzero(arms[a].palm))[:, ::-1] if hand else mesh+u
                mask = arms[b].palm if hand else arms[b].mask
                pts = np.ascontiguousarray(pts, dtype='float32')
                p, ok, error = cv2.calcOpticalFlowPyrLK(gray[a], gray[b], pts, None, **options)
                back, valid, _ = cv2.calcOpticalFlowPyrLK(gray[b], gray[a], p, None, **options)
                dst = cv2.dilate(mask.astype('uint8'), np.ones((3, 3), 'uint8'))
                inside = cv2.remap(dst, p[:, None, :], None, cv2.INTER_NEAREST)[:, 0] > 0
                passed = ((ok[:, 0] > 0) & (valid[:, 0] > 0) & (error[:, 0] < 26) & inside
                          & (np.linalg.norm(p-v, axis=1) < .38*d)
                          & (np.linalg.norm(back-pts, axis=1) < .085*d))
                if (passed.sum() < max(8, .14*len(pts))
                        or np.linalg.norm(np.ptp(pts[passed], axis=0)) < .19*d):
                    return None
                support.append(int(passed.sum()))
    return min(support)


def _witness(images, balls, people, d, level):
    arms = []
    for i in range(2, 7):
        im, ball = images[i], balls[i]
        rear, front, others = people[i]
        delta = np.minimum(*(cv2.absdiff(im, ref).max(axis=2) for ref in (images[0], images[-1])))
        arm = _arm(im, delta, ball, rear, front, d, level)
        if (not arm or i <= 4 and not .47 <= arm.gap < .56
                or i == 5 and not .77 <= arm.gap < 1.55
                or i == 6 and arm.gap < arms[-1].gap+.53):
            return None
        if any(_spare(im, images[5:], arm, ball, box) for box in others):
            return None
        if arms:
            prev = arms[-1]
            if (dist(prev.body, arm.body) > .65*d or dist(prev.elbow, arm.elbow) > .9*d
                    or dist(prev.cuff, arm.cuff) > .94*d or dist(prev.hand, arm.hand) > 1.04*d):
                return None
            shift = np.array([ball.x-balls[i-1].x, ball.y-balls[i-1].y])
            if i <= 4 and (np.linalg.norm(arm.hand-prev.hand-shift) > .22*d
                           or np.linalg.norm(arm.cuff-prev.cuff-shift) > .3*d):
                return None
        arms.append(arm)
    count = _motion(images[2:7], arms, d)
    return (arms, count) if count else None


def _players(tracks, strict, reverse, seed, conflict, at, stamps):
    matches = conflict["others"]
    if len(matches) != 1:
        return []
    uid = [k for k, p in tracks.at[seed.pts].items() if p.box.rounded() == matches[0]["box"]]
    if len(uid) != 1 or uid[0] == seed.key:
        return []
    result = []
    for key in (uid[0], seed.key):
        people = [tracks.at.get(t, {}).get(key) for t in stamps]
        if any(not q or q.box.conf < .4 or not any(q is k for k in at[t].people)
               for t, q in zip(stamps, people)):
            return []
        for source, sign in ((tracks, 1), (strict, 1), (reverse, -1)):
            ids = [j for j, q in source.at.get(sign*stamps[0], {}).items() if q is people[0]]
            if len(ids) != 1 or any(source.at.get(sign*t, {}).get(ids[0]) is not q
                                    or (sign*t, ids[0]) in source.ambiguous for t, q in zip(stamps, people)):
                return []
        result.append(people)
    rows = []
    back = Box(*matches[0]["box"])
    for t, q, f in zip(stamps, *result):
        if (not .4 <= q.box.h/f.box.h <= .72 or f.box.b-q.box.b < .19*f.box.h
                or (q.box.x-f.box.x)*(back.x-seed.box.x) <= 0):
            return []
        rows.append((q.box, f.box, [p.box for p in at[t].people if p is not q and p is not f]))
    return rows


def _clear(images, ball):
    """Check the last reported departure too: a new hand can redirect the ball."""
    im = images[7]
    y, x = np.ogrid[:im.shape[0], :im.shape[1]]
    radius = np.hypot(x-ball.x, y-ball.y)/ball.d
    change = np.minimum(*(cv2.absdiff(im, images[i]).max(axis=2) for i in (3, 5)))
    ring = (radius >= .59) & (radius <= 1.38)
    return ring.sum() >= 4.5*ball.d**2 and np.count_nonzero((change > 14) & ring) < .025*ball.d**2


def _read(images, observed, people, origin, proof):
    x, y = origin
    balls = [Ball(p.pts, p.x-x, p.y-y, p.d, p.conf) for p in observed]
    local = [(q.shift(-x, -y), f.shift(-x, -y), [b.shift(-x, -y) for b in rest]) for q, f, rest in people]
    d = median(p.d for p in balls)
    if any(not .088 <= p.d/q.h <= .19 or not .045 <= p.d/f.h <= .093
           for p, (q, f, _) in zip(balls, local)):
        return None
    if not _clear(images, balls[7]) or any(p.y >= q.t-.16*q.h for p, (q, _, _) in zip(balls[7:], local[7:])):
        return None
    a, b = [_witness(images, balls, local, d, k) for k in (0, 1)]
    if not a or not b:
        return None
    views = []
    for i, (s, other) in enumerate(zip(a[0], b[0]), 2):
        row = dict(pts=balls[i].pts, source=people[i][0].rounded(), gap=round(s.gap, 3))
        for part in ("body", "elbow", "cuff", "hand"):
            point = getattr(s, part)
            if dist(point, getattr(other, part)) > .16*d:
                return None
            row[part] = [round(float(v), 2) for v in point+origin]
        views.append(row)
    torso, other, _ = people[5]
    # Highlight only the rear chest. Never pass an overlapping composite
    # person box to portrait framing or the garment gallery.
    box = Box(torso.x-.34*torso.w, torso.t+.16*torso.h, torso.x+.34*torso.w, torso.t+.54*torso.h, torso.conf)
    if box.iou(other) > .01:
        return None
    release = dict(pts=balls[5].pts, method="sleeve_transfer", box=box.rounded(),
                   coupled=[p.pts for p in balls[2:5]], departed=[p.pts for p in balls[6:8]])
    return release, dict(**proof, views=views, min_inliers=min(a[1], b[1]),
                         source_balls=[p.compact() for p in observed[2:8]])


def verify(tools, video, event, scenes, tracks, strict, reverse, seed, conflict, arcs, repeats, check):
    proposal = short_flight.window(event, arcs, scenes, seed, repeats, video.base)
    if not proposal:
        return None
    balls, proof = proposal
    stamps = [p.pts for p in balls]
    people = _players(tracks, strict, reverse, seed, conflict, {s.pts: s for s in scenes}, stamps)
    if not people:
        return None
    d = median(b.d for b in balls)
    left = 2*round((min(min(q.l, f.x-d) for q, f, _ in people)-d)/2)
    top = 2*round((min(p.y for p in balls)-1.7*d)/2)
    right = 2*round((max(max(q.r, f.x+d) for q, f, _ in people)+d)/2)
    bottom = 2*round(max(q.b for q, _, _ in people)/2)
    w, h = right-left, bottom-top
    if (left < 0 or top < 0 or right > video.width or bottom > video.height
            or w > 1200 or w*h*len(stamps)*3 > 15*1024**2):
        return None
    images = reach._sample(tools, video, stamps, (left, top, w, h), check)
    if images:
        return _read(list(images.values()), balls, people, (left, top), proof)
    return None
