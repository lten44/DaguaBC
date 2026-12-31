"""Tie observations of a moving garment to an existing verified departure.

This challenge can neither create a release nor replace a player coordinate.
A mere print, including one on the nearest person, is never a possession.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot
from statistics import median

import cv2
import numpy as np

from . import motif
from .media import frames
from .vision import is_repeat


@dataclass
class Sample:
    pts: int
    mark: motif.Mark
    sides: set[int]


def _orange(image, ball):
    # Reject plausible nested detections unless the source shows a single
    # compact disk and clear outer sectors. This is never scoring evidence.
    cx, cy, d, _ = ball
    angles = np.arange(48)*(np.pi/24)
    radii = np.arange(.12, 1.25, .02)
    x = cx+d*np.cos(angles)[:, None]*radii
    y = cy+d*np.sin(angles)[:, None]*radii
    if x.min() < 1 or y.min() < 1 or x.max() >= image.shape[1]-1 or y.max() >= image.shape[0]-1:
        return False
    disk = cv2.remap(image, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR)
    hue, saturation, value = cv2.split(cv2.cvtColor(disk, cv2.COLOR_BGR2HSV))
    warm = disk[:, :, 2].astype(int)-disk[:, :, 0] > 32
    ink = (hue < 22) & (saturation > 84) & (value > 55) & warm
    edge = ink[:, (radii >= .34) & (radii <= .47)].mean(axis=1)
    clear = ink[:, (radii >= .57) & (radii <= .85)].mean(axis=1)
    return (ink[:, radii < .34].mean() >= .83 and sum((edge >= .5) & (clear < .5)) >= 20
            and sum(clear > .5) < 10 and sum(ink[:, radii > .85].mean(axis=1) > .5) < 10)


def _extra(image, ball):
    """Veto a second round region even if the model missed the other ball."""
    cx, cy, d, _ = ball
    u, v = np.indices((157, 157), np.float32)
    x = (v-78)/32
    y = (u-78)/32
    tile = cv2.remap(image, cx+x*d, cy+y*d, cv2.INTER_LINEAR)
    hue, saturation, value = cv2.split(cv2.cvtColor(tile, cv2.COLOR_BGR2HSV))
    warm = tile[:, :, 2].astype(int)-tile[:, :, 0] > 32
    ink = (hue < 22) & (saturation > 84) & (value > 55) & warm
    r = np.hypot(x, y)
    area = np.arange(-11, 12)
    disk = (np.hypot(area[:, None], area[None, :]) < 11).astype(np.float32)
    sectors = np.arctan2(area[:, None], area[None, :])
    quadrant = np.floor(np.remainder(sectors, 2*np.pi)*2/np.pi)
    weak = []
    crossed = (ink & (r > .54)).astype(np.float32)
    for i in range(4):
        part = disk*(quadrant == i)
        weak.append(cv2.filter2D(crossed, -1, part, borderType=cv2.BORDER_CONSTANT)/part.sum())
    peak = float(np.min(weak, axis=0)[r > .67].max())
    return peak > 2/3


def _connected(mark, image, ball, change, wrist=None):
    # Only a visible, contiguous limb from outside the collar to the
    # measured disk counts. No colour sample is used as a person's identity.
    a, b = mark.axis
    center = (np.array(ball[:2])-mark.center) @ np.array([[b, a], [-a, b]])
    sx, sy = center/mark.size
    d = ball[2]/mark.size
    if abs(sx) > 3.55 or not -5 < sy < -2 or not .80 <= d <= 1.65:
        return set()
    area = (-4, -6, 4, 1)
    patch = mark.align(image, area, 34)
    blue, green, red = cv2.split(patch.astype(np.int16))
    y, x = np.indices(patch.shape[:2])/34
    x -= 4
    y -= 6
    rho = np.hypot(x-sx, y-sy)/d
    visible = ((red > 57) & (red-green > 7) & (green-blue > -2)
               & (red-blue > 18) & (red < 246) & (green > 28))
    active = visible & (rho > .48) & (rho < 3.5) & (mark.align(change, area, 34) >= 18)
    sides = set()
    for side in (-1, 1):
        u = x*side
        mask = (active & ((u > .50) | ((u > .40) & (y < -1.60)) | ((y < -2.47) & (u > -.24)))
                & (u < 3.7) & (y < -.52) & (y > sy-.27))
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        shoulder = (u > .58) & (u < 1.20) & (y < -.75) & (y > -1.65)
        for index, pixels in enumerate(stats[1:, 4], 1):
            if 400 <= pixels <= 2750:
                joint = labels == index
                if wrist is not None:
                    tip = (np.asarray(wrist)-mark.center) @ np.array([[b, a], [-a, b]])/mark.size
                    if not (joint & (np.hypot(x-tip[0], y-tip[1]) < .24*d)).any():
                        continue
                if (joint & shoulder).sum() >= 75 and (joint & (rho < .62)).sum() >= 32:
                    sides.add(side)
    return sides


def _follow(a, b, left, right):
    """Require motion of the print itself, not a new detection in a nearby box."""
    if (not .80 <= b.size/a.size <= 1.25 or np.linalg.norm(a.center-b.center) > .85*a.size
            or abs(a.hole-b.hole) > .09 or a.order != b.order or a.side != b.side):
        return False
    x, y = a.center
    mask = np.zeros_like(left)
    cv2.circle(mask, (round(x), round(y)), round(.58*a.size), 255, -1)
    points = cv2.goodFeaturesToTrack(left, 20, .03, 3, mask=mask)
    if points is None or len(points) < 5:
        return False
    options = dict(winSize=(15, 15), maxLevel=2)
    moved, ok, _ = cv2.calcOpticalFlowPyrLK(left, right, points, None, **options)
    back, valid, _ = cv2.calcOpticalFlowPyrLK(right, left, moved, None, **options)
    consistent = np.linalg.norm((back-points)[:, 0], axis=1) <= .055*a.size
    shift = np.linalg.norm((moved-points)[:, 0]-(b.center-a.center), axis=1)
    return int((consistent & (shift <= .18*a.size) & (ok[:, 0] > 0) & (valid[:, 0] > 0)).sum()) >= max(
        4, .62*len(points))


def _hem(a, b, left, right, dt):
    """Track the trim as well as the print. Do not borrow a crossing player's shorts."""
    if a.seam is None or b.seam is None:
        return False
    pixels = a.seam.round().astype(np.int32)
    mask = np.zeros_like(left)
    mask[pixels[:, 1], pixels[:, 0]] = 255
    mask = cv2.dilate(mask, np.ones((9, 9), np.uint8))
    pts = cv2.goodFeaturesToTrack(left, 32, .03, 3, mask=mask)
    if pts is None or len(pts) < 3:
        return False
    options = dict(winSize=(13, 13), maxLevel=2)
    nxt, ok, _ = cv2.calcOpticalFlowPyrLK(left, right, pts, None, **options)
    back, valid, _ = cv2.calcOpticalFlowPyrLK(right, left, nxt, None, **options)
    returned = np.linalg.norm((back-pts)[:, 0], axis=1) <= .055*a.size
    same = np.linalg.norm((nxt-pts)[:, 0]-(b.center-a.center), axis=1)
    near = np.linalg.norm(nxt[:, 0, None, :]-b.seam[None, :, :], axis=2).min(axis=1)
    good = returned & (ok[:, 0] > 0) & (valid[:, 0] > 0)
    matched = good & (near < .26*a.size) & (same <= min(.42, max(.25, 6.5*dt))*a.size)
    return bool(matched.sum() >= max(3, .50*good.sum()))


def _measure(scene, expected, prev):
    x, y, scale = scene.rim
    if expected is not None:
        target = (x+expected[1]*scale, y+expected[2]*scale, expected[3]*scale)
        possible = [p for p in scene.balls if hypot(p.x-target[0], p.y-target[1]) < .15
                    and abs(p.d-target[2]) < .15]
    elif prev is not None:
        possible = [p for p in scene.balls if p.conf > .46 and .8 < p.d/prev.d < 1.25
                    and hypot(p.x-prev.x, p.y-prev.y) < .53*prev.d]
    else:
        return None
    if len(possible) != 1 or possible[0].conf < .46:
        return None
    p = possible[0]
    # A second plausible ball is disqualifying. Only an oversized envelope
    # around this very disk is checked against the native pixels below.
    for q in scene.balls:
        distance = hypot(q.x-p.x, q.y-p.y)/p.d
        if q is p or distance > 4 or q.conf < .10:
            continue
        if not (1.32 < q.d/p.d < 1.65 and distance < .53 and abs(q.x-p.x) < .18*p.d
                and q.y > p.y and q.conf < p.conf):
            return None
    if prev and (p.y < prev.y-.04*p.d or abs(p.x-prev.x) > .4*p.d or not .8 < p.d/prev.d < 1.25):
        return None
    return p


def interval(event, scenes, base):
    shot = event["shooter"]
    r = shot["release"]
    path = {row[0]: row for row in shot["path"]}
    held = r["coupled"]
    if not held or not path:
        return None
    if r.get("method") == "elevated_arm":
        # Join at the FIRST observation of the already independently
        # verified elevated arm, not at an occluded body later in the drive.
        end = held[0]
        stamps = [s.pts for s in scenes if s.pts <= end][-6:]
        if not shot["reach"].get("separated") or not set(shot["reach"]["separated"][0]) <= set(stamps):
            return None
    else:
        stamps = [s.pts for s in scenes if held[0] <= s.pts <= r["pts"]]
        if stamps != held+[r["pts"]]:
            return None
    if (not 5 <= len(stamps) <= 11 or not .14 <= (stamps[-1]-stamps[0])*base <= .35
            or any(not .012 <= (b-a)*base <= .079 for a, b in zip(stamps, stamps[1:]))):
        return None
    samples = {s.pts: s for s in scenes if s.pts in stamps}
    if np.max(np.ptp([s.rim for s in samples.values()], axis=0)) > .1*median(s.rim[2] for s in samples.values()):
        return None
    balls = {}
    prev = None
    for t in reversed(stamps):
        if t not in path and (t >= min(path) or not prev):
            return None
        prev = _measure(samples[t], path.get(t), prev)
        if prev is None:
            return None
        balls[t] = prev
    d = median(b.d for b in balls.values())
    if not 26 <= d <= 78 or balls[stamps[0]].y-balls[stamps[-1]].y < 1.12*d:
        return None
    return {t: balls[t] for t in stamps}


def _to_end(samples, images, base):
    """A disappearing hem may be transported for at most 85 ms by its actual points."""
    last = next((i for i in reversed(range(len(samples))) if samples[i].mark.seam is not None), None)
    if last is None or (samples[-1].pts-samples[last].pts)*base > .085:
        return False
    if last == len(samples)-1:
        return True
    a = samples[last].mark
    gray = cv2.cvtColor(images[samples[last].pts], cv2.COLOR_BGR2GRAY)
    pixels = a.seam.round().astype(np.int32)
    mask = np.zeros_like(gray)
    mask[pixels[:, 1], pixels[:, 0]] = 255
    pts = cv2.goodFeaturesToTrack(gray, 32, .03, 3, mask=cv2.dilate(mask, np.ones((9, 9), np.uint8)))
    if pts is None:
        return False
    for item in samples[last+1:]:
        b = item.mark
        right = cv2.cvtColor(images[item.pts], cv2.COLOR_BGR2GRAY)
        options = dict(winSize=(13, 13), maxLevel=2)
        nxt, ok, err = cv2.calcOpticalFlowPyrLK(gray, right, pts, None, **options)
        back, valid, _ = cv2.calcOpticalFlowPyrLK(right, gray, nxt, None, **options)
        returned = np.linalg.norm((back-pts)[:, 0], axis=1) <= .055*a.size
        relative = np.linalg.norm((nxt-pts)[:, 0]-(b.center-a.center), axis=1)
        pts = nxt[returned & (ok[:, 0] > 0) & (valid[:, 0] > 0)
                  & (err[:, 0] < 24) & (relative <= .30*a.size)]
        if len(pts) < 4 or np.ptp(pts[:, 0], axis=0).max() < .22*a.size:
            return False
        a, gray = b, right
    return True


def check_images(images, balls, origin, base, wrist=None):
    left, top = origin
    if not balls or list(images) != list(balls):
        return None
    first = next(iter(balls))
    initial = balls[first]
    baseline = images[first]
    cutoff = round(initial.y-top-.90*initial.d)
    samples = []
    run = []
    tracked_hem = False
    common = {-1, 1}
    previous = None
    for t, image in images.items():
        ball = balls[t]
        local = (ball.x-left, ball.y-top, ball.d, ball.conf)
        if not _orange(image, local) or _extra(image, local) or (
                samples and is_repeat(images[samples[-1].pts], image)):
            return None
        change = cv2.absdiff(image, baseline).max(axis=2)
        change[cutoff:] = 255
        candidates = [m for m in motif.read(image)
                      if hypot(m.center[0]-local[0], m.center[1]-local[1]) < 5*ball.d]
        if len(candidates) != 1:
            return None
        mark = candidates[0]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        tip = np.asarray(wrist)-origin if wrist is not None and t == max(balls) else None
        sides = _connected(mark, image, local, change, tip)
        common &= sides
        if not common or (samples and not _follow(samples[-1].mark, mark, previous, gray)):
            return None
        if samples and _hem(samples[-1].mark, mark, previous, gray, (t-samples[-1].pts)*base):
            if not run:
                run.append(samples[-1].pts)
            run.append(t)
            tracked_hem = len(run) >= 3 and (run[-1]-run[0])*base >= .09
        elif mark.seam is not None:
            tracked_hem = False
            run.clear()
        previous = gray
        samples.append(Sample(t, mark, sides))
    return samples if tracked_hem and _to_end(samples, images, base) else None


def burst(tools, video, balls, wrist=None):
    d = median(p.d for p in balls.values())
    left = max(0, 2*round((min(b.x for b in balls.values())-5*d)/2))
    top = max(0, 2*round((min(b.y for b in balls.values())-1.7*d)/2))
    right = min(video.width, 2*round((max(b.x for b in balls.values())+5*d)/2))
    bottom = min(video.height, 2*round((max(b.y for b in balls.values())+7*d)/2))
    crop = left, top, right-left, bottom-top
    images = {}
    last = None
    for f in frames(tools, video, min(balls), max(balls)+1, width=4096, crop=crop):
        if last is not None and is_repeat(last, f.image):
            continue
        last = f.image
        images[f.pts] = last
    samples = check_images(images, balls, (left, top), video.base, wrist)
    if samples:
        for s in samples:
            s.mark.center += [left, top]
    return samples
