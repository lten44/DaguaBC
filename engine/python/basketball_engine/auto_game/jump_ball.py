"""Recheck the rising end of a single independently observed high arc.

Only a complete, unambiguous moving object may request a local reread.
The original sky test is repeated with new *measured* detector anchors.
Motion alone cannot supply a ball, possession, score, or identity.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import hypot
from statistics import median

import cv2
import numpy as np

from . import flight, jump_sleeve, reach, sky, sleeve
from .events import Ball


@dataclass
class Reread:
    stamps: list[int]
    crop: tuple[int, int, int, int]
    size: int
    joint: list[int]
    early: list[Ball]
    motion: list


def request(scenes, arcs, event, base, data):
    route = [Ball(*p) for p in event["path"]]
    if (event["result"] != "likely" or event["conflicts"] or not route or not data or
            any(event.get(key) for key in ("launch_probe", "shot_anchor", "projection"))):
        return None
    line = sky._segment(data, base)
    if not line or len(scenes) < 20:
        return None
    a = line[0]
    x, y, w = scenes[0].rim
    if w <= 0 or any(q.d <= 0 for q in line):
        return None
    d = round(median(q.d*w for q in line[:5]))
    start = a.pts
    times = [s.pts for s in scenes if -.47 < (s.pts-start)*base <= .16]
    full = [s for s in scenes if times and times[0] <= s.pts <= event["pts"]]
    if (not 22 <= d <= 47 or not times or not full or full[-1].pts != event["pts"]
            or start not in times or not .49 < (event["pts"]-start)*base <= 1.62
            or np.max(np.ptp([s.rim for s in full], axis=0)) > .14*d
            or any(not .018 < (q.pts-p.pts)*base < .051 for p, q in zip(full, full[1:]))):
        return None
    joint = [t for t in times if t >= start]
    if (not 3 <= len(joint) <= 9 or joint != [q.pts for q in line[:len(joint)]]
            or not 12 <= len(times) <= 32 or (start-times[0])*base < .39):
        return None
    hits = [arc for arc in arcs if flight._arrival(arc, event["pts"], base, route) is not None]
    launches = [arc for arc in arcs if len(arc.points) >= 4 and
                -.13 <= (arc.points[-1].pts-start)*base <= .061 and
                -.40 < (arc.points[0].pts-start)*base < -.12]
    if (len(hits) != 1 or len(launches) != 1 or hits[0] is launches[0] or
            any(p.breaks or p.contests or p.exit_pts for p in hits+launches)):
        return None
    early = launches[0].points
    if (any(q.y >= p.y or not 0 < (q.pts-p.pts)*base <= .077 for p, q in zip(early, early[1:]))
            or sum(p.conf >= .15 for p in early) < 3 or
            any(p.d <= 0 or p.pts not in times for p in early)):
        return None
    direction = 1 if a.x > line[4].x else -1
    center = x+w*a.x+direction*2.2*d
    crop = (2*round((center-7*d)/2), 2*round((y+w*a.y-3.65*d)/2), 14*d, 18*d)
    return Reread(times, crop, d, joint, early, data)


def _single(boxes, image, d, successor=None):
    h, w = image.shape[:2]
    valid = [p for p in boxes if p.conf >= .09 and .42*d < max(p.w, p.h) < 1.9*d]
    if successor is not None:
        # An object far below the launch corridor cannot have reached the
        # next observed point in one frame. Keep every upper-court rival.
        valid = [p for p in valid if p.y < successor.y+5*d]
    if len(valid) != 1:
        return None
    q, = valid
    if (not .74*d < min(q.w, q.h) <= max(q.w, q.h) < 1.34*d
            or min(q.l, q.t, w-q.r, h-q.b) <= .13*d):
        return None
    return q


def _observed(model, images, window, check):
    d, joint = window.size, window.joint
    records = []
    for t in reversed(window.stamps[3:]):
        check()
        im = images[t]
        back = records[-1] if records else None
        p = _single(model.objects(im, size=576)[0], im, d, back)
        if not p or p.conf < .24:
            break
        q = _single(model.objects(im, size=416)[0], im, d, back)
        if not q or q.conf < .12:
            break
        if (hypot(p.x-q.x, p.y-q.y) > .16*d or
                abs((p.w+p.h)-(q.w+q.h)) > .36*d):
            return None
        ball = Ball(t, p.x, p.y, (p.w+p.h)*.5, p.conf)
        if records:
            previous = records[-1]
            if not .20*d < ball.y-previous.y < 1.1*d or abs(ball.x-previous.x) > .74*d:
                return None
        records.append(ball)
    records.reverse()
    if (len(records) < len(joint)+6 or
            [p.pts for p in records[-len(joint):]] != joint):
        return None
    return records


def _competitor(line, at, d):
    """Catch a weak second ball that never started its own track."""
    previous = []
    for p in line:
        if p.pts not in at:
            return True
        scene = at[p.pts]
        u, v, w = scene.rim
        x, y = u+w*p.x, v+w*p.y
        rivals = []
        for q in scene.balls:
            if q.conf < .055 or not .48*d < q.d < 1.76*d or q.y > v-.4*w:
                continue
            delta = hypot(q.x-x, q.y-y)
            if delta <= .39*d:
                continue
            if delta < 2.2*d or any(hypot(q.x-r.x, q.y-r.y) < 1.65*d and
                                    .7 < q.d/r.d < 1.43 for r in previous):
                return True
            rivals.append(q)
        previous = rivals
    return False


def _upper_touch(image, changed, x, y, d):
    """An extra moving finger can reach the disk from above or either side."""
    r = round(2*d)
    u, v = round(x)-r, round(y)-r
    l, t = max(u, 0), max(v, 0)
    cut = np.s_[t:v+2*r, l:u+2*r]
    blue, green, red = cv2.split(image[cut].astype(np.int16))
    rows, cols = np.ogrid[:len(blue), :blue.shape[1]]
    radius = np.hypot(cols+l-x, rows+t-y)/d
    warm = ((red-blue >= 14) & (red-green >= 5) & (green-blue >= -8) & (red > 52))
    mask = (warm & changed[cut] & (radius > .575) & (radius < 2.))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    for j, (_, _, _, _, area) in enumerate(stats[1:], 1):
        if area < .07*d*d:
            continue
        r, c = np.where(labels == j)
        touching = (radius[r, c] < .83) & (r+t < y+.2*d)
        if touching.sum() >= .012*d*d and radius[r, c].max() >= 1.05:
            return True
    return False


def _visible(image, background, p, d, *, covered=False):
    # Hands can mask the edge while holding the ball. Its centre and motion
    # are still required; from the release on, require the full disk.
    disk = (p.x, p.y, d, p.conf)
    if not covered and not sleeve._orange(image, disk):
        return False
    b, g, r = cv2.split(image.astype(np.int16))
    yy, xx = np.ogrid[:len(r), :r.shape[1]]
    inner = np.hypot(xx-p.x, yy-p.y) <= .36*d
    delta = cv2.absdiff(image, background).max(axis=2)
    changed = delta >= 15
    if (((r-b > 30) & (r > 60) & (r-g > 16))[inner].mean() < .82 or
            changed[inner].mean() < .66):
        return False
    if _upper_touch(image, changed, p.x, p.y, d):
        return False
    moving = image.copy()
    moving[~changed] = 0
    return not sleeve._extra(moving, disk)


def verify_path(model, scenes, route, base, window, images, background, check):
    shots = _observed(model, images, window, check)
    if not shots:
        return None
    d, joint = window.size, window.joint
    l, t = window.crop[:2]
    by = {q.pts: q for q in shots}
    starts = {q.pts: q for q in window.early}
    at = {s.pts: s for s in scenes}
    if not starts.keys() <= by.keys() or len(by) != len(shots):
        return None
    extra, normalized = {}, {}
    for i, p in enumerate(shots):
        s = at[p.pts]
        u, v, w = s.rim
        x, y = p.x+l, p.y+t
        if not _visible(images[p.pts], background, p, d, covered=i < 2):
            return None
        q = starts.get(p.pts)
        if q and (hypot(u+w*q.x-x, v+w*q.y-y) > .23*d or not .70*d <= w*q.d <= 1.31*d):
            return None
        if i >= 4 and any(c.box.conf >= .12 and c.box.t <= y+1.35*d and
                          c.box.l-d < x < c.box.r+d for c in s.people):
            return None
        if any(c.conf >= .055 and .41*d < c.d < 1.92*d and
               .26*d < hypot(c.x-x, c.y-y) < 5*d for c in s.balls):
            return None
        normalized[p.pts] = Ball(p.pts, (x-u)/w, (y-v)/w, p.d/w, p.conf)
        if p.pts in joint:
            extra[p.pts] = Ball(p.pts, x, y, p.d, p.conf)
    augmented = [replace(s, balls=[*s.balls, extra[s.pts]]) if s.pts in extra else s for s in scenes]
    result = sky.verify(window.motion, augmented, route, scenes[0].rim, base)
    if not result or result.proof["first_body"] or not set(joint) <= set(result.proof["anchors"]):
        return None
    if _competitor(result.points, at, d):
        return None
    for a, n in zip(result.points, joint):
        p = normalized[n]
        if (p.pts != a.pts or hypot(p.x-a.x, p.y-a.y) > .22*p.d or
                not .74 < p.d/a.d < 1.28):
            return None
    errors = [result.deviation(normalized[p.pts]) for p in shots[2:]]
    if max(errors) > .28 or median(errors) > .13:
        return None
    return shots, dict(result.proof, joint=joint, original=sorted(starts),
                       separate_anchors=sorted(set(result.proof["anchors"])-set(joint)),
                       max_departure_error=round(float(max(errors)), 4))


def verify(model, tools, video, scenes, arcs, event, data, check):
    window = request(scenes, arcs, event, video.base, data)
    if window is None:
        return None
    l, t, w, h = window.crop
    if (min(l, t) < 0 or l+w > video.width or t+h > video.height
            or len(window.stamps)*w*h*3 > 27 << 20):
        return None
    images = reach._sample(tools, video, window.stamps, window.crop, check)
    if not images:
        return None
    bg = reach._reference(list(images.values())[:3])
    route = [Ball(*row) for row in event["path"]]
    result = verify_path(model, scenes, route, video.base, window, images, bg, check)
    if not result:
        return None
    shots, evidence = result
    position = jump_sleeve.identify(model, window, images, bg, shots, scenes, video.base, check)
    if not position:
        return None
    release, views = position
    world = [Ball(p.pts, p.x+l, p.y+t, p.d, p.conf).compact() for p in shots]
    return release, dict(crop=list(window.crop), views=views, size=window.size,
                         source_balls=world, airborne=evidence)
