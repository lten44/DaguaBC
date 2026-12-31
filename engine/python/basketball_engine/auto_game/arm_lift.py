"""Try a measured upper-body position when boxes hide a clean close-range lift.

The native hoop observation and the full-court arc must agree before the rim.
This never establishes a make, a player identity or a track for the gallery.
"""
from __future__ import annotations

from math import hypot
from statistics import median

import numpy as np

from . import flight, reach
from .events import Ball
from .support_arm import assess


def eligible(event, z):
    return bool(event["result"] == "likely" and not event["conflicts"] and event["path"]
                and not any(event.get(k) for k in ("projection", "launch_probe", "shot_anchor"))
                and z.reason == "no_departure" and not z.choices and z.selected is None
                and z.diagnostics.get("arrivals") == 1 and not z.diagnostics.get("competing_ball"))


def _overlap(arc, event, base):
    """Hand off to a dense rim observation before a whole-frame camera can lose the ball."""
    native = {p[0]: Ball(*p) for p in event["path"]}
    common = [p for p in arc.points if p.pts in native and p.pts <= event["pts"]
              and min(p.conf, native[p.pts].conf) >= .30]
    if len(common) < 5 or any(min(p.d, native[p.pts].d) <= 0
                              or hypot(p.x-native[p.pts].x, p.y-native[p.pts].y) > .32*p.d
                              or not .72 < p.d/native[p.pts].d < 1.38 for p in common):
        return None
    first, last = common[0].pts, common[-1].pts
    if (len(native) != len(event["path"]) or (last-first)*base < .10
            or not 0 <= (event["pts"]-last)*base <= .2
            or any(not 0 < (b.pts-a.pts)*base <= .082 for a, b in zip(common, common[1:]))):
        return None
    tail = [p for t, p in native.items() if last <= t <= event["pts"]]
    if (not tail or tail[-1].pts != event["pts"] or abs(tail[-1].x) > .45
            or any(p.conf < .25 or abs(p.x) > .95 or abs(p.y) > .85 for p in tail)
            or any(not 0 < (b.pts-a.pts)*base <= .105 or hypot(b.x-a.x, b.y-a.y) > .52
                   or b.y < a.y-.06 for a, b in zip(tail, tail[1:]))):
        return None
    return [p.pts for p in common]


def _one(scene, p):
    x, y, w = scene.rim
    ball = Ball(p.pts, x+p.x*w, y+p.y*w, p.d*w, p.conf)
    rivals = [q for q in scene.balls if q.conf >= .10 and .45*ball.d <= q.d <= 1.8*ball.d
              and hypot(q.x-ball.x, q.y-ball.y) < 5*ball.d]
    if len(rivals) != 1 or hypot(rivals[0].x-ball.x, rivals[0].y-ball.y) > .01:
        return None
    return rivals[0]


def _rising(seq, scale, base):
    if (not .08 <= (seq[3].pts-seq[0].pts)*base <= .20
            or not .052 <= (seq[-1].pts-seq[3].pts)*base <= .15):
        return False
    return all(.28*scale < a.y-b.y < 1.16*scale and abs(b.x-a.x) < .34*scale
               for a, b in zip(seq, seq[1:]))


def windows(scenes, flights, event, base):
    route = [Ball(*row) for row in event["path"]]
    if not route or any(p.d <= 0 for p in route):
        return []
    options = [a for a in flights if flight._arrival(a, event["pts"], base, route) is not None]
    if len(options) != 1:
        return []
    arc, = options
    if arc.breaks or arc.contests or arc.exit_pts:
        return []
    overlap = _overlap(arc, event, base)
    if not overlap:
        return []
    points = {p.pts: p for p in arc.points}
    times = [s.pts for s in scenes]
    obs = {s.pts: s for s in scenes}
    if overlap[-1] not in obs or len(times) != len(obs) or len(points) != len(arc.points):
        return []
    finish = times.index(overlap[-1])
    # No earlier visit followed by a potential rebound or a second shot.
    visited = False
    for p in arc.points:
        if p.pts >= overlap[0]:
            break
        if visited and p.y > 1:
            return []
        visited |= p.y < 0 and abs(p.x) < 1.3
    # A second plausible ball at the handoff or a change of camera disqualifies the lift.
    native = {p.pts: p for p in route}
    for scene in scenes[finish+1:]:
        if scene.pts > event["pts"]:
            break
        x, y, w = scene.rim
        nearby = [b for b in scene.balls if b.conf >= .10 and .22*w < b.d < 1.12*w
                  and hypot(b.x-x, b.y-y) < 2.8*w]
        if not nearby:
            continue
        q = native.get(scene.pts)
        if len(nearby) != 1 or q is None or q.d <= 0:
            return []
        b, = nearby
        limit = .32 if b.conf >= .23 else .55
        if (not .60 <= b.d/(w*q.d) <= 1.60 or
                hypot((b.x-x)/w-q.x, (b.y-y)/w-q.y) > limit*q.d):
            return []
    found = []
    for index in range(6, min(len(times)-2, finish)):
        t = times[index]
        if (t not in points or not .32 <= (overlap[0]-t)*base <= 1.02
                or not .40 < points[t].y < 2.75 or abs(points[t].x) > 2.5):
            continue
        stamps = times[index-6:index+3]
        path = times[index-3:finish+1]
        if (len(path) < 12 or any(u not in points or points[u].conf < .23 for u in path)
                or any(not 0 < (b-a)*base <= .081 for a, b in zip(times[index-6:finish], times[index-5:finish+1]))):
            continue
        measured = [_one(obs[u], points[u]) for u in path]
        if not all(measured):
            continue
        scale = round(median(p.d for p in measured[:6]))
        if (not 22 <= scale <= 46 or not _rising(measured[:6], scale, base)
                or any(not .73*scale <= p.d <= 1.30*scale for p in measured)
                or np.max(np.ptp([obs[u].rim for u in path], axis=0)) > .10*scale):
            continue
        # No second impulse or lateral transfer on the way to the basket.
        if (any(abs(b.x-a.x) > .55*scale or b.y > a.y+.16*scale or a.y-b.y > 1.22*scale
                for a, b in zip(measured, measured[1:])) or min(p.y for p in measured) > obs[t].rim[1]):
            continue
        found.append((stamps, measured[:6], scale, overlap))
    return found if len(found) <= 9 else []


def _players(limbs, balls, obs, tracks, strict, reverse, origin, scale):
    """Bind the visible torso to one continuing person in all three associations."""
    left, top = origin
    ids, views = set(), []
    for limb, ball in zip(limbs, balls):
        t = ball.pts
        mid, level = limb.center
        mid += left
        level += top
        people = [p for p in obs[t].people if p.box.t < level < p.box.b and abs(p.box.x-mid) < .84*scale]
        if len(people) != 1:
            return None
        person, = people
        rect = person.box
        if (rect.conf < .45 or abs(rect.x-mid) > .48*scale
                or not 5.5*scale < rect.h < 11*scale or not 1.5*scale < rect.w < 3.8*scale
                or not .10 < (level-rect.t)/rect.h < .34
                or not rect.l <= limb.joint[0]+left <= rect.r or not rect.l <= limb.opposite[0]+left <= rect.r):
            return None
        keys = []
        for series, u in ((tracks, t), (strict, t), (reverse, -t)):
            options = [i for i, b in series.at.get(u, {}).items() if b is person]
            if len(options) != 1:
                return None
            keys.append(options[0])
        ids.add(tuple(keys))
        if len(ids) > 1:
            return None
        views.append(dict(pts=t, source=rect.rounded(), joint=[limb.joint[0]+left, limb.joint[1]+top],
                          opposite=[limb.opposite[0]+left, limb.opposite[1]+top], gap=round(limb.gap, 3)))
    return views


def _sample_area(found):
    stamps = sorted({t for ts, *_ in found for t in ts})
    balls = {p.pts: p for _, bs, *_ in found for p in bs}
    size = max(s for _, _, s, _ in found)
    x = [b.x for b in balls.values()]
    y = [b.y for b in balls.values()]
    left = 2*round((min(x)-3.45*size)/2)
    top = 2*round((min(y)-1.6*size)/2)
    width = 2*round((max(x)-left+3.45*size)/2)
    height = 2*round((max(y)-top+4*size)/2)
    return stamps, (left, top, width, height)


def _assess_views(images, found, scenes, tracks, strict, reverse, origin):
    obs = {s.pts: s for s in scenes}
    left, top = origin
    hits = []
    for stamps, balls, scale, overlap in found:
        views = {t: images[t] for t in stamps}
        local = {p.pts: Ball(p.pts, p.x-left, p.y-top, p.d, p.conf) for p in balls}
        limbs = assess(views, local, scale)
        if not limbs:
            continue
        support = _players(limbs, balls, obs, tracks, strict, reverse, origin, scale)
        if not support:
            return None
        # Mark only this visible upper body, not the overlapping full detection.
        anchor = support[3]
        x, y = anchor["joint"]
        xx, yy = anchor["opposite"]
        body = anchor["source"]
        box = [max(body[0], min(x, xx)-.10*scale), max(body[1], min(y, yy)-.52*scale),
               min(body[2], max(x, xx)+.10*scale), min(body[3], max(y, yy)+1.47*scale)]
        release = dict(pts=stamps[6], box=[round(float(u), 3) for u in box], method="arm_lift",
                       coupled=stamps[3:6], departed=stamps[7:])
        hits.append((release, dict(views=support, overlap=overlap)))
    return hits[0] if len(hits) == 1 else None


def verify(tools, video, scenes, tracks, strict, reverse, flights, event, check):
    found = windows(scenes, flights, event, video.base)
    if not found:
        return None
    stamps, crop = _sample_area(found)
    x, y, w, h = crop
    if (min(x, y) < 0 or x+w > video.width or y+h > video.height
            or len(stamps) > 22 or len(stamps)*w*h*3 > 10*1024**2):
        return None
    images = reach._sample(tools, video, stamps, crop, check)
    if images:
        return _assess_views(images, found, scenes, tracks, strict, reverse, (x, y))
    return None
