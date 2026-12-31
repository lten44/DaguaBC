"""Recheck both phases of a sparsely sampled launch without crediting interpolated points."""
from __future__ import annotations

from dataclasses import replace
from math import hypot
from statistics import median

import cv2
import numpy as np

from .events import Ball
from .flight import _relative
from .groups import trusted_span
from .tracks import Scene, associate


def needs_check(p, proof, base):
    if not proof or proof.get("stage") != "measured_launch" or proof.get("position_only"):
        return False
    return (len(set(p.held).intersection(proof["shared"])) < 3 or
            any((b-a)*base*1000 > 85 for a, b in zip(p.held, p.held[1:])))


def _distinct(times, base):
    """At most one vote per 40 ms bucket, spanning at least 80 ms."""
    times = sorted(set(times))
    return (len(times) >= 3 and (times[-1]-times[0])*base*1000 >= 80 and
            len({int((t-times[0])*base*1000//40) for t in times}) >= 3 and
            any(min(t-times[0], times[-1]-t)*base*1000 >= 35 for t in times[1:-1]))


def _circle(image, scale):
    # No extrapolated centre: test the entire hand area, veto any rival peak.
    radius = round(.81*scale)
    axis = np.arange(-radius, radius+1)
    rho = np.hypot(axis[:, None], axis[None, :])/scale
    b, g, r = cv2.split(image.astype(np.int16))
    mask = ((r-b >= 24) & (r-g >= 13) & (r >= 50) & (g >= b-1)).astype(np.float32)

    def density(domain):
        return cv2.filter2D(mask, -1, domain.astype(np.float32)/domain.sum(), borderType=cv2.BORDER_CONSTANT)

    core = density(rho < .45)
    ring = density((rho > .54) & (rho < .76))
    score = core-.6*ring
    _, first, _, (x, y) = cv2.minMaxLoc(score)
    if (first < .53 or ring[y, x] > .17 or
            min(x, y, image.shape[1]-x, image.shape[0]-y) <= radius):
        return None
    cv2.circle(score, (x, y), round(.75*scale), 0., -1)
    if cv2.minMaxLoc(score)[1] >= .40:
        return None
    return x, y, round(first, 4)


def _patch(video, proof, p, held, primary):
    x, y, w = proof["rim"]
    points = [primary[t] for t in (*held, p.pts)]
    d = median(o.d for o in points)*w
    left = max(0, round(x+min(q.x for q in points)*w-2*d))
    right = min(video.width, round(x+max(q.x for q in points)*w+2*d))
    top = max(0, round(y+min(q.y for q in points)*w-2*d))
    bottom = min(video.height, round(y+max(q.y for q in points)*w+2*d))
    measured = {}

    def inspect(frame):
        if frame.pts > p.pts:
            return
        h, width = frame.image.shape[:2]
        scale = width/video.width
        u, v = round(left*scale), round(top*scale)
        patch = frame.image[v:round(bottom*scale), u:round(right*scale)]
        if d*scale < 16 or not patch.size:
            return
        found = _circle(patch, d*scale)
        if found:
            a, b, score = found
            measured[frame.pts] = ((u+a)/scale, (v+b)/scale, score)
    return inspect, measured


def _same_tracks(span, tracks, release, rich, base):
    """Test all three associations with *all* added frames present at once."""
    dense, strict = associate(rich, base, joint=True), associate(rich, base)
    reverse = associate([Scene(-s.pts, s.people, [], s.rim) for s in reversed(rich)], base, joint=True)
    original = tracks.traces[release.key].points
    body = original[release.pts]
    keys = [next((k for k, o in a.at[release.pts].items() if o is body), None)
            for a in (dense, strict)]
    if None in keys:
        return None
    p, q = [replace(release, key=k) for k in keys]
    common = trusted_span(dense, p, strict, q, reverse, base)
    if not set(span) <= common:
        return None
    stream = dense.traces[p.key].points
    if any(t in tracks.at and stream.get(t) is not original.get(t) for t in common):
        return None
    return common.intersection(original), stream


def _contact(view, body, point, rim):
    x, y, w = rim
    seen = False
    for ball in view.balls:
        if ball.conf < .06:
            continue
        d = hypot((ball.x-x)/w-point.x, (ball.y-y)/w-point.y)/point.d
        if d < .28 and .72 <= ball.d/(w*point.d) <= 1.34:
            seen = True
        elif d < 2.4 and ball.conf >= .15:
            return None
    for o in view.people:
        if o is body or o.box.conf < .22:
            continue
        u, v, d = _relative(o.box, point, rim)
        if abs(u) < .5*o.box.w/o.box.h+.04 and -.18 < v < .48 and .055 < d < .255:
            return None
    return seen


def recheck(observe, model, tools, video, history, scenes, tracks, release, proof):
    """Only remeasure if both crops had a real, continuous view of the body."""
    base = video.base
    if not needs_check(release, proof, base):
        return None
    left, right = proof["views"]
    a, b = [{r[0]: Ball(*r) for r in view["measured"]} for view in (left, right)]
    held = sorted(set(left["held"]).intersection(right["held"]))
    if not _distinct(held, base):
        return None
    first, last = held[0], release.depart[-1]
    expected = [t for t in proof["native_pts"] if first <= t <= last]
    if (not expected or expected[0] != first or expected[-1] != last or len(expected) > 40 or
            any((q-p)*base*1000 > 35 for p, q in zip(expected, expected[1:]))):
        return None
    inspect, measured = _patch(video, proof, release, held, a)
    original = {s.pts: s for s in scenes}
    repeated = []
    supplement = observe(model, tools, video, history, first, last+1, interval_ms=0, repeated=repeated,
                         existing=original, inspect=inspect)
    if (repeated or [s.pts for s in supplement] != expected or
            any(s.pts in original and original[s.pts] is not s for s in supplement)):
        return None
    full = {**original, **{s.pts: s for s in supplement}}
    checked = replace(release, held=tuple(held))
    result = _same_tracks(expected, tracks, checked, [full[t] for t in sorted(full)], base)
    if not result:
        return None
    common, stream = result
    x, y, w = proof["rim"]
    size = median(a[t].d for t in held)
    actual, centers = [], []
    for s in supplement:
        t = s.pts
        body = stream[t]
        if body.occlusion > .26 or body.box.conf < .38:
            return None
        if t <= release.pts:
            if t not in measured:
                return None
            u, v, strength = measured[t]
            point = Ball(t, (u-x)/w, (v-y)/w, size, 0.)
            centers.append(point)
            if any(t in view and hypot(point.x-view[t].x, point.y-view[t].y) > .25*size for view in (a, b)):
                return None
        else:
            point = a.get(t) or b.get(t)
            if not point:
                return None
        seen = _contact(s, body, point, proof["rim"])
        if seen is None:
            return None
        if t in held and seen and min(a[t].conf, b[t].conf) >= .06:
            u, v, d = _relative(body.box, point, proof["rim"])
            if abs(u) <= .55*body.box.w/body.box.h+.095 and -.18 < v < .76 and .055 < d < .256:
                actual.append(t)
    if not _distinct(actual, base):
        return None
    for l, m, r in zip(centers, centers[1:], centers[2:]):
        f = (m.pts-l.pts)/(r.pts-l.pts)
        if (r.y-m.y > .15*size or hypot(r.x-m.x, r.y-m.y) > .9*size or
                hypot(m.x-l.x-f*(r.x-l.x), m.y-l.y-f*(r.y-l.y)) > .18*size):
            return None
    return checked, common, dict(held=actual, frames=len(expected), added=len(full)-len(original),
                                 observations=[p.compact() for p in centers])
