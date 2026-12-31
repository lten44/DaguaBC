"""An independent full-width motion test for shots above a stationary rim.

The motion pass has no access to a roster, body tracks or a proposed shooter.
A foreground observation always has confidence zero. It is never used as a
detector observation of possession, separation, rim entry or a score.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot
from typing import Callable

import cv2
import numpy as np

from .airborne import _projection
from .events import Ball
from .media import frames


@dataclass(frozen=True)
class Flight:
    points: list[Ball]
    rim: tuple[float, float, float]
    deviation: Callable[[Ball], float]
    proof: dict


def _moving(background, image, rim, scale, pts):
    """Read the *entire* upper court, no crop driven by the selected arc."""
    x, y, w = rim
    blue, green, red = cv2.split(cv2.absdiff(background, image))
    delta = cv2.max(cv2.max(blue, green), red)
    mask = cv2.morphologyEx(cv2.threshold(delta, 22, 255, cv2.THRESH_BINARY)[1], cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    if cv2.countNonZero(mask) > mask.size*.035:
        return None
    found = []
    size = w*scale
    for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        l, t, a, b = cv2.boundingRect(c)
        if min(a, b) < .24*size or max(a, b) > 1.9*size:
            continue
        area = cv2.contourArea(c)
        if area < .095*size*size:
            continue
        u = ((l+(a-1)*.5)/scale-x)/w
        v = ((t+(b-1)*.5)/scale-y)/w
        d = (a*b)**.5/size
        if v < -.77 and .52 <= a/b <= 1.65 and area >= .38*a*b:
            found.append(Ball(pts, u, v, d, 0.))
    return found


def _segment(data, base):
    # An ambiguous frame invalidates the shot. Dropping a second candidate
    # before fitting could splice the rising ball to a different falling ball.
    chain, pieces = [], []
    for obs in data:
        if obs is None or len(obs) > 1:
            return None
        if not obs:
            continue
        p, = obs
        if chain:
            a = chain[-1]
            dt = float((p.pts-a.pts)*base)
            if not 0 < dt <= .060 or hypot(p.x-a.x, p.y-a.y) > .27+24*dt:
                if len(chain) >= 6:
                    pieces.append(chain)
                chain = []
        chain.append(p)
    if len(chain) >= 6:
        pieces.append(chain)
    if len(pieces) != 1:
        return None
    line, = pieces
    if not (22 <= len(line) <= 125 and .50 <= (line[-1].pts-line[0].pts)*base <= 1.78):
        return None
    top = min(range(len(line)), key=lambda j: line[j].y)
    if (not 6 <= top <= len(line)-7 or
            min(line[0].y, line[-1].y) - line[top].y < 1.0 or abs(line[-1].x) > 1.1):
        return None
    for a, p, q in zip(line, line[1:], line[2:]):
        u = (p.pts-a.pts)/(q.pts-a.pts)
        if (not .76 < p.d/q.d < 1.32 or
                hypot(p.x-a.x-u*(q.x-a.x), p.y-a.y-u*(q.y-a.y)) > .19*p.d):
            return None
    return line


def _consistent(line, route, scenes, rim, base):
    """Bind measured motion to the independently observed PRE-contact ball."""
    x, y, w = rim
    table = {p.pts: p for p in line}
    hits = []
    for q in route:
        p = table.get(q.pts)
        if not p or q.conf < .17:
            continue
        if hypot(q.x-p.x, q.y-p.y) > .34*p.d or not .55 < q.d/p.d < 1.62:
            return None
        hits.append(q)
    if (len(hits) < 3 or (line[-1].pts-hits[-1].pts)*base > .045 or
            hits[-1].y-hits[0].y < .33 or
            any(q.y+.04 < p.y for p, q in zip(hits, hits[1:]))):
        return None
    # Raw observations from the full field can veto apparently clean motion.
    # Do not require the detector to see the ball in the missing section.
    anchors, touch = [], []
    for scene in scenes:
        if not line[0].pts <= scene.pts <= line[-1].pts:
            continue
        p = table.get(scene.pts)
        for ball in scene.balls:
            if ball.conf < .15 or ball.y > y-.78*w or not .16*w < ball.d < 1.85*w:
                continue
            if p is None or hypot((ball.x-x)/w-p.x, (ball.y-y)/w-p.y) > .40*p.d:
                return None
            anchors.append(p.pts)
        if p is None:
            continue
        a, b, d = x+p.x*w, y+p.y*w, p.d*w
        for o in scene.people:
            if (o.box.conf >= .15 and o.box.l-d*.64 <= a <= o.box.r+d*.64
                    and o.box.t-d*.64 <= b <= o.box.b+d*.64):
                # Only a release hand may touch the very start. Require its
                # exact observed body to agree with the independent launch.
                if p is not line[0] or touch or o.box.t < b:
                    return None
                touch.append((scene.pts, o.box.rounded()))
    if len(set(anchors)) < 3 or (min(anchors)-line[0].pts)*base > .17:
        return None
    return dict(anchors=sorted(set(anchors)), rim_match=[p.pts for p in hits], first_body=touch)


def verify(data, scenes, route, rim, base):
    line = _segment(data, base)
    if not line:
        return None
    proof = _consistent(line, route, scenes, rim, base)
    if not proof:
        return None
    # Alternating native frames are excluded from the fit. Neither group
    # uses manually tagged times to select the trajectory.
    fitted = _projection(line[::2], line[1::2], base, (0., 0., 1.), complete=True)
    if not fitted:
        return None
    stats, deviation = fitted
    if stats["max_error"] > .25 or stats["median_error"] > .10:
        return None
    proof.update(air=[p.compact() for p in line], fit=stats, held_out=[p.pts for p in line[1::2]],
                 rim=list(rim))
    return Flight(line, rim, deviation, proof)


def measure(tools, video, scenes, target, route, *, missing_sky=None):
    if len(scenes) < 20 or sum(q.y < -.77 and q.conf >= .17 for q in route) < 3:
        return None
    rim = scenes[0].rim
    x, y, w = rim
    height = int(y-.1*w)
    scale = min(1., 1280/video.width)
    if (not 80 <= height*scale <= 500 or not 16 <= scale*w <= 100 or
            any(hypot(a-x, b-y) > .08*w or abs(c/w-1) > .08 for a, b, c in (s.rim for s in scenes))):
        return None
    lo = max(scenes[0].pts, target-video.ticks(1880))
    images, stamps = [], []
    for frame in frames(tools, video, lo, target+1, width=1280, crop=(0, 0, video.width, height)):
        if len(stamps) >= 130 or (len(stamps)+1)*frame.image.nbytes > 145 << 20:
            return None
        images.append(frame.image)
        stamps.append(frame.pts)
    if len(images) < 24:
        return None
    sample = np.stack(images[::len(images)//7])
    background = np.median(sample, axis=0, overwrite_input=True).astype(np.uint8)
    data = [_moving(background, img, rim, scale, t) for t, img in zip(stamps, images)]
    result = verify(data, scenes, route, rim, video.base)
    if result is None and missing_sky is not None:
        # Retain only motion candidates, never the upper-court images.
        missing_sky.extend(data)
    return result
