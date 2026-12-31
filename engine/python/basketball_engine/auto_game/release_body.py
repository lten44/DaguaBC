"""Recheck a brief duplicate-body warning AFTER an otherwise unambiguous release.

No track is repaired here. Three independent associations must already have
picked the same measured rectangle at every exposure, including disputed ones.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil

import cv2
import numpy as np

from .vision import Box


@dataclass
class Passage:
    start: int
    stop: int
    disputed: frozenset[int]
    common: frozenset[int]
    tape: dict = field(default_factory=dict)

    def add(self, pts, image, body, detected):
        if self.start <= pts <= self.stop:
            self.tape[pts] = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), body, detected

    def verify(self, base):
        required = self.common | self.disputed
        if sorted(self.tape) != sorted(t for t in required if self.start <= t <= self.stop):
            return None
        anchors = []
        mask_out = {}
        for t, (_, body, found) in self.tape.items():
            if found is None:
                return None
            options = [b for b in found if b.conf >= .55 and b.iou(body) >= .70]
            if len(options) != 1:
                return None
            near = [b for b in found if b is not options[0] and b.conf >= .25 and b.iou(body) > .04]
            if any(b.h >= .52*body.h for b in near):
                return None
            # Even a smaller body must not lend its corners to the shooter.
            mask_out[t] = near
            anchors.append(dict(pts=t, box=options[0].rounded(), iou=round(body.iou(options[0]), 3)))
        flow = follow(self.tape, mask_out, base)
        if flow:
            return dict(excluded=sorted(self.disputed), original_boxes=anchors, **flow)


def propose(tracks, strict, reverse, p, guard, base):
    """Only a warning caused by overlap between the lift and separation is eligible."""
    if (not guard or guard.pts != p.pts or guard.ball != p.ball or p.score < .95 or guard.score < .95
            or len(p.held) < 5 or len(p.depart) < 3):
        return None
    t = p.pts
    trace = tracks.traces[p.key].points
    second = strict.traces[guard.key].points
    key = next((k for k, b in reverse.at[-t].items() if b is trace[t]), None)
    if key is None:
        return None
    back = reverse.traces[key].points
    held = set(p.held) & set(guard.held)
    away = set(p.depart) & set(guard.depart)
    if (len(held) < 5 or len(away) < 3 or max(held) >= t or min(away) <= t
            or (t-max(held))*base > .05 or (max(away)-t)*base > .42):
        return None
    common, disputed = set(), set()
    stamps = sorted(u for u in tracks.at if min(held) <= u <= max(away))
    if not (held | away | {t}) <= set(stamps):
        return None
    for prev, u in zip([stamps[0], *stamps], stamps):
        actor = trace.get(u)
        if (not actor or actor is not second.get(u) or actor is not back.get(-u)
                or (u-prev)*base > .05 or actor.box.conf < .55):
            return None
        if ((u, p.key) in tracks.ambiguous or (u, guard.key) in strict.ambiguous or
                (-u, key) in reverse.ambiguous):
            if not (t < u < min(away) and (u-t)*base <= .16 and actor.occlusion > .58):
                return None
            disputed.add(u)
        else:
            common.add(u)
    end = [u for u in away if (u-t)*base <= .25 and trace[u].occlusion <= .155 and trace[u].look is not None]
    if (not 1 <= len(disputed) <= 2 or not end or (min(end)-max(disputed))*base < .05
            or any(trace[u].occlusion > .155 or trace[u].look is None for u in held | {t})):
        return None
    return Passage(max(held), min(end), frozenset(disputed), frozenset(common))


def follow(tape, masks, base):
    """Keep only original pre-release points that return on every reverse step."""
    times = sorted(tape)
    if (len(times) < 5 or not .12 <= (times[-1]-times[0])*base <= .31
            or any((b-a)*base > .05 for a, b in zip(times, times[1:]))):
        return None
    prev, box, _ = tape[times[0]]
    mask = np.zeros(prev.shape, dtype=np.uint8)
    if (box.h < 90 or box.w < 32 or box.l < 0 or box.t < 0
            or box.r >= prev.shape[1] or box.b >= prev.shape[0]):
        return None
    mask[round(box.t+.39*box.h):round(box.t+.73*box.h),
         round(box.x-.26*box.w):round(box.x+.26*box.w)] = 255
    for other in masks[times[0]]:
        cv2.rectangle(mask, (round(other.l)-4, round(other.t)-4),
                      (round(other.r)+4, round(other.b)+4), 0, -1)
    pts = cv2.goodFeaturesToTrack(prev, 48, .012, max(3, .065*box.w), mask=mask, blockSize=5)
    if pts is None or len(pts) < 10:
        return None
    count = len(pts)
    seeds = pts[:, 0].copy()
    path = []
    params = dict(winSize=(15, 15), maxLevel=2,
                  criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, .02))
    for t in times[1:]:
        im, b, _ = tape[t]
        if im.shape != prev.shape:
            return None
        q, status, residual = cv2.calcOpticalFlowPyrLK(prev, im, pts, None, **params)
        back, ok, _ = cv2.calcOpticalFlowPyrLK(im, prev, q, None, **params)
        valid = ((status[:, 0] > 0) & (ok[:, 0] > 0) & (residual[:, 0] < 14)
                 & (np.linalg.norm(back-pts, axis=2)[:, 0] < 1.))
        x, y = q[:, 0].T
        valid &= (abs(x-b.x) < .4*b.w) & (y > b.t+.22*b.h) & (y < b.t+.82*b.h)
        for other in masks[t]:
            valid &= (x < other.l-4) | (x > other.r+4) | (y < other.t-4) | (y > other.b+4)
        if not valid.any():
            return None
        valid &= np.linalg.norm(q-pts-np.median((q-pts)[valid], axis=0), axis=2)[:, 0] < .075*b.w
        pts, seeds, prev = q[valid], seeds[valid], im
        high = seeds[:, 1] < box.t+.54*box.h
        low = seeds[:, 1] > box.t+.62*box.h
        if (len(pts) < max(8, ceil(count*.4)) or min(high.sum(), low.sum()) < 3
                or np.ptp(seeds[:, 0]) < .23*box.w or np.ptp(seeds[:, 1]) < .19*box.h):
            return None
        a, b = (np.median(pts[part, 0]-seeds[part], axis=0) for part in (high, low))
        if np.linalg.norm(a-b) > .05*box.h:
            return None
        path.append((float(a[1]), float(b[1])))
    # A static wall or an unmoving foreground shirt cannot certify a jump.
    if any(min(v) > -.035*box.h or v[-1]-min(v) < .01*box.h for v in zip(*path)):
        return None
    return dict(seeds=count, retained=len(pts), upper=int(high.sum()), lower=int(low.sum()))
