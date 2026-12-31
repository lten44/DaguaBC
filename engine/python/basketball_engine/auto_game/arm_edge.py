"""Locate an overlapping upper body without borrowing the foreground track.

A narrow visible sleeve can survive the loss of a person box. Verify its
moving edge, separation from both challengers and the same local texture
through the release. These measurements never enter the identity gallery.
"""
from __future__ import annotations

from math import hypot
from statistics import median

import cv2
import numpy as np

from . import reach, uncover
from .vision import Box


def _unique(span, tracks, sign):
    if not uncover._same(span, tracks, sign):
        return False
    for t, person in span.items():
        row = tracks.at[sign*t]
        key = next(k for k, q in row.items() if q is person)
        if (sign*t, key) in tracks.ambiguous:
            # The reason for the extra pixel check is that clothing itself
            # is hidden. Never waive a track conflict or a merged body.
            if (person.occlusion <= .58 or
                    any(person is not q and person.box.iou(q.box) > .55 for q in row.values())):
                return False
    return True


def _three(obs, tracks, strict, reverse, w, balls):
    t = balls[2].pts
    d = w.size
    x, y = w.crop[:2]
    index = w.stamps.index(t)
    lead = w.stamps[index-6:index+1]
    rows = tracks.at.get(t, {})
    actors = []
    for key, person in rows.items():
        path = tracks.traces[key].points
        if not all(k in path and path[k].box.conf >= .38 for k in lead):
            continue
        span = {k: path[k] for k in lead}
        if _unique(span, tracks, 1) and _unique(span, strict, 1) and _unique(span, reverse, -1):
            actors.append({k: p.box for k, p in span.items()})
    selected = []
    for p in balls[1:3]:
        high = [q.box for q in obs[p.pts].people if q.box.conf >= .16
                and abs(q.box.x-x-p.x) < 2.6*d and q.box.t < y+p.y+.48*d]
        if len(high) != 1:
            return None
        b = high[0]
        if (not b.l < x+p.x < b.r or abs(b.t-y-p.y) > .85*d or not 6*d < b.h < 13*d
                or not 1.4*d < b.w < 4*d or b.conf < .40):
            return None
        selected.append(b)
    raised = [s for s in actors if all(s[p.pts] is b for p, b in zip(balls[1:3], selected))]
    if len(raised) != 1:
        return None
    owner, = raised
    # One lower body overlaps the upper body, another is reaching from outside.
    others = [s for s in actors if s is not owner and abs(s[t].x-owner[t].x) < 3*d]
    if len(others) != 2:
        return None
    front, guard = sorted(others, key=lambda s: abs(s[t].x-x-balls[2].x))
    side = 1 if guard[t].x > owner[t].x else -1
    for k in lead:
        a, f, g = owner[k], front[k], guard[k]
        if (not .7*d < side*(a.x-f.x) < 2.35*d or not 1.2*d < side*(g.x-a.x) < 3.2*d
                or min(f.conf, g.conf) < .47 or min(a.h, f.h, g.h) < 6.3*d):
            return None
    if (max(abs(owner[b].x-owner[a].x) for a, b in zip(lead, lead[1:])) > .65*d
            or min(front[t].t, guard[t].t)-owner[t].t < 1.25*d):
        return None
    # A fourth person seen on just the lift can contest the arm even if
    # that detection is too short to form its own continuous trajectory.
    for p in balls[:3]:
        t = p.pts
        for q in obs[t].people:
            b = q.box
            if any(b is s[t] for s in (owner, front, guard)):
                continue
            if (b.l-.53*d < x+p.x < b.r+.53*d and b.t < y+p.y+3.5*d
                    and b.b > y+p.y+.38*d):
                return None
    return owner, front, guard, side


def _edge(im, u, v, d, side, shirt):
    """An exposed fabric boundary against a uniform background, no interpolation."""
    radius = round(1.06*d)
    columns = round(u)+np.arange(-radius, radius+1)*side
    top, bottom = round(v-.13*d), round(v+.16*d)
    if min(top, columns.min()) < 0 or bottom > len(im) or columns.max() >= im.shape[1]:
        return None
    strip = im[top:bottom, columns].astype(float)
    run = (np.linalg.norm(strip-shirt, axis=2) < 15).mean(axis=0) >= .58
    cuts = np.flatnonzero(np.diff(np.pad(run.astype(np.int8), (1, 1))))
    choices = []
    for i, j in zip(cuts[::2], cuts[1::2]):
        n = round(.38*d)
        if j-i < .29*d or j+n >= len(columns):
            continue
        outer = np.median(strip[:, j+round(.15*d):j+n], axis=0)
        color = np.median(outer, axis=0)
        if np.linalg.norm(color-shirt) > 54 and np.linalg.norm(outer-color, axis=1).max() < 18:
            choices.append((int(columns[j]), color))
    return choices[0] if len(choices) == 1 else None


def _bridge(im, anchor, end, wall, d, side, first):
    """The segment above the garment joins it without a gap or a side branch."""
    u, v = anchor
    x, y = end
    radius = round(.19*d)
    rows = np.arange(round(v if first else v-.15*d), y+1)
    if (not .6*d <= len(rows) <= 2*d or not -.16*d < side*(x-u) < .78*d
            or min(rows[0], min(u, x)-1.55*d) < 0 or y >= len(im)
            or max(u, x)+1.55*d >= im.shape[1]):
        return False
    centers = np.linspace(u, x-side*.34*d, len(rows)).round().astype(int)
    panel = im[rows[:, None], centers[:, None]+np.arange(-radius, radius+1)].astype(float)
    delta = np.linalg.norm(panel-wall, axis=2)
    if (np.sum(delta > 25, axis=1).min() < .20*d
            or np.max(np.abs(np.diff(panel.mean(axis=1), axis=0))) > 43):
        return False
    if not first:
        for sign in (-1, 1):
            cols = round(u)+sign*np.arange(round(.24*d), round(.97*d))
            gap = im[round(v-.28*d):round(v+.06*d), cols].astype(float)
            if np.min((np.linalg.norm(gap-wall, axis=2) < 24).sum(axis=1)) < .16*d:
                return False
            lower = im[round(v+.06*d):round(v+.46*d), cols].astype(float)
            separated = (np.linalg.norm(lower-wall, axis=2) < 24) | (lower.max(axis=2) < 45)
            if separated.sum(axis=1).min() < .18*d:
                return False
    return True


def _inside(gray, positions, displacement, size):
    # A matched outline can conceal a wholesale change inside it. Require
    # the interior texture to survive *each* step within the measured motion.
    detail = [g-cv2.GaussianBlur(g, (11, 11), 2.5) for g in (p.astype(np.float32) for p in gray)]
    dx, dy = np.round(displacement*size/(len(gray)-1)).astype(int)
    margin = round(.20*size)
    for a, b, (x, y) in zip(detail, detail[1:], positions):
        l, r = round(x-.40*size), round(x+.40*size)
        t, u = round(y+.12*size), round(y+1.10*size)
        if (min(l, t, l+dx-margin, t+dy-margin) < 0 or max(r, r+dx+margin) > a.shape[1]
                or max(u, u+dy+margin) > a.shape[0]):
            return False
        patch = a[t:u, l:r]
        region = b[t+dy-margin:u+dy+margin, l+dx-margin:r+dx+margin]
        if patch.std() < 2. or cv2.matchTemplate(region, patch, cv2.TM_CCORR_NORMED).max() < .25:
            return False
    return True


def _motion(images, anchors, front, left, side, d):
    """Keep the same points across the entire lift, in both time directions."""
    stamps = list(anchors)
    gray = [cv2.cvtColor(images[t], cv2.COLOR_BGR2GRAY) for t in stamps]
    if side < 0:
        # Use the same side when selecting texture near the occlusion edge.
        gray = [cv2.flip(g, 1) for g in gray]
    motion = []
    for positions in (list(anchors.values()), [(front[t].x-left-side*.33*d, y)
                                               for t, (_, y) in anchors.items()]):
        if side < 0:
            positions = [(gray[0].shape[1]-1-u, v) for u, v in positions]
        a = reach._flow(gray, positions, d)
        b = reach._flow(gray[::-1], positions[::-1], d)
        if (a is None or b is None or np.linalg.norm(a+b) > .14
                or not _inside(gray, positions, a, d) or not _inside(gray[::-1], positions[::-1], b, d)):
            return None
        motion.append(a*np.array([side, 1]))
    a, b = motion
    if (not .20 < a[1] < .98 or not -.92 < b[1] < -.13 or not .24 < -side*a[0] < .97
            or np.linalg.norm(a-b) < .57):
        return None
    return [[round(float(u), 4) for u in step] for step in motion]


def locate(w, images, obs, tracking, balls, arms):
    chosen = _three(obs, *tracking, w, balls)
    if not chosen:
        return None
    owner, front, guard, side = chosen
    d = w.size
    x, y = w.crop[:2]
    early, _, last, away = balls[:4]
    anchors = {early.pts: (early.x, early.y+.69*early.d)}
    anchors.update({p.pts: arms[p.pts].junction for p in balls[1:4]})
    if (away.pts not in tracking[0].at or any(q.box.t < y+anchors[away.pts][1]-.66*d
            and abs(q.box.x-x-away.x) < 2*d for q in obs[away.pts].people)):
        return None
    later = [s.points[away.pts].box for s in tracking[0].traces
             if s.points.get(last.pts) and s.points[last.pts].box is front[last.pts]
             and away.pts in s.points]
    if len(later) != 1 or later[0].conf < .5:
        return None
    motion = _motion(images, anchors, {**front, away.pts: later[0]}, x, side, d)
    if not motion:
        return None
    colors = []
    for p in balls[1:3]:
        u, v = anchors[p.pts]
        patch = images[p.pts][round(v+.85*d):round(v+1.05*d), round(u-.14*d):round(u+.14*d)]
        if not patch.size:
            return None
        colors.append(np.median(patch, axis=(0, 1)))
    if np.linalg.norm(colors[0]-colors[1]) > 16:
        return None
    shirt = np.mean(colors, axis=0)
    level = round(median(anchors[p.pts][1] for p in balls[1:3])+1.15*d)
    edges, backgrounds = {}, []
    for t in [*owner, away.pts]:
        center = owner[t].x-x if t in owner else anchors[t][0]+side*.36*d
        edge = _edge(images[t], center, level, d, side, shirt)
        if not edge:
            return None
        col, wall = edge
        if t in anchors and not _bridge(images[t], anchors[t], (col, level), wall, d, side, t == early.pts):
            return None
        edges[t] = col
        backgrounds.append(wall)
    dist = -side*np.diff(list(edges.values()))/d
    if (np.ptp(backgrounds, axis=0).max() > 19 or np.min(dist) < .045 or np.max(dist) > .51
            or sum(dist) < 1.1 or abs((edges[away.pts]-edges[early.pts])/d-motion[0][0]) > .19):
        return None
    # A marker on the measured upper body only. A whole-body box here
    # would also include the player in front.
    u, v = anchors[last.pts]
    release = Box(x+u-.23*d, y+v-.09*d, x+u+.23*d, y+level)
    proof = dict(edge=[[t, col+x, level+y] for t, col in edges.items()], motion=motion,
                 owners=[[t, owner[t].rounded(), front[t].rounded(), guard[t].rounded()] for t in owner],
                 junctions=[[t, round(u+x, 2), round(v+y, 2)] for t, (u, v) in anchors.items()])
    return release, proof
