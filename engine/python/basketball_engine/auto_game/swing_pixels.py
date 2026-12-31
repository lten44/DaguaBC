"""Independent evidence of a diagonal ball turning at the rim.

An early net reaction, a motionless overlay and a second body in the outlet
are counterevidence. A stationary board is verified even in the frames that
are not counted as distinct exposures.
"""
from __future__ import annotations

from math import hypot
from statistics import median

import cv2
import numpy as np

from . import cords, net_pull, weave
from .depth import _heat
from .occlusion import _ridge


def _board(images, ref, grid, side):
    """Three fixed, separated controls outside the path. No frame-to-frame drift."""
    x, y, w = grid
    scores = []
    for a, b, shape, height in ((-2.2, -1., .8, 1.47), (-.95, -2.36, 1.2, .97),
                                (.72, -1.02, .78, .66)):
        l, r = sorted(round(x+side*w*s) for s in (a, a+shape))
        t, z = round(y+w*b), round(y+w*(b+height))
        if min(l, t) < 3 or z+3 > ref.shape[0] or r+3 > ref.shape[1]:
            return None
        pattern = cv2.cvtColor(ref[t:z, l:r], cv2.COLOR_BGR2GRAY)
        if pattern.std() < 14 or cv2.cornerMinEigenVal(pattern, 5).max() < .0005:
            return None
        worst = 1.
        for im in images.values():
            region = cv2.cvtColor(im[t-3:z+3, l-3:r+3], cv2.COLOR_BGR2GRAY)
            corr = cv2.matchTemplate(region, pattern, cv2.TM_CCOEFF_NORMED)
            if np.argmax(corr) != 24 or corr[3, 3] < .97:
                return None
            worst = min(worst, float(corr[3, 3]))
        scores.append([l, t, r, z, round(worst, 4)])
    return scores


def _connected(im, dx, dy, w, rails, roots, pair):
    """Follow real ridges down from the measured hang points onto the moving ball."""
    b, g, r = cv2.split(im.astype(np.float32))
    step = round(.05*w)
    warm = (r-b > 30) & (r-g > 12)
    broad, crossed = np.zeros_like(warm), np.zeros_like(warm)
    for axis in (0, 1):
        ridge = _ridge(g, step, axis)
        broad |= ridge > 6
        crossed |= (ridge > 8) & np.roll(warm, step, axis) & np.roll(warm, -step, axis)
    yy, xx = np.indices(g.shape)
    lip, rear = rails
    cord = (broad & (r-b < 60) & (g > 63) & (abs(dx) < .8) & (yy >= lip+2))
    reached = cord & (yy <= rear+round(.12*w)) & (
        np.minimum.reduce([abs(xx-i) for i in roots]) <= .047*w)
    # Allow a one-row break from antialiasing. Horizontal backboard edges
    # alone cannot connect the hanging thread to a much lower point.
    kernels = [np.ones((1, 1+4*j), np.uint8) for j in (1, 2)]
    for row in range(lip+2, min(len(g), lip+round(w))):
        for j, kernel in enumerate(kernels, 1):
            prev = reached[row-j].astype(np.uint8)
            reached[row] |= cord[row] & (cv2.dilate(prev[None, :], kernel)[0] > 0)
    active = reached & crossed & (g > 70)
    for p in pair:
        active &= np.hypot(dx-p.x, dy-p.y) < .20
    if active.sum() < .003*w*w or np.ptp(dy[active]) < .08:
        return None
    return [int(active.sum()), round(float(dx[active].mean()), 4), round(float(dy[active].mean()), 4)]


def _caps(im, refs, pair, dx, dy):
    """Reject a truncated or substituted upper/lower half immediately after the rim."""
    b, g, r = cv2.split(im.astype(np.float32))
    warm = (np.minimum(*(_heat(im, ref) for ref in refs)) > .37) & (r-b > 26) & (r-g > 9)
    for p in pair:
        u, v = (dx-p.x)/p.d, (dy-p.y)/p.d
        inner = np.hypot(u, v) < .42
        for half in (u < 0, u >= 0):
            for cap in (v < -.18, v > .18):
                area = inner & half & cap
                if not area.any() or warm[area].mean() < .75:
                    return False
    return True


def _contact(series, refs, pairs, grid, dx, dy, times, side):
    before, cross, entered = times
    w = grid[2]
    anchors = []
    for ref in refs:
        measured = cords.footprints(series, ref, dx, dy, w, times, {t: pairs[t][0] for t in times})
        if not measured:
            return None
        (_, a, b, p), (_, u, v, q), (_, c, d, r) = measured
        if (not -.64 < b < -.28 or abs(u) > .21 or not -.14 < v < .13
                or not .19 < d < .44 or min(v-b, d-v) < .19
                or not -.21 < side*(u-a) < 0 or not .17 < side*(c-u) < .40
                or q >= .68*min(p, r) or not .70 < p/r < 1.42
                or any(hypot(p.x-u, p.y-v) > .25*p.d for p in pairs[cross])):
            return None
        order = cords._thread(series, ref, grid, times, measured[1])
        if not order:
            return None
        anchors.append((order, measured))
    first, second = [q for q, _ in anchors]
    if (first["rails"] != second["rails"] or
            len(set(first["visible"]) & set(second["visible"])) < .075*w):
        return None
    roots = sorted(set(first["strands"]) & set(second["strands"]))
    if not roots:
        return None
    ticks = list(series)
    trace = []
    for t in ticks[ticks.index(cross):ticks.index(cross)+3]:
        if t > cross and not _caps(series[t], refs, pairs[t], dx, dy):
            return None
        linked = _connected(series[t], dx, dy, w, first["rails"], roots, pairs[t])
        if not linked or (trace and (side*(linked[1]-trace[-1][2]) < .09 or linked[2] <= trace[-1][3])):
            return None
        trace.append([t, *linked])
    return dict(rails=first["rails"], anchors=[s for s, _ in anchors], roots=roots, links=trace,
                contact=[[t, round(x, 4), round(y, 4), round(size, 4)]
                         for t, x, y, size in anchors[0][1]])


def verify(images, series, pairs, grid, cross, side, base):
    ticks = list(series)
    if cross not in ticks or cross not in pairs or not set(pairs) <= set(ticks):
        return None
    i = ticks.index(cross)
    if i < 3 or len(ticks)-i < 11 or not set(ticks[i-1:]) <= set(pairs):
        return None
    times = ticks[i-1:i+2]
    x, y, w = grid
    windows = [[t for t in ticks if lo <= (t-cross)*base <= hi]
               for lo, hi in ((-.65, -.39), (-.37, -.165), (.39, .65))]
    if min(map(len, windows)) < 5:
        return None
    refs = [np.median([series[t] for t in stamps], axis=0).astype(np.uint8) for stamps in windows]
    board = _board(images, refs[0], grid, side)
    if not board:
        return None
    yy, xx = np.indices(refs[0].shape[:2])
    dx, dy = (xx-x)/w, (yy-y)/w
    order = _contact(series, refs[:2], pairs, grid, dx, dy, times, side)
    clear = cords._clears(refs[0], refs[-1], dx, dy, w)
    if not order or not clear:
        return None
    disk_refs = [refs[0], refs[-1]]
    zone = (abs(dx) < 1.42) & (dy > -1.32) & (dy < 1.31)
    net = (abs(dx) < .28) & (dy > .47) & (dy < .80)
    diameter = median(p.d for pair in pairs.values() for p in pair)
    centers, mesh, lifted = [], [], []
    for t, im in series.items():
        if t <= cross and cv2.absdiff(im, refs[0]).max(axis=2)[net].mean() > 5:
            return None
        if t not in pairs or t == cross:
            guard = zone if t != cross else np.hypot(dx-order["contact"][1][1],
                                                     dy-order["contact"][1][2]) > .39
            heat = np.minimum(*(_heat(im, ref) for ref in disk_refs))
            if not weave._clear(im, disk_refs, heat, guard, w):
                return None
            if t != cross:
                continue
            center = order["contact"][1][1:3]
        else:
            center = net_pull._disk(im, disk_refs, dx, dy, w)
            if center is None or any(hypot(p.x-center[0], p.y-center[1]) > .16*p.d for p in pairs[t]):
                return None
        centers.append([t, *(round(a, 4) for a in center)])
        if t < cross:
            continue
        linked = [cords._on_ball(im, p, dx, dy, w, diameter) for p in pairs[t]]
        if None in linked:
            return None
        pull = net_pull._pull(im, refs[0], dx, dy, center, side)
        if not pull:
            return None
        mesh.append([t, *pull, round(min(linked), 5), round(max(linked), 5)])
        if pull[-1] >= .018*w*w:
            lifted.append(t)
    # Threads cross the ball during its reversal. The mouth must rise while
    # the ball pulls away and remain clear after the upper motion decays.
    if (min(row[5] for row in mesh[:4]) < .007 or any(row[6] > .003 for row in mesh[5:])
            or min(row[3] for row in mesh[2:]) < 5 or max(row[3] for row in mesh[:2]) >= 4
            or min(mesh[1][j]+mesh[2][j] for j in (1, 2)) < .004*w*w
            or mesh[3][2] <= .012*w*w or mesh[3][2] < 1.6*mesh[3][1]
            or len(lifted) < 3 or lifted[0] <= mesh[2][0] or (lifted[-1]-lifted[0])*base < .08
            or any(row[4] > .008*w*w for row in mesh[-3:])):
        return None
    return dict(order=order, references=windows, board=board, cleared=clear, side=side,
                centers=centers, mesh=mesh)
