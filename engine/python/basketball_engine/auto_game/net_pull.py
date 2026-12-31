"""Verify the order of rim, ball and moving mesh during an upward net deflection.

Only source exposures, on a fixed grid. Pixel centres are diagnostics, never
synthetic detector observations. A coherent change of ball direction by itself
could also be a bounce off the backboard.
"""
from __future__ import annotations

from math import hypot

import cv2
import numpy as np

from . import weave
from .depth import _heat
from .occlusion import _ridge


def _orders(series, refs, grid, times):
    """Change from above to below while the near iron stays and the far iron disappears."""
    x, _, w = grid
    previous, cross, entered = times
    rails = [weave._rails(ref, grid) for ref in refs]
    if not all(rails) or any(abs(a-b) > 1 for a, b in zip(rails[0][:2], rails[1][:2])):
        return None
    front, back = rails[0][:2]
    k = round(.05*w)
    col = (np.arange(refs[0].shape[1])-x)/w
    before, middle, after = [series[t] for t in times]
    green = middle[:, :, 1].astype(np.float32)
    profile = _ridge(-green, k, 0)
    visible = np.max(profile[front-1:front+3], axis=0) > 8
    covered = np.max(profile[back-1:back+2], axis=0)
    leading = np.ones(len(col), bool)
    kept = leading.copy()
    occluded = leading.copy()
    released = leading.copy()
    for ref, (lip, rear, ridge, clear) in zip(refs, rails):
        diff = cv2.absdiff(middle, ref).max(axis=2)
        front_error = diff[lip-1:lip+1].mean(axis=0)
        kept &= front_error < 23
        upper = cv2.absdiff(before, ref)[lip-6:lip-3].max(axis=2).mean(axis=0)
        leading &= (upper > 32) & (diff[lip-6:lip-3].mean(axis=0) < 16)
        occluded &= clear & (covered < .52*ridge) & (diff[rear+2:rear+7].mean(axis=0) > 25)
        trailing = _ridge(-after[:, :, 1].astype(np.float32), k, 0)[rear-1:rear+3].max(axis=0)
        released &= trailing > .55*ridge
    columns = visible & kept & occluded & leading & released
    runs = np.flatnonzero(visible & (abs(col) <= .44))
    intact = [p for p in np.split(runs, 1+np.flatnonzero(np.diff(runs) != 1))
              if len(p) >= .58*w and col[p[0]] < -.27 and col[p[-1]] > .27 and
              np.count_nonzero(kept[p] & (abs(col[p]) > .26)) >= .10*w and columns[p].sum() >= .105*w]
    if not intact:
        return None
    zone = slice(front+2, back+round(.21*w))
    shared = np.logical_and.reduce([_ridge(im[:, :, 1].astype(np.float32), k, 1)[zone] >= 9
                                    for im in (refs[0], before, middle)])
    wires = [int(j) for j in np.flatnonzero(shared.sum(axis=0) >= .061*w)
             if abs(col[j]) < .32 and np.ptp(np.flatnonzero(shared[:, j])) >= .12*w and
             np.any(np.convolve(shared[:, j], np.ones(k), mode="valid") == k) and
             columns[max(0, j-2*k):j+2*k+1].sum() >= 2]
    # Two undisturbed vertical strands must bracket the changing material.
    if (not wires or min(wires) >= np.flatnonzero(columns)[0] or
            max(wires) <= np.flatnonzero(columns)[-1]):
        return None
    return dict(pts=cross, adjacent=[previous, entered], rails=[list(a[:2]) for a in rails],
                columns=np.flatnonzero(columns).tolist(), strands=wires)


def _disk(image, refs, dx, dy, w):
    """Locate the thick orange core before looking at any detector positions."""
    b, g, r = cv2.split(image.astype(np.int16))
    heat = np.minimum(*(_heat(image, ref) for ref in refs))
    warm = (heat > .37) & (r-b > 26) & (r-g > 9)
    distance = cv2.distanceTransform(warm.astype(np.uint8), cv2.DIST_L2, 5)
    solid = distance > .042*w
    if solid.sum() < .075*w*w or distance.max() < .12*w:
        return None
    u, v = dx[solid].mean(), dy[solid].mean()
    ball = warm & (np.hypot(dx-u, dy-v) < .36)
    if not .14*w*w <= ball.sum() <= .30*w*w:
        return None
    x, y = float(dx[ball].mean()), float(dy[ball].mean())
    radius = np.hypot(dx-x, dy-y)
    outside = radius > .36
    change = np.minimum(*(cv2.absdiff(image, ref).max(axis=2) for ref in refs))
    foreign = cv2.distanceTransform(((change > 18) & outside).astype(np.uint8), cv2.DIST_L2, 5)
    if (solid[outside].sum() > .006*w*w or foreign.max() >= .08*w
            or not .15 <= np.sqrt(np.mean(radius[ball]**2)) <= .24):
        return None
    return x, y


def _pull(image, ref, dx, dy, center, sign):
    """Use only material clearly outside the imaged ball."""
    diff = image[:, :, 1].astype(np.int16) - ref[:, :, 1]
    free = np.hypot(dx-center[0], dy-center[1]) > .36
    sides = free & (dy > -.19) & (dy < .14) & (abs(dx) > .12) & (abs(dx) < .60)
    bottom = free & (dy > .38) & (dy < .86) & (abs(dx) < .28)
    raised = free & (dy > -.63) & (dy < -.26) & (sign*dx > .06) & (sign*dx < .70)
    if not bottom.any():
        return None
    return [int((sides & (sign*dx < 0) & (diff > 27)).sum()),
            int((sides & (sign*dx > 0) & (diff > 27)).sum()),
            round(float(np.abs(diff[bottom]).mean()), 2), int((raised & (diff > 13)).sum())]


def _sequence(trace, pull, times, turn, sign, w, base):
    before, cross, entered = times
    stamps = list(trace)
    peak = min((t for t in stamps if t > entered), key=lambda t: trace[t][1], default=None)
    if (peak is None or abs(peak-turn)*base > .05 or not .11 <= (peak-entered)*base <= .32
            or stamps.index(peak) < stamps.index(entered)+3 or len(stamps)-stamps.index(peak) < 7):
        return False
    start, last = stamps[0], stamps[-1]
    # A unique disk approaches from above, drops beneath the iron, is dragged
    # back up and out to one side, and continues falling clear of the net.
    if (trace[start][1] > -.90 or trace[before][1] > -.19 or abs(trace[before][0]) > .31
            or abs(trace[cross][0]) > .17 or not -.09 < trace[cross][1] < .135
            or not .20 < trace[entered][1] < .42 or abs(trace[entered][0]) > .23
            or not 0 <= trace[peak][1] <= .17
            or trace[entered][1]-trace[peak][1] < .16
            or sign*(trace[peak][0]-trace[entered][0]) < .22
            or trace[last][1] < 1.35 or sign*trace[last][0] < .61):
        return False
    for a, b in zip(stamps, stamps[1:]):
        side = sign*(trace[b][0]-trace[a][0])
        down = trace[b][1]-trace[a][1]
        if not .023 <= (b-a)*base <= .085:
            return False
        if b <= entered:
            if abs(side) >= .33 or not .11 < down < .56:
                return False
        elif (not .003 < side < .16 or (b <= peak and not -.13 < down < .015)
              or (b > peak and not .008 < down < .39)):
            return False
    # Quiet before, immediate pull on BOTH sides, then lift above the
    # exit-side rim and relaxation while the disk keeps moving away.
    area = w*w
    if (any(v[0]+v[1] > .006*area or v[2] > 4.5 for t, v in pull.items() if t < entered)
            or min(pull[entered][:2]) < .006*area or pull[entered][2] < 5.
            or any(v[0] < .007*area or v[2] < 5. for t, v in pull.items() if entered <= t <= peak)):
        return False
    lifted = [t for t, v in pull.items() if v[3] > .018*area]
    if (len(lifted) < 3 or peak not in lifted or lifted[0] <= entered or
            (lifted[-1]-lifted[0])*base < .06 or
            any(pull[t][3] > .008*area for t in stamps[-3:])):
        return False
    return True


def verify(series, grid, joined, times, turn, sign, base):
    """Audit every distinct exposure, including a single gap at the iron."""
    start, end = min(joined), max(joined)
    _, cross, _ = times
    x, y, w = grid
    control = [[t for t in series if .17 <= (cross-t)*base <= .52],
               [t for t in series if .09 <= (t-end)*base <= .38]]
    if min(map(len, control)) < 5:
        return None
    refs = [np.median([series[t] for t in pts], axis=0).astype(np.uint8) for pts in control]
    background = np.median(list(series.values()), axis=0).astype(np.uint8)
    lock = weave._locked(series, background, grid, start)
    if not lock:
        return None
    order = _orders(series, refs, grid, times)
    if not order:
        return None
    yy, xx = np.indices(background.shape[:2])
    dx, dy = (xx-x)/w, (yy-y)/w
    net = (abs(dx) < .40) & (dy > .15) & (dy < .85)
    zone = (abs(dx) < .98) & (dy > -.73) & (dy < 1.)
    trace, pull = {}, {}
    for t, image in series.items():
        if not start <= t <= end:
            if t < start and cv2.absdiff(image, refs[0]).max(axis=2)[net].mean() > 6:
                return None
            heat = np.minimum(*(_heat(image, ref) for ref in refs))
            if not weave._clear(image, refs, heat, zone, w):
                return None
            continue
        center = _disk(image, refs, dx, dy, w)
        if center is None or t not in joined or any(
                hypot(p.x-center[0], p.y-center[1]) > .20*p.d for p in joined[t]):
            return None
        trace[t] = center
        pull[t] = _pull(image, refs[0], dx, dy, center, sign)
        if pull[t] is None:
            return None
    if list(joined) != list(trace) or not _sequence(trace, pull, times, turn, sign, w, base):
        return None
    return dict(order=order, references=control, lock=lock,
                centers=[[t, round(a, 4), round(b, 4)] for t, (a, b) in trace.items()],
                mesh=[[t, *row] for t, row in pull.items()])
