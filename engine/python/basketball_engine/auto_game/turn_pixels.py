"""Pixel vetoes for a single ball reversing its vertical motion inside the mesh.

The rim is stationary. A second crossing in detector coordinates is never itself
evidence for a make. Require the two rails, foreground strands ON the ball,
displacement of the lower mouth and lift, release and return of the net.
"""
from __future__ import annotations

from math import hypot

import cv2
import numpy as np

from . import cords, net_pull, weave
from .depth import _heat
from .occlusion import _ridge


def _prior_rail(im, refs, order, w):
    """The rear rail must already be interrupted in the entry columns."""
    g = im[:, :, 1].astype(np.float32)
    profile = _ridge(-g, round(.05*w), 0)
    cols = order["columns"]
    for ref, (_, rear) in zip(refs, order["rails"]):
        background = _ridge(-ref[:, :, 1].astype(np.float32), round(.05*w), 0)
        covered = profile[rear-1:rear+2, cols].max(axis=0)
        lower = cv2.absdiff(im, ref)[rear+2:rear+7, cols].max(axis=2).mean(axis=0)
        if np.count_nonzero((covered < .52*background[rear, cols]) & (lower > 25)) < .075*w:
            return False
    return True


def _partial(im, refs, dx, dy, w, rails, gap):
    """At the iron the full disk cannot be seen. Test both sides independently."""
    front, rear = rails
    heat = np.minimum(*(_heat(im, ref) for ref in refs))
    b, g, r = cv2.split(im.astype(np.int16))
    mask = (heat > .37) & (r-b > 26) & (r-g > 9)
    area = w*w
    if not .075*area < mask.sum() < .19*area:
        return None
    u, v = dx[mask].mean(), dy[mask].mean()
    above, below = mask[:front-2].sum(), mask[rear+2:].sum()
    if (abs(u) > .20 or below < .03*area or
            (gap and (above > .003*area or below < .075*area or not .045 < v < .24)) or
            (not gap and (above < .018*area or not -.17 < v < .035))):
        return None
    if gap:
        # Netting may thin the visible disk. Two separate patches of the
        # right colour with a plausible common centroid are not one ball.
        cut = mask[rear+2:].astype(np.uint8)
        _, _, components, _ = cv2.connectedComponentsWithStats(cut)
        largest = components[1+np.argmax(components[1:, cv2.CC_STAT_AREA])]
        if (largest[cv2.CC_STAT_AREA] < .92*below or
                not .28*w < min(largest[2:4]) <= max(largest[2:4]) < .64*w or
                cv2.distanceTransform(cut, cv2.DIST_L2, 5).max() < .115*w):
            return None
    # A stripe cut out of a second ball must not bridge the detector gap.
    radius = np.hypot(dx-u, dy-v)
    if (mask[radius > .38].sum() > .002*area or
            not weave._clear(im, refs, heat, radius > .38, w)):
        return None
    return float(u), float(v)


def _strands(im, ref, dx, dy, w, center, side, pair):
    """Bright ridges between two warm flanks, and three regions outside the disk."""
    u, v = center
    radius = np.hypot(dx-u, dy-v)
    b, g, r = cv2.split(im.astype(np.float32))
    warm = (r-b > 35) & (r-g > 12)
    k = round(.06*w)
    over = np.zeros_like(warm)
    for axis in (0, 1):
        over |= ((_ridge(g, k, axis) > 12) & (g > 85) &
                 np.roll(warm, k, axis) & np.roll(warm, -k, axis))
    over &= radius < .205
    span = min(np.ptp(dx[over]), np.ptp(dy[over])) if over.any() else 0.
    k = round(.046*w)
    wire = np.maximum(_ridge(g, k, 0), _ridge(g, k, 1)) > 10
    mouth = wire & (abs(dx) < .32) & (dy > .40) & (dy < .86) & (r-b <= 38) & (g > 70)
    moved = wire & (g-ref[:, :, 1] > 16) & (radius > .32)
    shoulder = moved & (abs(dx) < .56) & (dy < .4) & (dy > -.14)
    raised = moved & (side*dx > .10) & (side*dx < .84) & (dy < -.27) & (dy > -.65)
    linked = [cords._on_ball(im, p, dx, dy, w, p.d) for p in pair]
    if None in linked:
        return None
    return [int(over.sum()), round(float(span), 4), int(mouth.sum()),
            int((shoulder & (side*dx < -.10)).sum()), int(raised.sum()),
            round(min(linked, default=0.), 5), round(max(linked, default=0.), 5)]


def _motion(trace, mesh, times, turn, side, w, base):
    """The lower mesh clears before the upward turn, then returns behind the ball."""
    prior, gap, entered = times
    stamps = list(trace)
    low = max((t for t in stamps if gap < t <= entered), key=lambda t: trace[t][1])
    peak = min((t for t in stamps if t >= entered), key=lambda t: trace[t][1])
    if (abs(peak-turn)*base > .085 or not .13 <= (peak-low)*base <= .32
            or (stamps[-1]-peak)*base < .22 or trace[stamps[0]][1] > -.94
            or trace[low][1]-trace[peak][1] < .16 or not .18 < trace[low][1] < .41
            or not -.08 < trace[peak][1] < .12 or side*trace[peak][0] < .44
            or side*(trace[peak][0]-trace[low][0]) < .18 or trace[stamps[-1]][1] < 1.30):
        return False
    for a, z in zip(stamps, stamps[1:]):
        sx = side*(trace[z][0]-trace[a][0])
        down = trace[z][1]-trace[a][1]
        if z <= low:
            if abs(sx) > .34 or not .065 < down < .45:
                return False
        elif z <= peak:
            if not -.055 < sx < .23 or not -.135 < down < .025:
                return False
        elif abs(sx) > .08 or not -.025 < down < .37:
            return False
    area = w*w
    baseline = np.median([v[2] for t, v in mesh.items() if t < prior])
    if (baseline < .014*area or any(v[2] < .77*baseline or v[4] > .002*area
                                   for t, v in mesh.items() if t <= gap)):
        return False
    bound = [t for t, v in mesh.items() if gap < t < peak and
             v[0] >= .010*area and v[1] >= .19 and v[5] >= .007]
    start = stamps.index(gap)+1
    if (mesh[prior][5] < .006 or mesh[stamps[start]][5] < .002 or len(bound) < 3
            or not set(stamps[start+1:start+4]) <= set(bound) or (bound[-1]-bound[0])*base < .055
            or any(mesh[t][0] >= .008*area or mesh[t][6] > .001 for t in stamps[-3:])):
        return False
    lifted = [t for t, v in mesh.items() if v[4] >= .009*area]
    if (len(lifted) < 3 or peak not in lifted or lifted[0] <= entered
            or (lifted[-1]-lifted[0])*base < .08 or lifted[-1] >= stamps[-2]
            or any(mesh[t][2] >= .64*baseline or mesh[t][3] < .003*area for t in lifted)
            or mesh[entered][3] < .007*area or mesh[entered][2] >= .68*baseline
            or min(mesh[t][2] for t in stamps[-2:]) < .56*baseline
            or max(mesh[t][4] for t in stamps[-3:]) > .003*area):
        return False
    return True


def verify(images, grid, pairs, times, turn, side, base):
    first, last = min(pairs), max(pairs)
    prior, gap, entered = times
    x, y, w = grid
    windows = [[t for t in images if .17 <= (prior-t)*base <= .52],
               [t for t in images if .09 <= (t-last)*base <= .38]]
    if min(map(len, windows)) < 5:
        return None
    refs = [np.median([images[t] for t in group], axis=0).astype(np.uint8) for group in windows]
    # The outgoing shoulder control in weave is the shorter, left one.
    # Orient by the signed crossing; never try both and keep the better score.
    oriented, anchor = images, grid
    if side > 0:
        oriented = {t: im[:, ::-1] for t, im in images.items()}
        anchor = refs[0].shape[1]-1-x, y, w
    background = np.median(list(oriented.values()), axis=0).astype(np.uint8)
    lock = weave._locked(oriented, background, anchor, first)
    order = net_pull._orders(images, refs, grid, times)
    if not lock or not order or not _prior_rail(images[prior], refs, order, w):
        return None
    yy, xx = np.indices(refs[0].shape[:2])
    dx, dy = (xx-x)/w, (yy-y)/w
    quiet = (abs(dx) < .40) & (dy > .15) & (dy < .85)
    guard = (abs(dx) < 1.32) & (dy > -.90) & (dy < .99)
    trace, mesh = {}, {}
    for t, im in images.items():
        if t < prior and cv2.absdiff(im, refs[0]).max(axis=2)[quiet].mean() > 6:
            return None
        if not first <= t <= last:
            heat = np.minimum(*(_heat(im, ref) for ref in refs))
            if not weave._clear(im, refs, heat, guard, w):
                return None
            continue
        # Inspect the entire play above the hands. Extend the protected region
        # downwards when the ball departs. Never choose the crop by its colour.
        high = (t-turn)*base < .17
        region = slice(None, round(y+w*(1.42 if high else 1.77)))
        args = im[region], [r[region] for r in refs], dx[region], dy[region], w
        if t in (prior, gap):
            center = _partial(*args, order["rails"][0], t == gap)
        else:
            center = net_pull._disk(*args)
        if center is None or t not in pairs or any(
                hypot(p.x-center[0], p.y-center[1]) > .20*p.d for p in pairs[t]):
            return None
        # Include the lower guard even while the primary search stays above
        # hands. A thick independent warm disk there vetoes exclusivity.
        b, g, r = cv2.split(im.astype(np.int16))
        guard_heat = np.minimum(*(_heat(im, ref) for ref in refs))
        free = (dy > 1.20) & (np.hypot(dx-center[0], dy-center[1]) > .37)
        rival = free & (guard_heat > .32) & (r-b > 24) & (r-g > 9)
        if cv2.distanceTransform(rival.astype(np.uint8), cv2.DIST_L2, 5).max() >= .12*w:
            return None
        trace[t] = center
        mesh[t] = _strands(im, refs[0], dx, dy, w, center, side, pairs[t])
        if mesh[t] is None:
            return None
    if list(trace) != list(pairs) or not _motion(trace, mesh, times, turn, side, w, base):
        return None
    return dict(order=order, lock=lock, references=windows, turn=turn, side=side,
                centers=[[t, round(a, 4), round(b, 4)] for t, (a, b) in trace.items()],
                strands=[[t, *v] for t, v in mesh.items()])
