"""Independent pixel vetoes for a stationary rim during a lateral net release.

All measurements are on observed source exposures. The registration controls
exclude the centre of the hoop, and the foreground search does not use boxes.
"""
from __future__ import annotations

from math import hypot

import cv2
import numpy as np

from .depth import _heat
from .occlusion import _ridge


def _locked(images, reference, grid, first):
    """Accept only a stationary two-sided board with measurable corners."""
    x, y, w = grid
    ref = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    probes = []
    for a, b, c, d in ((-1.42, -.65, -.65, .13), (.79, -.63, 1.40, .30), (-.37, -.27, .35, -.02)):
        i, j, r, s = round(x+a*w), round(y+b*w), round(x+c*w), round(y+d*w)
        if min(i, j) < 3 or r+3 > ref.shape[1] or s+3 > ref.shape[0]:
            return None
        tile = ref[j:s, i:r]
        if tile.std() < 12 or (len(probes) < 2 and cv2.cornerMinEigenVal(tile, 5).max() < .0004):
            return None
        probes.append((tile, np.s_[j-3:s+3, i-3:r+3]))
    worst, shift = 1., 0.
    for t, image in images.items():
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        shoulders = 0
        for index, (tile, region) in enumerate(probes):
            if index == 2 and t >= first:
                break
            score = cv2.matchTemplate(gray[region], tile, cv2.TM_CCOEFF_NORMED)
            quality = float(score[3, 3])
            if quality < .92 or np.argmax(score) != 24:
                if t < first and index < 2:
                    continue
                return None
            if index == 2:
                continue
            shoulders += 1
            worst = min(worst, quality)
            for axis in (score[3, :], score[:, 3]):
                left, mid, right = map(float, axis[2:5])
                if 2*mid-left-right < .002:
                    return None
                shift = max(shift, .5*abs(right-left)/(2*mid-left-right))
        # An incoming ball may cover one shoulder before the approach,
        # when the centre of the rim itself must still be measurable.
        if not shoulders:
            return None
    return dict(correlation=round(worst, 4), shift_px=round(shift, 3))


def _rails(ref, grid):
    x, y, w = grid
    b, g, r = cv2.split(ref.astype(np.float32))
    k = round(.046*w)
    contrast = _ridge(-g, k, 0)
    xx = (np.arange(g.shape[1])-x)/w
    yy = (np.arange(g.shape[0])-y)/w
    strength = contrast[:, abs(xx) < .24].mean(axis=1)
    front = int(np.argmax(strength*((yy > -.30) & (yy < -.09))))
    rear = int(np.argmax(strength*((yy >= -.09) & (yy < .05))))
    if not .08*w <= rear-front <= .16*w:
        return None
    clear = ((abs(xx) < .33) & (contrast[front] > 11) & (contrast[rear] > 14) &
             (r[front]-b[front] > 18) & (r[rear]-b[rear] > 18))
    if clear.sum() < .20*w:
        return None
    return front, rear, contrast[rear], clear


def _between(image, refs, rails, grid):
    """Look for a visible lip and lost rear rail in the same columns.

    Also require the original vertical strand to remain visible *over* the
    changed material. A seam on the ball alone cannot supply that evidence.
    """
    x, _, w = grid
    g = image[:, :, 1].astype(np.float32)
    shade = _ridge(-g, round(.046*w), 0)
    columns = np.ones(len(g[0]), dtype=bool)
    lip = columns.copy()
    stationary = columns.copy()
    for ref, (front, rear, background, clear) in zip(refs, rails):
        diff = cv2.absdiff(image, ref)
        above = diff[front-7:front-3, :, 0].mean(axis=0)
        below = diff[rear+3:rear+6, :, 1].mean(axis=0)
        across = diff[rear-1:rear+2, :, 2].mean(axis=0)
        profile = shade[front-1:front+2].max(axis=0)
        kept = profile >= 6
        # No isolated seam. Demand a continuous dark rail all the way
        # to an unchanged part of the same front edge on the flank.
        lip &= np.convolve(profile, [1., 1., 1.], mode="same") >= 18
        stationary &= diff[front-1:front+2].mean(axis=(0, 2)) < 10
        hidden = shade[rear-1:rear+2].max(axis=0) < background/3
        columns &= clear & (above > 24) & (below > 26) & (across > 7) & kept & hidden
    if columns.sum() < .065*w:
        return None
    k = round(.06*w)
    change = np.minimum(*(cv2.absdiff(image, ref).max(axis=2) for ref in refs))
    flanks = np.minimum(np.roll(change, k, 1), np.roll(change, -k, 1))
    ridges = (_ridge(refs[0][:, :, 1].astype(np.float32), k, 1) >= 12) & (_ridge(g, k, 1) >= 10)
    front, rear = rails[0][:2]
    active = (ridges & (flanks >= 15))[front+2:rear+round(.19*w)]
    strands = {}
    for i in np.flatnonzero(active.sum(axis=0) >= .08*w):
        if (abs(i-x) <= .28*w and np.ptp(np.flatnonzero(active[:, i])) >= .14*w and
                columns[max(0, i-k*2):i+k*2+1].sum() >= 2):
            strands[int(i)] = active[:, i]
    return (np.flatnonzero(columns), strands, lip, stationary) if strands else None


def _connected(a, b, grid):
    x, _, w = grid
    common = set(a[0]) & set(b[0])
    lip = np.flatnonzero(a[2] & b[2])
    if len(common) < 3 or not len(lip):
        return False
    runs = np.split(lip, 1+np.flatnonzero(np.diff(lip) != 1))
    anchor = a[3] & b[3] & (abs(np.arange(len(a[2]))-x) >= .30*w)
    if not any(len(run) >= .28*w and anchor[run].sum() >= 3
               and len(common.intersection(run)) >= 3 for run in runs):
        return False
    # The same vertical strand must have continuous length in both
    # exposures. A few unrelated specular highlights cannot bridge a gap.
    n = max(3, round(.045*w))
    return any(np.any(np.convolve(a[1][i] & b[1][i], np.ones(n), mode="valid") == n)
               for i in a[1].keys() & b[1].keys())


def _clear(image, refs, heat, zone, w):
    """A second ball, hand or other solid body invalidates free mesh motion."""
    if heat[zone].sum() > .035*w*w:
        return False
    diff = np.minimum(*(cv2.absdiff(image, ref).max(axis=2) for ref in refs))
    filled = cv2.distanceTransform(((diff > 20) & zone).astype(np.uint8), cv2.DIST_L2, 5)
    return filled.max() < .09*w


def _disk(heat, dx, dy, w):
    mass = float(heat.sum())
    if not .10*w*w <= mass <= .30*w*w:
        return None
    x, y = float((dx*heat).sum()/mass), float((dy*heat).sum()/mass)
    radius = np.hypot(dx-x, dy-y)
    spread = float(np.sqrt(np.sum(heat*radius**2)/mass))
    if not .14 <= spread <= .29 or heat[radius > .39].sum() > .05*mass:
        return None
    return x, y, float(heat[dy < -.19].sum()/mass), float(heat[dy > 0].sum()/mass)


def verify(series, grid, tr, tracks, base):
    """One warm disk crossing both rails, then moving down and out of the mesh."""
    x, y, w = grid
    contact, end = tr.contact.pts, tr.exit[-1].pts
    before = [t for t in series if -.48 <= (t-contact)*base <= -.18]
    after = [t for t in series if .10 < (t-end)*base <= .34]
    if min(len(before), len(after)) < 4:
        return None
    refs = [np.median([series[t] for t in times], axis=0).astype(np.uint8) for times in (before, after)]
    first = tr.approach[0].pts
    # The ball may occupy a shoulder in the short lead-in to a layup.
    # Estimate only the fixed controls over the whole window.
    background = np.median(list(series.values()), axis=0).astype(np.uint8)
    lock = _locked(series, background, grid, first)
    if not lock:
        return None
    rails = [_rails(ref, grid) for ref in refs]
    if not all(rails) or any(abs(a-b) > 1 for a, b in zip(rails[0][:2], rails[1][:2])):
        return None
    yy, xx = np.indices(refs[0].shape[:2])
    dx, dy = (xx-x)/w, (yy-y)/w
    mesh = (abs(dx) < .36) & (.18 < dy) & (dy < .75)
    zone = (abs(dx) < .60) & (dy < .93) & (dy > -.26)
    # Reject a pre-existing pull. Motion in the net after the ball clears it
    # is checked separately by passage.response on the larger registered patch.
    for t, image in series.items():
        if t >= contact:
            break
        if cv2.absdiff(image, refs[0]).max(axis=2)[mesh].mean() > 8:
            return None
    trace, layers = [], {}
    for t, image in series.items():
        if t < first:
            continue
        heat = np.minimum(*(_heat(image, ref) for ref in refs))
        if trace and trace[-1][2] >= 1.0:
            if not _clear(image, refs, heat, zone, w):
                return None
            continue
        disk = _disk(heat, dx, dy, w)
        if disk is None or not tracks.get(t):
            return None
        a, b, above, below = disk
        if b >= 1.0 and not _clear(image, refs, heat, zone, w):
            return None
        if any(hypot(p.x-a, p.y-b) > .20*p.d for p in tracks[t]):
            return None
        if trace:
            stamp, px, py = trace[-1][:3]
            if (not .015 <= (t-stamp)*base <= .075 or abs(a-px) > .25 or
                    not .011 < b-py < .26):
                return None
        trace.append([t, a, b, above, below])
        if -.26 < b < .10 and abs(a) < .26 and min(above, below) > .10:
            evidence = _between(image, refs, rails, grid)
            if evidence:
                layers[t] = evidence
    if (len(layers) != 2 or contact not in layers or len(trace) < 10 or
            trace[0][2] > -.40 or trace[-1][2] < 1.0 or trace[-1][0] > end):
        return None
    left, right = layers
    a, b = layers.values()
    stamps = [p[0] for p in trace]
    if (stamps.index(right)-stamps.index(left) != 1 or (right-left)*base > .045 or
            not _connected(a, b, grid)):
        return None
    p, q = trace[stamps.index(left)], trace[stamps.index(right)]
    if (p[3]-q[3] < .16 or q[4]-p[4] < .16 or
            not any(k[0] > right and k[3] < .04 and k[4] > .80 for k in trace)):
        return None
    return dict(lock=lock, refs=[before, after], rails=[list(r[:2]) for r in rails],
                overlap=[[t, cols.tolist(), list(strands)] for t, (cols, strands, _, _) in layers.items()],
                foreground=[[t, *(round(v, 4) for v in row)] for t, *row in trace])
