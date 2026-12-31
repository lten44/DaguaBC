"""Require an intervening net, a single ball and a clear outward pull.

The foreground is measured in a fixed native crop of a stationary basket.
All image measurements are vetoes on a real two-scale path, never a source of
replacement detections, shooter IDs or time stamps.
"""
from __future__ import annotations

from math import hypot
from statistics import median

import cv2
import numpy as np

from . import weave
from .depth import _heat
from .occlusion import _ridge


def _thread(series, ref, grid, times, center):
    """A pre-existing strand stays over the change at the rear rail."""
    before, cross, entered = times
    x, y, w = grid
    rails = weave._rails(ref, grid)
    if not rails:
        return None
    lip, rear, strength, clear = rails
    step = round(.05*w)
    image = series[cross]
    green = image[:, :, 1].astype(np.float32)
    normal = _ridge(-green, step, 0)
    changed = cv2.absdiff(image, ref).max(axis=2).astype(np.float32)
    above = slice(lip-6, lip-2)
    leading = (changed[above].mean(axis=0) > 20) | (
        cv2.absdiff(series[before], ref).max(axis=2)[lip-8:lip-3].mean(axis=0) > 32)
    hidden = normal[rear-1:rear+2].max(axis=0) < .55*strength
    below = changed[rear+3:rear+7].mean(axis=0) > 20
    columns = clear & leading & hidden & below
    for t in (before, entered):
        edge = _ridge(-series[t][:, :, 1].astype(np.float32), step, 0)
        columns &= edge[rear-1:rear+3].max(axis=0) > .55*strength
    # At least part of the near edge must still be present in those same
    # columns. A solid disk in front erases both rails together.
    kept = (normal[lip-1:lip+2].max(axis=0) > 5) & (changed[lip-1:lip+1].mean(axis=0) < 44)
    # Only count a continuous section behind this particular ball.
    _, u, v, _ = center
    latitude = (np.arange(image.shape[1])-x)/w-u
    cols = np.flatnonzero(columns & (np.hypot(latitude, (rear-y)/w-v) < .275))
    runs = [run for run in np.split(cols, np.flatnonzero(np.diff(cols) != 1)+1)
            if kept[run].sum() >= .04*w]
    if not runs:
        return None
    columns[:] = False
    common = (_ridge(green, step, 1) > 10) & (
        _ridge(ref[:, :, 1].astype(np.float32), step, 1) > 10)
    both = np.minimum(np.roll(changed, step, axis=1), np.roll(changed, -step, axis=1)) > 19
    zone = slice(lip+2, rear+round(.26*w))
    wires = []
    height = (np.arange(image.shape[0])-y)/w-v
    inside = np.hypot(latitude, height[:, None]) < .275
    for i in np.flatnonzero((common & both & inside)[zone].sum(axis=0) >= .075*w):
        if (abs(i-x) < .34*w and common[zone, i].sum() >= .14*w
                and np.ptp(np.flatnonzero(common[zone, i])) >= .15*w):
            # A hanging strand can split the occluded section in two.
            adjacent = [run for run in runs if min(abs(run-i)) <= .07*w]
            if adjacent:
                wires.append(int(i))
                columns[np.concatenate(adjacent)] = True
    if not wires:
        return None
    return dict(rails=[lip, rear], visible=np.flatnonzero(kept & columns).tolist(),
                covered=np.flatnonzero(columns).tolist(), strands=wires)


def footprints(series, ref, dx, dy, w, times, points):
    """Search the same fixed crop, without positioning a mask on a detector box."""
    centers = []
    for t in times:
        heat = _heat(series[t], ref)*(abs(dx) < 1.03)*(abs(dy) < .80)
        mass = float(heat.sum())
        if not .07*w*w < mass < .29*w*w:
            return None
        x, y = float((dx*heat).sum()/mass), float((dy*heat).sum()/mass)
        radius = np.hypot(dx-x, dy-y)
        rms = float(np.sqrt(np.sum(radius**2*heat)/mass))
        if not .11 < rms < .27 or heat[radius > .38].sum() > .055*mass:
            return None
        if t in points and hypot(points[t].x-x, points[t].y-y) > .145:
            return None
        centers.append((t, x, y, mass/w**2))
    return centers


def _disk(series, ref, dx, dy, w, times, points):
    centers = footprints(series, ref, dx, dy, w, times, points)
    if not centers:
        return None
    (_, a, b, p), (_, x, y, q), (_, c, d, r) = centers
    if (not -.52 < b < -.20 or abs(x) > .21 or not -.14 < y < .18
            or not .2 < d < .45 or min(y-b, d-y) < .11 or q >= .80*min(p, r) or not .70 < p/r < 1.42
            or (x-a)*(c-x) <= 0 or max(abs(x-a), abs(c-x)) > .32):
        return None
    return centers


def _clears(ref, last, dx, dy, w):
    """The two sides of the initially hanging lower net both leave the opening."""
    hem = (abs(dx) < .28) & (dy > .47) & (dy < .80)

    def texture(image):
        g = image[:, :, 1].astype(np.float32)
        return abs(g-cv2.GaussianBlur(g, (0, 0), .027*w)) > 6

    start, end = texture(ref), texture(last)
    counts = []
    for side in (-1, 1):
        area = hem & (side*dx > .055)
        present = int((area & start).sum())
        lost = int((area & start & ~end).sum())
        if present < .012*w*w or lost < .010*w*w:
            return None
        counts.append([present, lost])
    if (hem & end).sum() > .70*(hem & start).sum():
        return None
    return counts


def _on_ball(image, p, dx, dy, w, size):
    """Light, narrow strands crossing the dark disk should lift off the ball."""
    b, g, r = cv2.split(image.astype(np.float32))
    step = round(.05*w)
    lines = np.maximum(_ridge(g, step, 0), _ridge(g, step, 1))
    radial = np.hypot(dx-p.x, dy-p.y)/size
    core = radial < .38
    if core.sum() < .07*w*w:
        return None
    inner = (lines > 8) & (r-b < 55) & (g > 70) & core
    if not inner.any():
        return 0.
    # A rotating white mark can disappear but cannot join the raised mesh.
    # Small holes may close; measured ridges must span the ball boundary.
    strands = (lines > 6) & (r-b < 60) & (g > 63) & (radial < .96)
    n = 2*round(.03*w)+1
    joined = cv2.morphologyEx(strands.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((n, n), np.uint8))
    _, labels = cv2.connectedComponents(joined)
    linked = 0
    for label in np.unique(labels[inner]):
        if not label:
            continue
        active = (labels == label) & strands
        if ((active & (radial > .54) & (dy < p.y)).sum() >= .01*w*w and
                all((active & (radial >= r) & (radial < r+.08)).any()
                    for r in (.26, .34, .42, .50))):
            linked += int((inner & active).sum())
    return linked/w**2


def _deflect(series, ref, dx, dy, w, sign, centers, points, base):
    before, cross, entered = [c[0] for c in centers]
    ticks = list(series)
    middle = ticks.index(cross)
    end = max(points)
    size = median(p.d for p in points.values())
    last = np.median(list(series.values())[-3:], axis=0).astype(np.uint8)
    cleared = _clears(ref, last, dx, dy, w)
    if not cleared:
        return None
    hem = (abs(dx) < .28) & (dy > .47) & (dy < .80)
    shoulders = (dy > -.55) & (dy < .27) & (abs(dx) > .42) & (abs(dx) < .90)
    zone = (abs(dx) < .95) & (dy > -.67) & (dy < .83)
    swing, wires, response = [], {}, []
    for i, (tick, im) in enumerate(series.items()):
        delta = abs(im[:, :, 1].astype(np.float32)-ref[:, :, 1])
        if tick <= cross and delta[hem].mean() > 4:
            return None
        if tick < before:
            continue
        free = np.ones_like(dx, bool)
        if tick == cross:
            _, u, v, _ = centers[1]
            free = np.hypot(dx-u, dy-v) > .36
        elif tick in points:
            p = points[tick]
            free = np.hypot(dx-p.x, dy-p.y) > .36
            if entered <= tick and p.y < .86:
                wires[tick] = _on_ball(im, p, dx, dy, w, size)
        # The background outside the moving ball cannot contain another
        # substantial solid object. Netting changes thin lines, not a disk.
        foreign = free & zone & (cv2.absdiff(im, ref).max(axis=2) > 23)
        solid = cv2.distanceTransform(foreign.astype(np.uint8), cv2.DIST_L2, 5)
        if solid.max() > .095*w or _heat(im, ref)[free & zone].sum() > .07*w*w:
            return None
        visible = hem & free
        if visible.sum() < .18*hem.sum():
            return None
        pull = float(delta[visible].mean())
        active = shoulders & free & (delta > 18)
        side = int((active & (sign*dx > 0)).sum())
        other = int((active & (sign*dx < 0)).sum())
        if side > .019*w*w and side > 1.5*other:
            swing.append(tick)
        if (i >= middle+2 and pull < 5) or (tick <= cross and side+other > .015*w*w):
            return None
        response.append([tick, side, other, round(pull, 2)])
    if (len(swing) < 3 or not entered < swing[0] <= ticks[middle+4]
            or sum(t > end for t in swing) < 2 or (swing[-1]-swing[0])*base < .08
            or len(wires) < 2 or any(v is None for v in wires.values())
            or max(list(wires.values())[:2]) < .009
            or not any(points[t].y > .53 and v < .003 for t, v in wires.items())):
        return None
    return dict(cleared=cleared, pull=response, swing=swing,
                strands=[[t, round(v, 5)] for t, v in wires.items()])


def _alias(rivals, series, ref, dx, dy, w, expected):
    """An oversized alternate box must show the unchanged net around the ball.

    This is an exclusion test, not permission to discard a weaker detection.
    Neither circumference nor a confidence margin alone can exclude a second ball.
    """
    if len(rivals) != 2:
        return None
    a, z = (row[1] for row in rivals)
    if hypot(a.x-z.x, a.y-z.y) > .08 or not .83 < z.d/a.d < 1.20:
        return None
    log = []
    for p, q, raw in rivals:
        if (min(q.d/p.d, q.d/expected) < 1.5 or not .76 < q.d < 1.08
                or abs(q.x) > .11 or not .10 < q.y < .30
                or hypot(p.x-q.x, p.y-q.y) > .48*p.d):
            return None
        image = series[p.pts]
        area = (np.maximum(abs(dx-q.x), abs(dy-q.y)) < q.d*.53)
        radial = np.hypot(dx-p.x, dy-p.y)
        # Verify the top, bottom AND both sides within the extra detection.
        # The centre of a genuine second ball may be occluded by the first.
        visible = area & (radial > .60*p.d)
        delta = cv2.absdiff(image, ref).max(axis=2)
        if (not visible.any() or (delta[visible] > 22).sum() > .004*w*w or delta[visible].max() > 42 or
                (delta[area & (radial > .54*p.d)] > 30).sum() > .01*w*w):
            return None
        sides = []
        for region in (dy < q.y, dy >= q.y, dx < q.x, dx >= q.x):
            mask = visible & region
            if mask.sum() < .08*w*w or ref[mask].std() < 15 or delta[mask].mean() > 8:
                return None
            sides.append([int(mask.sum()), round(float(delta[mask].mean()), 2)])
        log.append(dict(raw=raw, main=p.compact(), controls=sides))
    return log


def verify(series, ref, grid, times, sign, points, rivals, base):
    lock = weave._locked(series, ref, grid, times[0])
    if not lock:
        return None
    x, y, w = grid
    yy, xx = np.indices(ref.shape[:2])
    dx, dy = (xx-x)/w, (yy-y)/w
    centers = _disk(series, ref, dx, dy, w, times, points)
    if not centers:
        return None
    threads = _thread(series, ref, grid, times, centers[1])
    if not threads:
        return None
    aliases = []
    if rivals:
        aliases = _alias(rivals, series, ref, dx, dy, w, median(p.d for p in points.values()))
        if not aliases:
            return None
    pulse = _deflect(series, ref, dx, dy, w, sign, centers, points, base)
    if not pulse:
        return None
    return dict(grid=list(grid), lock=lock, frames=list(times), crossing=threads,
                centers=[[t, round(u, 4), round(v, 4), round(d, 4)] for t, u, v, d in centers],
                aliases=aliases, mesh=pulse)
