"""Audit a single detector handover inside an otherwise dual-observed roll.

The two scales are dependent. Neither supplies a search centre to the pixel
fit. Ambiguous colours, paths, backgrounds or timing leave a gap in the route.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot
from statistics import median

import cv2
import numpy as np

from .events import Ball
from .media import frames


@dataclass(frozen=True)
class Step:
    points: tuple[Ball, ...]
    secondary: int  # Index of the only sample seen just on the secondary grid.

    @property
    def single(self):
        return self.points[self.secondary]


def staggered(primary, alternate, base):
    """Two dual observations on both sides. Never infer an absent ball."""
    def local(t, rows):
        return [p for p in rows.get(t, ()) if abs(p.x) <= 1.65 and -2.12 <= p.y <= 2.15
                and .18 <= p.d <= .92 and p.conf >= .12]

    series = [(t, local(t, primary), local(t, alternate))
              for t in sorted(primary.keys() | alternate.keys())]
    for j in range(len(series)-5):
        group = series[j:j+6]
        counts = [(len(a), len(b)) for _, a, b in group]
        if (counts[:2] != [(1, 1)]*2 or counts[4:] != counts[:2] or
                set(counts[2:4]) != {(1, 0), (0, 1)}):
            continue
        times = [t for t, _, _ in group]
        step = [float((u-t)*base) for t, u in zip(times, times[1:])]
        if (min(step) < .018 or max(step) > .050 or max(step) > 1.35*min(step) or
                not all(t in primary and t in alternate for t in times)):
            continue
        all_points = [p for _, a, b in group for p in a+b]
        if (not all(p.pts == t for t, a, b in group for p in a+b) or
                min(p.conf for p in all_points) < .20 or
                max(p.d for p in all_points) > 1.35*min(p.d for p in all_points)):
            continue
        if any(min(p.conf, q.conf) < .43 or
               hypot(p.x-q.x, p.y-q.y) > .18*min(p.d, q.d)
               for _, a, b in group for p in a for q in b):
            continue
        path = tuple((a or b)[0] for _, a, b in group)
        sign = 1 if path[4].x > path[1].x else -1
        if (any(abs(p.x) > .45 or not -.20 <= p.y <= .40 for p in path[1:5]) or
                any(not .028 < (q.x-p.x)*sign < .31 or not .012 < q.y-p.y < .24
                    for p, q in zip(path[1:4], path[2:5])) or
                any(sign*(q.x-p.x) < 0 or q.y < p.y-.03 for p, q in zip(path, path[1:]))):
            continue
        yield Step(path, 2 if counts[2] == (0, 1) else 3)


def _fit(image, background, d):
    """One global disk in the entire patch. Veto a second plausible peak."""
    b, g, r = cv2.split(image.astype(np.int16))
    b0, g0, r0 = cv2.split(background.astype(np.int16))
    clear = np.minimum(r0-g0, r0-b0) < 14
    fg = (np.minimum(r-g, r-b) >= 15) & (r > 48) & (r > b+26) & clear
    fg &= cv2.absdiff(image, background).max(axis=2) > 18
    radius = round(.88*d)
    k = np.arange(-radius, radius+1)
    rho = np.hypot(k[:, None], k[None, :])/d
    disk = (rho < .49).astype(np.float32)
    annulus = ((rho > .52) & (rho < .79)).astype(np.float32)
    mass = float(disk.sum())

    def overlap(mask, kernel=disk):
        return cv2.filter2D(mask.astype(np.float32), -1, kernel,
                            borderType=cv2.BORDER_CONSTANT)/mass

    hits, cover, noise = overlap(fg), overlap(clear), overlap(fg, annulus)
    score = hits - .30*cover - .25*noise
    score[(hits < .115) | (cover < .215)] = -1
    score[:radius] = score[-radius:] = score[:, :radius] = score[:, -radius:] = -1
    _, best, _, (x, y) = cv2.minMaxLoc(score)
    if best < .067 or hits[y, x] < max(.12, .52*cover[y, x]) or noise[y, x] > .08:
        return None
    yy, xx = np.indices(fg.shape)
    r = np.hypot(xx-x, yy-y)/d
    _, runner, _, (u, v) = cv2.minMaxLoc(score, mask=(r > .41).astype(np.uint8))
    # Reject even a weaker local maximum at any other plausible centre. No
    # alternative path may be discarded merely because the first path scored higher.
    peaks = (score >= cv2.dilate(score, np.ones((5, 5), np.uint8))) & (r > .32)
    if runner > min(best-.046, .65*best) or np.any(peaks & (score >= .067)):
        return None
    support = fg & (r < .49)
    xy = np.column_stack((xx[support]-x, yy[support]-y))/d
    spread = np.linalg.svd(xy, compute_uv=False)[-1]/len(xy)**.5
    edge = xy[np.hypot(*xy.T) > .32]
    sectors = np.floor((np.arctan2(edge[:, 1], edge[:, 0]) % (2*np.pi))*4/np.pi)
    if spread < .09 or np.sum(np.bincount(sectors.astype(int)) >= max(2, .003*mass)) < 4:
        return None
    return dict(center=[x, y], score=round(best, 4), runner=[u, v, round(runner, 4)],
                coverage=round(float(cover[y, x]), 4), spread=round(float(spread), 4))


def measure(tools, video, lo, hi, rim_at, step: Step):
    """Read only source pixels at these PTS. Persist measurements, never crops."""
    pts = [p.pts for p in step.points]
    t = pts[2]
    x, y, w = rim_at(t)
    start, end = t-video.ticks(660), t+video.ticks(610)
    if (start < lo or end > hi or not 30 <= w <= 104 or
            any(hypot(u-x, v-y) > .10*w or abs(a-w) > .10*w
                for u, v, a in map(rim_at, pts))):
        return None
    side = round(w*3.1)
    left, top = round(x-side/2), round(y-side/2)
    if min(left, top) < 0 or left+side > video.width or top+side > video.height:
        return None
    crop = left, top, side, side
    d = median(p.d*rim_at(p.pts)[2] for p in (step.points[:2]+step.points[4:]))
    if not 14 <= d <= .8*w:
        return None
    target, before, after = {}, {}, {}
    order = []
    for frame in frames(tools, video, start, end, crop=crop, width=4096):
        n = frame.pts
        if pts[0] <= n <= pts[-1]:
            order.append(n)
        dt = (n-t)*video.base
        if n in pts[1:5]:
            target[n] = frame.image
        elif dt < -.38 and len(before) < 12:
            before[n] = frame.image
        elif dt >= .44 and len(after) < 9:
            after[n] = frame.image
    if order != pts or min(len(before), len(after)) < 3:
        return None
    positions = []
    sign = 1 if step.points[4].x > step.points[1].x else -1
    for ref in (before, after):
        background = np.median(list(ref.values()), axis=0).astype(np.uint8)
        trace = []
        for p in step.points[1:5]:
            fit = _fit(target[p.pts], background, d)
            if not fit:
                return None
            u, v, a = rim_at(p.pts)
            i, j = fit["center"]
            error = hypot(left+i-u-p.x*a, top+j-v-p.y*a)/d
            if error > .16:
                return None
            fit.update(pts=p.pts, error=round(error, 4))
            trace.append(fit)
        centers = [f["center"] for f in trace]
        if any((u-i)*sign <= 0 or v <= j or hypot(u-i, v-j) > .50*d
               for (i, j), (u, v) in zip(centers, centers[1:])):
            return None
        positions.append(trace)
    if any(hypot(p["center"][0]-q["center"][0], p["center"][1]-q["center"][1]) > .16*d
           for p, q in zip(*positions)):
        return None
    return dict(crop=list(crop), diameter=round(d, 3), source=[p.compact() for p in step.points],
                secondary_pts=step.single.pts, before=list(before), after=list(after), fits=positions)
