"""Follow a light, long-sleeved kit without borrowing another player's legs.

The two walks share only the source images and a fixed background. Neither
the endpoint of the other walk nor an identity template drives an update.
All spatial tolerances are in local ball diameters, or pixels for LK.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import dist, hypot, sqrt
from typing import NamedTuple

import cv2
import numpy as np


class Tile(NamedTuple):
    gray: np.ndarray
    labels: np.ndarray


class Panel(NamedTuple):
    x: float
    y: float
    d: float


@dataclass(frozen=True)
class Motion:
    top: tuple[float, float]
    hip: tuple[float, float]
    inliers: int


@dataclass(frozen=True)
class Step:
    panel: Panel
    hem: np.ndarray
    moved: Motion | None
    retained: float
    joint: float


def tile(image: np.ndarray) -> Tile:
    low, high = image.min(axis=2), image.max(axis=2)
    spread = high-low
    levels = ((low > 106) & (spread < 48)).astype('uint8') + ((low > 123) & (spread < 36))
    labels = levels + (high < 66)*np.uint8(4)
    return Tile(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), labels)


def foreground(images: list[Tile]) -> bool:
    """Veto cuts; suppress stationary bright structures, never infer a hidden jersey."""
    if len(images) < 30:
        return False
    first = images[0].gray
    prev = first
    for cur, _ in images[1:]:
        if (np.count_nonzero(cv2.absdiff(cur, prev) > 20) > .23*cur.size
                or np.count_nonzero(cv2.absdiff(cur, first) < 10) < .40*cur.size):
            return False
        prev = cur
    samples = np.stack([im.gray for im in images[::max(1, round(len(images)/44))]])
    index = len(samples)//3
    samples.partition(index, axis=0)
    cutoff = samples[index].astype('int16')+14
    for gray, q in images:
        q[(q < 4) & (gray < cutoff)] = 0
    return True


def _flow(before: Tile, after: Tile, panel: Panel) -> Motion | None:
    x, y, d = panel
    xa, ya = max(0, int(x-2.55*d)), max(0, int(y-2.3*d))
    cut = np.s_[ya:int(y+3.3*d+1), xa:int(x+2.55*d+1)]
    a, b, labels = before.gray[cut], after.gray[cut], before.labels[cut]
    gy, gx = np.mgrid[:a.shape[0]:3, :a.shape[1]:3].astype(np.float32)
    dx, dy = (gx+xa-x)/d, (gy+ya-y)/d
    mask = labels[::3, ::3]
    top = (dx**2+(dy/1.32)**2 <= 1.08) & (mask >= 1) & (mask < 4)
    hip = (dx**2+((dy-1.62)/.86)**2 <= .91) & (mask >= 4)
    union = top | hip
    q = np.stack((gx[union], gy[union]), axis=1)
    if len(q) < 12:
        return None
    params = dict(winSize=(19, 19), maxLevel=2, criteria=(3, 16, .015))
    p, s, err = cv2.calcOpticalFlowPyrLK(a, b, q, None, **params)
    r, valid, _ = cv2.calcOpticalFlowPyrLK(b, a, p, None, **params)
    ok = ((s.ravel() == 1) & (valid.ravel() == 1) & (err.ravel() < 22)
          & (np.sum((q-r)**2, axis=1) < 1.6**2) & (np.sum((q-p)**2, axis=1) < (d*1.25)**2))
    vectors, support = [], []
    for region in (top, hip):
        flow = (p-q)[ok & region[union]]
        if len(flow) < 6:
            return None
        v = np.median(flow, axis=0)
        n = np.count_nonzero(np.sum((flow-v)**2, axis=1) < max(d*.19, 2)**2)
        if n < max(6, .08*np.count_nonzero(region)):
            return None
        vectors.append((float(v[0]), float(v[1])))
        support.append(n)
    if dist(*vectors) > .50*d:
        return None
    return Motion(*vectors, int(min(support)))


def _center(im: Tile, prior: Panel) -> Panel | None:
    x, y, d = prior
    xa, ya = max(0, int(x-1.55*d)), max(0, int(y-1.9*d))
    q = im.labels[ya:int(y+1.9*d+1), xa:int(x+1.55*d+1)]
    rows, cols = np.where((q >= 1) & (q < 4))
    xx, yy = cols+xa, rows+ya
    for _ in range(3):
        keep = ((xx-x)/(1.39*d))**2 + ((yy-y)/(1.55*d))**2 <= 1
        count = np.count_nonzero(keep)
        if count < 80:
            return None
        x, y = float(xx[keep].mean()), float(yy[keep].mean())
    area = count/(d*d)
    strong = np.count_nonzero(q[rows[keep], cols[keep]] >= 2)
    if (not 1.15 < area < 4 or strong < .6*d*d or dist(prior[:2], (x, y)) > .58*d
            or min(x, im.gray.shape[1]-x) < 2.8*d or y < 1.7*d or im.gray.shape[0]-y < 2.3*d):
        return None
    size = max(17., min(28., sqrt(count/2.25)))
    return Panel(x, y, .87*d+.13*size)


def _hem(im: Tile, panel: Panel) -> np.ndarray | None:
    """Require adjacent light cloth and dark hips on the same columns."""
    x, y, d = panel
    left, top = round(x-1.15*d), max(0, round(y-1.65*d))
    cut = np.s_[top:round(y+2.6*d), left:round(x+1.15*d)]
    q, g = im.labels[cut], im.gray[cut]
    ry = (np.arange(q.shape[0])[:, None]+top-y)/d
    bright, dark = (q >= 1) & (q < 4), (q >= 4) & (g <= 40)
    upper = (ry < .15) & (ry > -1.52)
    wide = 2*int(d*.2)+1
    close = cv2.dilate(bright.astype('uint8'), np.ones((wide, wide), 'uint8'))
    if (np.count_nonzero(bright & upper) < .52*d*d or
            np.count_nonzero(dark & upper & (close == 1)) < .055*d*d):
        return None
    w, h = int(.12*d), int(.22*d)

    def mass(mask, anchor):
        return cv2.boxFilter(mask.astype('float32'), -1, (2*w+1, 2*h+1),
                             anchor=(w, anchor), borderType=cv2.BORDER_CONSTANT)

    seam = ((mass(bright, 2*h)[:-w] > .55) & (mass(dark, 0)[w:] > .60)
            & (ry[:-w] > .18) & (ry[:-w] < 1.83))
    if np.count_nonzero(seam.any(axis=0)) < .2*d:
        return None
    rows, cols = np.nonzero(seam)
    if abs(cols.mean()+left-x) > .85*d:
        return None
    return np.stack((cols+left, rows+top), axis=1)


def _joint(a: np.ndarray, b: np.ndarray, offset, d: float) -> float:
    """A ball may cover part of the waist. The visible portion must move with both garments."""
    if len(a) > len(b):
        a, b = b, a
        offset = (-offset[0], -offset[1])
    r = round(.3*d)
    aligned = np.rint(a+offset).astype(int)
    origin = np.minimum(b.min(axis=0), aligned.min(axis=0))
    w, h = np.maximum(b.max(axis=0), aligned.max(axis=0))-origin+1
    mask = np.zeros((h, w), 'uint8')
    ix, iy = (b-origin).T
    mask[iy, ix] = 1
    full = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r*2+1,)*2))
    ix, iy = (aligned-origin).T
    return np.count_nonzero(full[iy, ix])/len(a)


def _carry(before: Tile, now: Tile, panel: Panel, motion: Motion) -> float:
    """Transport actual cloth pixels; an LK solution on background edges is insufficient."""
    x, y, d = panel
    xa, ya = round(x-1.5*d), max(0, round(y-1.7*d))
    cut = np.s_[ya:round(y+2.9*d), xa:round(x+1.5*d)]
    g, q = before.gray[cut], before.labels[cut]
    yy, xx = np.ogrid[:g.shape[0], :g.shape[1]]
    dx, dy = (xx+xa-x)/d, (yy+ya-y)/d
    shirt = (q >= 1) & (q < 4) & ((dx/1.12)**2 + (dy/1.48)**2 <= 1)
    waist = (q >= 4) & (g <= 39) & (abs(dx) < 1) & (dy > 1.2) & (dy < 2.46)
    allowed = 1.
    for mask, move in ((shirt, motion.top), (waist, motion.hip)):
        j, i = np.nonzero(mask)
        a, b = i+xa+round(move[0]), j+ya+round(move[1])
        valid = (a >= 0) & (a < now.gray.shape[1]) & (b >= 0) & (b < now.gray.shape[0])
        z = now.labels[b[valid], a[valid]]
        hit = ((z >= 1) & (z < 4) if mask is shirt else
               (z >= 4) & (now.gray[b[valid], a[valid]] <= 39))
        n = np.count_nonzero(hit)
        if n < .5*d*d:
            return 0.
        allowed = min(allowed, n/len(i))
    return allowed


def _rival(im: Tile, panel: Panel) -> bool:
    """A second plausible light torso near this path is an exclusion, never another match."""
    x, y, d = panel
    left, top = max(0, round(x-3.8*d)), max(0, round(y-2.9*d))
    cut = np.s_[top:round(y+3.95*d), left:round(x+3.8*d)]
    g, q = im.gray[cut], im.labels[cut]
    yy, xx = np.ogrid[:q.shape[0], :q.shape[1]]
    dx, dy = (xx+left-x)/d, (yy+top-y)/d
    light = (q >= 1) & (q < 4) & ((dx/1.2)**2+(dy/1.6)**2 > 1)
    if np.count_nonzero(light) < 1.2*d*d:
        return False

    def area(mask, w, h):
        kernel = (2*round(w*d)+1, 2*round(h*d)+1)
        return cv2.boxFilter(mask.astype('float32'), -1, kernel, normalize=False,
                             borderType=cv2.BORDER_CONSTANT)/(d*d)

    cloth = area(light, .83, 1.14)
    core = area(light & (q >= 2), .64, .72)
    near = (abs(dx) >= 1.2) & (abs(dx) <= 2.65) & (abs(dy) < .98)
    if np.any(near & ((cloth >= 1.8) | (core >= 1.25))):
        return True
    # Smaller fragments need their own dark lower body outside the tracked column.
    dark = (q >= 4) & (g <= 39) & (abs(dx) > 1.06)
    hip, leg = round(1.73*d), round(2.63*d)
    full = (area(dark, .67, .5)[hip:hip-leg] > .46) & (area(dark, .88, .43)[leg:] > .29)
    return bool(np.any(near[:-leg] & full & (cloth[:-leg] > 1.2) & (core[:-leg] > 1.1)))


def walk(images: list[Tile], start: Panel, check) -> list[Step]:
    """No extrapolation, skipped exposure, reverse template or re-acquisition."""
    steps = []
    for i, cur in enumerate(images):
        if i % 12 == 0:
            check()
        prediction, motion, retained, joint = start, None, 1., 1.
        if i:
            last = steps[-1]
            prev = last.panel
            motion = _flow(images[i-1], cur, prev)
            if not motion:
                return []
            prediction = Panel(prev.x+motion.top[0], prev.y+motion.top[1], prev.d)
            retained = _carry(images[i-1], cur, prev, motion)
            if retained < .46:
                return []
        panel = _center(cur, prediction)
        if not panel or _rival(cur, panel):
            return []
        hem = _hem(cur, panel)
        if hem is None:
            return []
        if motion:
            d = min(prev.d, panel.d)
            if (dist(prev[:2], panel[:2]) > d or
                    hypot(prev.x+motion.hip[0]-panel.x, prev.y+motion.hip[1]-panel.y) > .65*d):
                return []
            joint = min(_joint(last.hem, hem, move, d) for move in (motion.top, motion.hip))
            if joint < .38:
                return []
        steps.append(Step(panel, hem, motion, retained, joint))
    return steps
