"""Independent pixel-motion evidence around a *registered* hoop. Never proves a goal."""
from __future__ import annotations

from collections import deque
from fractions import Fraction
from math import hypot, sqrt

import cv2
import numpy as np

from .events import Seed


def patch(image: np.ndarray, rim: tuple[float, float, float]) -> np.ndarray | None:
    x, y, w = rim
    if x < 1.5*w or x + 1.5*w >= image.shape[1] or y < 1.34*w or y + 1.84*w >= image.shape[0]:
        return None
    scale = w / 48
    m = np.array([[scale, 0, x - 72*scale], [0, scale, y - 64*scale]], np.float32)
    area = cv2.warpAffine(image, m, (144, 152), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    return cv2.GaussianBlur(cv2.cvtColor(area, cv2.COLOR_BGR2GRAY), (3, 3), .5)


def _moving(gray, background):
    diff = gray.astype(np.int16) - background
    mask = (np.abs(diff - np.median(diff)) >= 22).astype(np.uint8)
    if mask.mean() > .23:
        return []
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    found = []
    for (_, _, w, h, area), (x, y) in zip(stats[1:], centers[1:]):
        if (110 <= area <= 920 and 7 <= w <= 46 and 7 <= h <= 46 and .41 <= w/h <= 2.2
                and area >= .35 * w * h and abs(x-72) < 55):
            found.append((float((x-72)/48), float((y-64)/48), int(area)))
    return sorted(found, key=lambda p: -p[2])[:4]


def profile(series: list, anchor: int, base: Fraction) -> dict:
    """Follow changed *pixels*, never predicted positions. Require sustained support in three bands."""
    if len(series) < 8 or any((p - q) * base > .11 for (q, _), (p, _) in zip(series, series[1:])):
        return dict(direction="unknown")
    bg = np.median([image for _, image in series[::max(1, len(series)//22)]], axis=0).astype(np.int16)
    upper, center, lower = [], [], []
    for pts, image in series:
        dt = float((pts - anchor) * base)
        if not -.43 < dt < .58:
            continue
        for x, y, area in _moving(image, bg):
            sample = (pts, x, y, area)
            if -.96 < y < -.19 and dt < .13:
                upper.append(sample)
            elif -.18 <= y <= .31 and abs(dt) <= .24:
                center.append(sample)
            elif .82 <= y < 1.58 and dt > -.12:
                lower.append(sample)
    def sustained(items):
        return [a for a in items if any(0 < abs(a[0] - b[0]) * base <= .095
                and hypot(a[1]-b[1], a[2]-b[2]) < .68 for b in items)]
    upper, center, lower = map(sustained, (upper, center, lower))
    options = {}
    for mid in center:
        def candidates(items, sign):
            possible = []
            for row in items:
                seconds = sign * float((row[0] - mid[0]) * base)
                if not .014 <= seconds <= (.29 if sign < 0 else .46):
                    continue
                dx, dy = row[1]-mid[1], row[2]-mid[2]
                if abs(dx) > min(.81, .17+8*seconds) or not 1.2 <= abs(dy)/seconds <= 19:
                    continue
                score = abs(dx) + .24*seconds + .12 * abs(sqrt(row[3]/mid[3])-1)
                possible.append((score, row))
            return sorted(possible)[:4]
        above, below = candidates(upper, -1), candidates(lower, 1)
        for u, a in above:
            for d, b in below:
                if abs(mid[1]) <= .30 and abs(b[1]) <= .43:
                    key = "center"
                elif abs(mid[1]) >= .34 and abs(b[1]) >= .56 and mid[1]*b[1] > 0:
                    key = "side"
                else:
                    key = "edge"
                score = u + d + abs(float((mid[0]-anchor)*base)) + .5*abs(mid[2])
                if key not in options or score < options[key][0]:
                    options[key] = (score, (a, mid, b))
    if not options:
        return dict(direction="unknown")
    direction = min(options, key=lambda k: options[k][0])
    if "side" in options and "center" in options:
        direction = "multiple"
    return dict(direction=direction,
                evidence={k: [[t, round(x, 3), round(y, 3), area] for t, x, y, area in points]
                          for k, (_, points) in options.items()})


class PixelAudit:
    """Bounded rolling window, even for a long chain of overlapping rescan requests."""
    def __init__(self, group: list[Seed], base: Fraction):
        self.anchors = deque(sorted({s.pts for s in group}))
        self.base = base
        self.history: deque = deque()
        self.profiles: dict[int, dict] = {}

    def _flush(self):
        t = self.anchors.popleft()
        self.profiles[t] = profile([(p, gray) for p, gray in self.history if -.54 <= (p-t)*self.base <= .70],
                                   t, self.base)

    def observe(self, image, rim, pts):
        while self.anchors and (pts-self.anchors[0])*self.base > .70:
            self._flush()
        while self.history and (pts-self.history[0][0])*self.base > 1.25:
            self.history.popleft()
        if self.anchors and (not self.history or (pts-self.history[-1][0])*self.base >= .015):
            gray = patch(image, rim)
            if gray is not None:
                self.history.append((pts, gray))

    def finish(self) -> dict[int, dict]:
        while self.anchors:
            self._flush()
        return self.profiles
