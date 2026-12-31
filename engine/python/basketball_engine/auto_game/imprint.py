"""In-memory, game-local evidence from paired block glyphs on the torso.

This intentionally abstains on small, overlapping or incomplete prints. No
face crop, OCR service, external template, photo gallery or learned weights.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from statistics import median

import cv2
import numpy as np

from .vision import Box


# Ink at the top, upper sides, waist, lower sides and base of a block digit.
# Narrow single strokes cannot be distinguished from trim on a jersey.
_STROKES = frozenset(("1110111", "1011101", "1011011", "0111010", "1101011",
                      "1101111", "1010010", "1111111", "1111011"))
_LOOPS = {"1110111": 1, "0111010": 1, "1101111": 1, "1111111": 2, "1111011": 1}
_SHEAR = np.linspace(-.49, .49, 33, dtype=np.float32)


def _upright(mask):
    y, x = np.nonzero(mask >= .46)
    if not len(y):
        return mask
    proj = x[None, :]-_SHEAR[:, None]*y[None, :]
    low, high = np.percentile(proj, (.85, 99.15), axis=1)
    j = int(np.argmin(high-low+np.abs(_SHEAR)*.38))
    matrix = np.array([[(high[j]-low[j])/15, _SHEAR[j], low[j]], [0., 1., 0.]], np.float32)
    return cv2.warpAffine(mask, matrix, (16, 24), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def _strokes(mask):
    f = _upright(mask)
    if max(f[5:9, 6:10].mean(), f[15:19, 6:10].mean()) > .65:
        return None
    parts = (f[:5, 4:12].T, f[5:10, :6], f[5:10, 10:], f[9:15, 4:12].T,
             f[14:19, :6], f[14:19, 10:], f[19:, 4:12].T)
    ink = [float(np.mean(part.max(axis=1))) for part in parts]
    signature = "".join("1" if v >= .62 else "0" if v <= .39 else "?" for v in ink)
    if signature not in _STROKES:
        return None
    contours, hierarchy = cv2.findContours((f > .48).astype("uint8"), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    loops = []
    for j, c in enumerate(contours):
        if hierarchy[0, j, 3] >= 0 and cv2.contourArea(c) >= 5:
            _, y, _, h = cv2.boundingRect(c)
            loops.append(y+h*.5)
    if len(loops) != _LOOPS.get(signature, 0):
        return None
    if ((signature in ("0111010", "1111011") and loops[0] > 11) or
            (signature == "1101111" and loops[0] < 12) or
            (len(loops) == 2 and (min(loops) >= 10 or max(loops) <= 14))):
        return None
    return signature


@dataclass(frozen=True)
class Reading:
    code: tuple[str, str]
    x: float
    y: float
    height: float
    light: bool
    top: float
    shorts: tuple[int, ...]
    votes: int


def _pair(binary, height, width, rivals):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    if count > 80:
        return None
    parts = []
    for k, row in enumerate(stats[1:], 1):
        x, y, w, h, area = map(int, row)
        if (h >= 10 and .061 < h/height < .177 and .28 < w/h < .99 and .20 < area/(w*h) < .90
                and min(x, y, binary.shape[1]-x-w, binary.shape[0]-y-h) >= 1):
            parts.append((x, y, w, h, k))
    pairs = []
    for a, b in combinations(sorted(parts), 2):
        x, y, w, h, _ = a
        u, v, r, z, _ = b
        if (abs(y-v) > .25*h or not -2 <= u-x-w <= .48*h or not .64 < z/h < 1.52
                or not .5 < r/w < 2. or abs(x+u+r-binary.shape[1]) > .72*width):
            continue
        region = Box(x-1, min(y, v)-1, u+r+1, max(y+h, v+z)+1)
        if any(region.iou(o) > 0. for o in rivals):
            continue
        pairs.append((a, b, region))
    if len(pairs) != 1:
        return None
    a, b, region = pairs[0]
    codes = []
    for x, y, w, h, k in (a, b):
        cut = (labels[y:y+h, x:x+w] == k).astype(np.float32)
        code = _strokes(cv2.resize(cut, (16, 24), interpolation=cv2.INTER_LINEAR))
        if code is None:
            return None
        codes.append(code)
    return (codes[0], codes[1]), region


def read_print(image: np.ndarray, box: Box, other: list[Box]) -> Reading | None:
    if box.h < 100 or box.w < 28 or box.conf < .4:
        return None
    x, r = round(box.x-.46*box.w), round(box.x+.46*box.w)
    y, v = round(box.t+.212*box.h), round(box.t+.58*box.h)
    if x < 0 or y < 0 or r > image.shape[1] or box.b > image.shape[0]:
        return None
    gray = cv2.cvtColor(image[y:v, x:r], cv2.COLOR_BGR2GRAY)
    base = float(np.median(gray))
    if 100 < base < 145:
        return None
    light = base > 145
    if light:
        gray = 255-gray
    fg = float(np.percentile(gray, 95))
    bg = 255-base if light else base
    if fg-bg < 45:
        return None
    limit = max(90., bg+50, min(145., fg*.66))
    rivals = [b.shift(-x, -y) for b in other if b.conf >= .20]
    found = []
    for step in (-35, -23, -12, 0, 12, 23, 35):
        result = _pair((gray > limit+step).astype("uint8"), box.h, box.w, rivals)
        if result is not None:
            found.append(result)
    if len({a for a, _ in found}) != 1:
        return None
    code, anchor = found[0]
    if any(area.iou(anchor) < .65 for _, area in found):
        return None
    # Raised arms move the top of a person box above the head. Sample below
    # the measured print instead of treating that upper edge as the shoulders.
    level = y+anchor.y
    lower = image[round(level+.18*box.h):round(level+.275*box.h),
                  round(box.x-.22*box.w):round(box.x+.22*box.w)]
    shorts = tuple(int(v) for v in np.median(cv2.cvtColor(lower, cv2.COLOR_BGR2LAB), axis=(0, 1)))
    return Reading(code, anchor.x+x, anchor.y+y, box.h, light, base, shorts, len(found))


@dataclass(frozen=True)
class Print:
    code: tuple[str, str]
    light: bool
    top: float
    shorts: tuple[float, ...]
    frames: tuple[int, ...]


def consensus_print(items: list[tuple[int, Reading]], base: Fraction) -> Print | None:
    """One vote per frame. Reject stationary signs, contradictory or one-sided readings."""
    if len(items) < 3 or len({(p.code, p.light) for _, p in items}) != 1:
        return None
    items = sorted(dict(items).items())
    if (len(items) < 3 or (items[-1][0]-items[0][0])*base < .11 or
            sum(p.votes > 1 for _, p in items) < 2 or
            not any(min(t-items[0][0], items[-1][0]-t)*base >= .04 for t, _ in items)):
        return None
    marks = [p for _, p in items]
    if max(np.ptp([p.x for p in marks]), np.ptp([p.y for p in marks])) < .038*median(p.height for p in marks):
        return None
    tones = tuple(float(x) for x in np.median([p.shorts for p in marks], axis=0))
    return Print(marks[0].code, marks[0].light, median(p.top for p in marks), tones,
                 tuple(t for t, _ in items))


def compatible(a: Print, b: Print) -> bool:
    """A repeated print alone is insufficient. Require compatible upper and lower garments."""
    if a.code != b.code or a.light != b.light or abs(a.top-b.top) > 42:
        return False
    if (abs(a.shorts[0]-b.shorts[0]) > 52 or
            np.linalg.norm(np.subtract(a.shorts[1:], b.shorts[1:])) > 16):
        return False
    # Both views must show a distinct second garment, with the same contrast polarity.
    first, second = a.shorts[0]-a.top, b.shorts[0]-b.top
    return min(abs(first), abs(second)) >= 40 and first*second > 0
