"""Short-lived local observations of a paired shirt print and independent garment trim.

No number recognition, face descriptors or template library. A print alone
never identifies the shooter, and none of these arrays go in a saved report.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np

from .appearance import clothes
from .vision import Box


@dataclass(eq=False)
class Mark:
    center: np.ndarray
    axis: np.ndarray
    size: float
    order: int
    side: int = 0
    hole: float = 0.
    pattern: np.ndarray | None = None
    plain: np.ndarray | None = None
    top: np.ndarray | None = None
    hem: np.ndarray | None = None
    seam: np.ndarray | None = None

    def align(self, image, area, rate):
        a, b, r, z = area
        x, y = self.axis
        rotation = np.array([[y, x], [-x, y]])
        origin = self.center+rotation @ np.array([a, b])*self.size
        transform = np.column_stack((rotation*self.size/rate, origin))
        shape = round((r-a)*rate), round((z-b)*rate)
        return cv2.warpAffine(image, transform, shape, flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)


def _parts(gray, threshold):
    binary = (gray > threshold).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    if len(stats) > 450:
        return
    for i, (x, y, w, h, mass) in enumerate(stats[1:], 1):
        if (not 15 <= h <= 65 or w > 1.35*h or not .06*h*h <= mass <= .65*h*h
                or min(x, y, labels.shape[0]-y-h, labels.shape[1]-x-w) < 4):
            continue
        cut = (labels[y:y+h, x:x+w] == i).astype(np.uint8)
        contours, tree = cv2.findContours(cut, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        holes = sum(tree[0, k, 3] >= 0 and cv2.contourArea(c) > .006*h*h
                    for k, c in enumerate(contours))
        pixels = np.column_stack(np.nonzero(cut))[:, ::-1] + [x, y]
        yield int(holes), pixels


def _layout(gray, threshold):
    # A straight stroke defines an orientation independent of the wider
    # neighbouring loop. Both orders are allowed, never mirror a match.
    parts = list(_parts(gray, threshold))
    for holes, stroke in parts:
        if holes:
            continue
        axis = np.linalg.eigh(np.cov(stroke.T))[1][:, 1]
        axis *= np.sign(axis[1])
        if axis[1] < .76:
            continue
        rotation = np.array([[axis[1], axis[0]], [-axis[0], axis[1]]])
        proj = stroke @ rotation
        a, b = proj.min(axis=0)
        width, height = np.ptp(proj, axis=0)+1
        if not .065 <= width/height <= .34 or len(stroke) < .47*width*height:
            continue
        for count, loop in parts:
            if count != 1 or np.linalg.norm(loop.mean(axis=0)-stroke.mean(axis=0)) > height*1.1:
                continue
            other = loop @ rotation
            u, v = other.min(axis=0)
            w, h = np.ptp(other, axis=0)+1
            if (not .25 < w/h < .99 or max(abs(b-v), abs(b+height-v-h)) > .25*height
                    or not -.13*height <= max(a-u-w, u-a-width) <= .28*height):
                continue
            left, top = min(a, u), min(b, v)
            span, size = max(a+width, u+w)-left, max(b+height, v+h)-top
            if not .54 <= span/size <= 1.1:
                continue
            center = rotation @ np.array([left+span/2, top+size/2])
            yield center, axis, size, span, 1 if u < a else -1


def _trim(mark, image):
    """Find an independently coloured lower panel with a bright sewn edge."""
    panel = mark.align(image, (-1.5, -1.5, 1.5, 3.75), 36)
    lab = cv2.cvtColor(panel, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[:, :, 1:] -= 128
    y, x = np.indices(lab.shape[:2])/36-1.5
    light = lab[:, :, 0]
    zone = (y > -.95) & (y < 1.30) & (abs(x) < .5) & (abs(y) > .6)
    top = np.median(lab[zone], axis=0)
    if top[0] > 85 or np.linalg.norm(top[1:]) < 6:
        return False
    sides = []
    for sign in (-1, 1):
        stripe = (x*sign > .52) & (x*sign < 1.32) & (light > top[0]+75)
        if (stripe.sum(axis=1)[54:123] >= 3).sum() >= 46:
            sides.append(sign)
    if len(sides) != 1:
        return False
    mark.top, mark.side = top, sides[0]
    chroma = lab[:, :, 1:]
    # Blurred legs can look like a second panel. Abstain on warm, dim
    # patches even at the cost of missing a similarly coloured garment.
    other = ((y > 1.65) & (y <= 3.16) & (abs(x) <= 1.06) & (light > 7) & (light < 82)
             & (np.linalg.norm(chroma-top[1:], axis=2) > 10) & ((chroma*top[1:]).sum(axis=2) < 3)
             & (np.linalg.norm(chroma, axis=2) > 4)
             & ~((chroma[:, :, 0] > 0) & (chroma[:, :, 1] > 0)))
    mask = cv2.morphologyEx(other.astype(np.uint8), cv2.MORPH_OPEN, np.ones((4, 4), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    hems, borders = [], []
    for j, (_, _, w, h, n) in enumerate(stats[1:], 1):
        if n < 120 or w < 10 or h < 8:
            continue
        patch = labels == j
        margin = cv2.dilate(patch.astype(np.uint8), np.ones((7, 3), np.uint8), anchor=(1, 6))
        bright = (margin > 0) & ~patch & (light > 91)
        if bright.any(axis=0).sum() >= max(10, .55*w):
            hems.append(np.median(lab[patch], axis=0))
            borders.append(np.column_stack((x[bright], y[bright])))
    if hems and all(np.linalg.norm(a[1:]-b[1:]) < 6 for a, b in combinations(hems, 2)):
        mark.hem = np.median(hems, axis=0)
        u, v = mark.axis
        mark.seam = np.vstack(borders) @ np.array([[v, -u], [u, v]])*mark.size + mark.center
        x, y = mark.seam.T
        if min(x.min(), y.min(), image.shape[1]-x.max(), image.shape[0]-y.max()) < 4:
            return False
    return True


def _read(image, gray, layout):
    center, axis, size, span, order = layout
    if min(center[0], center[1], image.shape[1]-center[0], image.shape[0]-center[1]) < size:
        return None
    mark = Mark(center, axis, size, order)
    # A dark, continuous surround is important when a white shirt crosses.
    local = mark.align(gray, (-.8, -.8, .8, .8), 50)
    ink = local > 90
    middle = np.zeros_like(ink)
    margin = round(25*span/size)
    middle[15:65, 40-margin:40+margin] = True
    collar = (cv2.dilate(middle.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0)
    if ink[collar & ~middle].mean() > .105:
        return None
    if not _trim(mark, image):
        return None
    stamp = cv2.resize(local[15:65, 40-margin:40+margin], (30, 36), interpolation=cv2.INTER_AREA)
    mark.pattern = np.clip((stamp.astype(np.float32)-68)/112, 0., 1.)
    _, _, parts, points = cv2.connectedComponentsWithStats((mark.pattern < .5).astype(np.uint8))
    holes = [cy/36 for (x, y, w, h, area), (_, cy) in zip(parts[1:], points[1:])
             if min(x, y, 30-x-w, 36-y-h) > 0 and area >= 10]
    if len(holes) != 1:
        return None
    mark.hole = float(holes[0])
    # Remove the print itself before querying every player in the gallery.
    patch = mark.align(image, (-1.35, -3.572, 1.35, 5.828), 35)
    y, x = np.indices(patch.shape[:2])/35
    x -= 1.35
    y -= 3.572
    dark = patch[(abs(x) < .61) & (abs(y) < 1.1) & (patch.max(axis=2) < 90)]
    if len(dark) < 600:
        return None
    patch[(abs(x) < .62) & (abs(y) < .56)] = np.median(dark, axis=0)
    mark.plain = clothes(patch, Box(0, 0, patch.shape[1], patch.shape[0], 1))
    return mark


def read(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    groups = []
    for threshold in (124, 135, 111, 145, 155):
        for layout in _layout(gray, threshold):
            center, _, scale, _, code = layout
            for first, votes in groups:
                if (first[-1] == code and np.linalg.norm(first[0]-center) < .15*scale
                        and abs(first[2]-scale) < .18*scale):
                    votes.add(threshold)
                    break
            else:
                groups.append((layout, {threshold}))
    return [m for layout, votes in groups if len(votes) >= 2 and (m := _read(image, gray, layout))]

def compatible(a, b):
    if a.order != b.order or a.side != b.side or abs(a.hole-b.hole) > .07:
        return False
    # Allow a small registration change, no rotation, mirroring or pooling
    # incomplete digits from different exposures.
    pad = cv2.copyMakeBorder(a.pattern, 2, 2, 2, 2, cv2.BORDER_CONSTANT)
    return bool(cv2.matchTemplate(pad, b.pattern, cv2.TM_CCOEFF_NORMED).max() >= .74)
