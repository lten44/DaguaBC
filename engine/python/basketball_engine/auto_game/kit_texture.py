"""Local checks for a coloured print on light fabric and separate lower garments.

No digit is guessed. An oriented comparison is required in both directions
and again against a larger independent view. Descriptors stay in memory.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np

from .tracks import Person
from .vision import Box


@dataclass(eq=False)
class View:
    pts: int
    person: Person
    box: Box
    light: float
    dark: float
    ink: float
    peak: float
    trim: float
    edge: tuple | None
    center: tuple
    pattern: np.ndarray | None
    occluder: str | None = None

    @property
    def printed(self):
        return (self.ink > .18 and self.peak > .60 and self.light > .46 and self.dark > .60
                and self.trim > .15 and self.box.conf > .38)

    @property
    def opponent(self):
        # Keep weak measurements too. A colour contender need not have
        # a complete view of either the shorts or the shoulders.
        return self.light > .34 and self.ink > .14 and self.peak > .60 and self.dark > .35

    @property
    def cuffs(self):
        # The only pixels used here are from shorts to shoes.
        if not self.edge:
            return False
        columns, seam, foot, shade = self.edge
        return columns >= 11 and 27 <= seam <= 51 and foot >= 5 and shade <= 54


def hue_at(image, point, d):
    frame = cv2.getRectSubPix(image, (round(1.42*d), round(1.50*d)), point)
    hi, lo = frame.max(2), frame.min(2)
    hue = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[:, :, 0].astype(np.int16)
    valid = (lo >= 49) & (hi > 86) & (hi < 204) & (hi-lo > 16) & (hi-lo < 73)
    hist = np.bincount(hue[valid], minlength=180)
    votes = np.convolve(np.tile(hist, 3), np.ones(19), mode="same")[180:360]
    if votes.max() < .22*d*d:
        return None
    peak = int(np.argmax(votes))
    delta = (hue-peak+90) % 180-90
    return float((np.median(delta[valid & (abs(delta) <= 9)]) + peak) % 180)


def signal(tile, target):
    lo, hi = tile.min(2), tile.max(2)
    hue = cv2.cvtColor(tile, cv2.COLOR_BGR2HSV)[:, :, 0].astype(np.int16)
    diff = np.minimum(abs(hue-target), 180-abs(hue-target))
    ink = (lo >= 49) & (hi > 86) & (hi < 201) & (hi-lo > 16) & (hi-lo < 73) & (diff < 15)
    shade = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return cv2.GaussianBlur(ink.astype(np.float32), (3, 3), .7)*np.clip((170-shade)/93, .05, 1.)


def _trim(image, box):
    """Independent, print-blind checks at trouser cuffs and shoe boundaries."""
    if box.b > len(image) or min(box.x, image.shape[1]-box.x) < box.h*.21:
        return None
    crop = cv2.getRectSubPix(image, (round(.42*box.h), round(.64*box.h)), (box.x, box.b-.32*box.h))
    roi = cv2.resize(crop, (64, 96))
    lo, hi = roi.min(2), roi.max(2)
    pale, dark = (lo > 89) & (hi-lo < 53), (hi < 71) & (hi-lo < 35)

    def mean(mask, height):
        return cv2.boxFilter(mask.astype(np.float32), -1, (5, height), borderType=cv2.BORDER_CONSTANT)

    boundary = (mean(dark, 13)[16:63, 12:52] > .76) & (mean(pale, 5)[25:72, 12:52] > .71)
    columns = boundary.any(axis=0)
    if not columns.any():
        return None
    levels = boundary.argmax(axis=0)[columns]+16
    shoe = (mean(dark, 6)[61:88] > .58) & (mean(pale, 5)[68:95] > .67)
    tone = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)[15:43, 25:39]
    return int(columns.sum()), float(np.median(levels)), int(shoe.any(axis=0).sum()), float(np.median(tone))


def read(image, person, box, pts, target):
    if (box.t+.11*box.h < 0 or box.t+.86*box.h >= len(image) or box.x-.20*box.h < 0
            or box.x+.20*box.h >= image.shape[1] or box.h < 67 or not .13 < box.w/box.h < .95):
        return None
    # A loose crop from shoulders to knees, independent of arm height.
    chip = cv2.getRectSubPix(image, (round(.40*box.h), round(.72*box.h)), (box.x, box.t+.50*box.h))
    tile = cv2.resize(chip, (64, 116))
    lo, hi = tile.min(2), tile.max(2)
    hue = cv2.cvtColor(tile, cv2.COLOR_BGR2HSV)[:, :, 0].astype(np.int16)
    diff = np.minimum(abs(hue-target), 180-abs(hue-target))
    white = (lo >= 94) & (hi-lo < 42) & (tile[:, :, 2].astype(np.int16)-tile[:, :, 0] < 19)
    ink = (lo >= 49) & (hi > 86) & (hi < 201) & (hi-lo > 16) & (hi-lo < 73) & (diff < 15)
    black = (hi < 65) & (hi-lo < 28)

    def rolling(mask, n, radius=11):
        v = mask[:, 32-radius:32+radius].mean(axis=1)
        return np.convolve(v, np.ones(n)/n, mode="valid")

    cuts = np.arange(35, 92)
    seam = cuts[np.argmax(rolling(white, 13)[cuts-13]*rolling(black, 13)[cuts])]
    light = white[seam-32:seam, 21:43].mean()
    dark = black[seam:seam+18, 21:43].mean()
    trim = rolling(white, 7, 15)[seam+10:seam+38].max()
    accent = ink[max(0, seam-52):seam-8, 18:46].mean()
    peak = cv2.boxFilter(ink[:seam, 10:54].astype(np.float32), -1, (19, 14),
                         borderType=cv2.BORDER_CONSTANT).max()
    score = cv2.boxFilter(ink.astype(np.float32), -1, (23, 19), borderType=cv2.BORDER_CONSTANT)
    y, x = np.unravel_index(score[10:58, 18:47].argmax(), (48, 29))
    x, y = int(x)+18, int(y)+10
    mid = box.x+(x-32)*box.h/160, box.t+(.14+y/161)*box.h
    result = View(pts, person, box, light, dark, accent, peak, trim, None, mid, None)
    # Independent evidence for a DIFFERENT visible garment. A pale shirt
    # can also be a blocker if the shorts are visibly coloured, not dark.
    chest = tile[19:55, 16:48]
    shorts = tile[75:87, 16:48]
    floor, top = shorts.min(2), shorts.max(2)
    tint = ((floor >= 57) & (top-floor >= 12) & (top-floor <= 60) &
            (shorts[:, :, 2].astype(np.int16)-shorts[:, :, 0] >= 12) & (top <= 161))
    if (chest.max(2) < 70).mean() > .35 and (top < 70).mean() > .51:
        result.occluder = "dark_top"
    elif (chest.max(2) < 70).mean() < .16 and tint.mean() > .45 and (top < 70).mean() < .33:
        result.occluder = "tinted_shorts"
    if result.printed or result.opponent or box.conf > .38:
        result.edge = _trim(image, box)
    if result.printed:
        shade = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY).astype(np.float32)
        weighted = cv2.GaussianBlur(ink.astype(np.float32), (3, 3), .7)*np.clip((170-shade)/93, .05, 1.)
        result.pattern = cv2.getRectSubPix(weighted, (42, 38), (x, y))
    return result


def _forms(pattern):
    for roll in (-18, -9, 0, 9, 18):
        for scale in (.85, 1., 1.15):
            for skew in (-.25, 0., .25):
                transform = cv2.getRotationMatrix2D((20.5, 18.5), roll, scale)
                transform[0, 1] += skew
                transform[0, 2] -= 18.5*skew
                yield cv2.warpAffine(pattern, transform, (42, 38))[7:31, 7:35]


def _score(a, b):
    image = a.copy()
    image[:, :7] = image[:, -7:] = 0
    return max(float(cv2.matchTemplate(image, form, cv2.TM_CCOEFF_NORMED)[3:-3, 3:-3].max())
               for form in _forms(b))


def _shape(x, y):
    if x is None or y is None or min(x.std(), y.std()) < .12:
        return False
    left = _score(x, y)
    if left < .73:
        return False
    right = _score(y, x)
    return right >= .73 and left+right-_score(x, y[:, ::-1])-_score(y, x[:, ::-1]) >= .10


def _three(links):
    # Three disjoint observations, not one strong pose used three times.
    return next((trial for trial in combinations(links, 3)
                 if all(len(set(side)) == 3 for side in zip(*trial))), None)


def confirm(views, base, check, start, end):
    if len(views) < 9 or any(a.pts >= b.pts for a, b in zip(views, views[1:])):
        return None
    a, b = views[0], views[-1]
    left = [v for v in views if (v.pts-a.pts)*base <= .56]
    right = [v for v in views if (b.pts-v.pts)*base <= .56]
    mid = [v for v in views if min(v.pts-a.pts, b.pts-v.pts)*base >= 1.2
           and v.person.occlusion < .14 and v.box.h >= 1.24*max(a.box.h, b.box.h)]
    if min(len(left), len(right), len(mid)) < 3:
        return None
    # Establish the independent comparison interval before looking at any
    # match. No cherry-picking a few similar frames from a long gallery.
    spans = []
    for v in mid:
        if not spans or (v.pts-spans[-1][-1].pts)*base > .22:
            spans.append([])
        spans[-1].append(v)
    stable = [span for span in spans if (span[-1].pts-span[0].pts)*base >= .30]
    if len(stable) != 1:
        return None
    mid, = stable
    legs = [[v for v in part if v.cuffs] for part in (left, mid, right)]
    if any(len(rows) < 3 or (rows[-1].pts-rows[0].pts)*base < .09 for rows in legs):
        return None
    measurements = np.array([np.median([v.edge for v in rows], axis=0) for rows in legs])
    if np.ptp(measurements[:, 1]) > 11 or np.ptp(measurements[:, 3]) > 22:
        return None
    if not _shape(start, end):
        return None
    # Bound direct comparisons. Selection uses time and scale only.
    pairs = []
    for v in left[:17]:
        check()
        pairs.extend((v, w) for w in right[-17:] if _shape(v.pattern, w.pattern))
    if not _three(pairs):
        return None
    checks, anchored = [], []
    members = {q for pair in pairs for q in pair}
    sample = np.linspace(0, len(mid)-1, min(len(mid), 22), dtype=int)
    for i in sample:
        v = mid[i]
        check()
        accepts = {q for q in members if _shape(v.pattern, q.pattern)}
        triple = _three([(u, w) for u, w in pairs if u in accepts and w in accepts])
        if triple:
            checks.append([v.pts, [[u.pts, w.pts] for u, w in triple]])
            if _shape(start, v.pattern) and _shape(end, v.pattern):
                anchored.append(v)
    checks.sort()
    if len(checks) < 3 or 2*len(checks) <= len(sample) or (checks[-1][0]-checks[0][0])*base < .21:
        return None
    # The two exact release patterns and the separate lower-body evidence
    # must support the same middle views and match at both ends.
    matches = {t: rows for t, rows in checks}
    attached = [v.pts for v in anchored if v.cuffs and any(
        u in {q.pts for q in legs[0]} and w in {q.pts for q in legs[2]}
        for u, w in matches[v.pts])]
    if len(anchored) < 3 or len(attached) < 2 or (attached[-1]-attached[0])*base < .10:
        return None
    return dict(matches=checks, exact=[v.pts for v in anchored], joint=attached,
                inspected=[mid[i].pts for i in sample], cuffs=[[v.pts for v in rows] for rows in legs],
                hem=measurements.round(2).tolist())
