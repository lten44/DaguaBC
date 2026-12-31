"""Face-free appearance comparison within a single game. No learned identity database."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from statistics import median

import cv2
import numpy as np

from .imprint import read_print
from .tracks import Person, Tracks
from .vision import Box


def obstruction(box: Box, others: list[Box]) -> float:
    """Fraction of the clothing crop obscured, conservatively treating either overlap as foreground."""
    x, y, w, h = box.x, box.t, box.w, box.h
    left, right = x-.31*w, x+.31*w
    top, bottom = y+.23*h, y+.74*h
    overlaps = (max(0., min(right, o.r)-max(left, o.l)) * max(0., min(bottom, o.b)-max(top, o.t))
                for o in others if o is not box and o.conf >= .22)
    return min(1., sum(overlaps) / ((right-left)*(bottom-top)))


def _histogram(values: np.ndarray, bins: int):
    scaled = np.clip(values.astype(np.float32) * ((bins-1)/255.), 0., bins-1.)
    index = scaled.astype(int)
    alpha = scaled-index
    density = (np.bincount(index, weights=1-alpha, minlength=bins) +
               np.bincount(np.minimum(bins-1, index+1), weights=alpha, minlength=bins))
    return np.sqrt(density / len(index))


def _fabric(lab, hsv):
    bright, a, b = lab.reshape(-1, 3).astype(np.float32).T
    saturation = hsv[:, :, 1].ravel()
    return np.concatenate([_histogram(bright, 12)*.60, _histogram((a-128)*3.1+128, 13)*.49,
                           _histogram((b-128)*3.1+128, 13)*.49, _histogram(saturation, 8)*.40])


def _patch(image: np.ndarray, box: Box):
    """Normalized, softly binned torso and shorts colors. Ignore head, periphery and background."""
    if (box.h < 48 or box.w < 16 or box.l < 0 or box.t < 0 or
            box.r > image.shape[1] or box.b > image.shape[0] or not .14 < box.w/box.h < .88):
        return None
    left, right = round(box.x-.27*box.w), round(box.x+.27*box.w)
    top, bottom = round(box.t+.23*box.h), round(box.t+.75*box.h)
    cut = cv2.resize(image[top:bottom, left:right], (16, 32), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(cut, cv2.COLOR_BGR2LAB), cv2.cvtColor(cut, cv2.COLOR_BGR2HSV)


def panels(image: np.ndarray, box: Box) -> np.ndarray | None:
    """Separate halves of shirt and trousers. Do not pool two overlapping people."""
    patch = _patch(image, box)
    if patch is None:
        return None
    lab, hsv = patch
    rows = np.stack([_fabric(lab[a:b, x:x+8], hsv[a:b, x:x+8])
                     for a, b in ((0, 10), (18, 32)) for x in (0, 8)]).astype(np.float32)
    return rows / np.linalg.norm(rows, axis=1)[:, None]


def clothes(image: np.ndarray, box: Box) -> np.ndarray | None:
    patch = _patch(image, box)
    if patch is None:
        return None
    lab, hsv = patch
    blocks = []
    for low, high, mass in ((0, 10, .39), (10, 18, .28), (18, 32, .33)):
        blocks.append(_fabric(lab[low:high], hsv[low:high]) * (mass**.5))
    feature = np.concatenate(blocks).astype(np.float32)
    return feature / np.linalg.norm(feature)


def describe(image, boxes: list[Box], *, print_rivals: list[Box] | None = None) -> list[Person]:
    people = []
    for box in boxes:
        occ = obstruction(box, boxes)
        look = clothes(image, box) if box.conf >= .36 and occ < .18 else None
        marking = None
        if look is not None and print_rivals is not None and occ < .155:
            # A competing partial box may have been suppressed by overlap
            # filtering. Ignore only a tightly repeated measurement.
            others = [b for b in print_rivals if b is not box and box.iou(b) < .83]
            marking = read_print(image, box, others)
        people.append(Person(box, look, occ, marking))
    return people


@dataclass(frozen=True)
class Sample:
    pts: int
    box: Box
    look: np.ndarray


def sample(tracks: Tracks, key: int, t: int, base: Fraction, *, count=5,
           allowed: frozenset[int] | None = None, spacing=.096) -> list[Sample]:
    """Diverse, unoccluded observations, not five copies of one pose."""
    clean = []
    for p, person in tracks.traces[key].points.items():
        if allowed is not None and p not in allowed:
            continue
        if (person.look is None or (p, key) in tracks.ambiguous or not -.95 <= (p-t)*base <= .63
                or person.occlusion > .155 or person.box.conf < .4):
            continue
        weight = person.box.conf - person.occlusion - .13 * abs(float((p-t)*base))
        clean.append((weight, p, person))
    result = []
    for _, p, person in sorted(clean, reverse=True):
        if all(abs(p-s.pts)*base >= spacing for s in result):
            result.append(Sample(p, person.box, person.look))
            if len(result) == count:
                break
    return result


def accent(samples):
    """A repeatable color contrast between shorts and top, for display only.

    Recover the first moments of the softly binned Lab observations. The
    histogram stores square roots, and per-section normalization removes
    fabric weights. Do not compare a single colorful patch or a neutral kit.
    """
    if len(samples) < 4 or any(s.look.shape != (3*46,) for s in samples):
        return None
    cloth = np.stack([s.look for s in samples]).reshape(-1, 3, 46)[:, (0, 2)]**2

    def level(start, stop):
        bins = cloth[:, :, start:stop]
        return (bins @ np.linspace(0., 255., stop-start))/np.maximum(bins.sum(axis=2), 1e-8)

    lab = np.stack((level(0, 12), (level(12, 25)-128)/3.1, (level(25, 38)-128)/3.1), axis=-1)
    center = np.median(lab, axis=0)
    delta = center[1, 1:]-center[0, 1:]
    if np.linalg.norm(delta) < 8 or np.linalg.norm(center[1, 1:]) < 10:
        return None
    # Repeated accent on the lower garment and a stable, distinct upper.
    match = ((np.linalg.norm(lab[:, 1, 1:]-center[1, 1:], axis=1) <= 7)
             & (np.linalg.norm(lab[:, 0, 1:]-center[0, 1:], axis=1) <= 6)
             & (np.abs(lab[:, :, 0]-center[:, 0]).max(axis=1) <= 36))
    if match.sum() < 3 or match.sum()*2 <= len(lab):
        return None
    return center


def same_accent(a, b):
    if a is None or b is None:
        return False
    da, db = a[1, 1:]-a[0, 1:], b[1, 1:]-b[0, 1:]
    return bool(np.abs(a[:, 0]-b[:, 0]).max() <= 26
                and np.linalg.norm(a[:, 1:]-b[:, 1:], axis=1).max() <= 6.5
                and da @ db >= .9*np.linalg.norm(da)*np.linalg.norm(db))


def distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a-b))


def consensus(samples: list[Sample]) -> np.ndarray | None:
    if len(samples) < 2:
        return None
    matrix = np.stack([s.look for s in samples])
    pairwise = np.linalg.norm(matrix[:, None, :] - matrix[None, :, :], axis=2)
    medoid = int(np.argmin(np.sum(pairwise, axis=1)))
    mask = pairwise[medoid] <= .38
    if int(mask.sum()) <= len(samples)/2:
        return None
    mean = matrix[mask].mean(axis=0)
    return mean / np.linalg.norm(mean)


def robust_distance(a: list[Sample], b: list[Sample]) -> float | None:
    left, right = consensus(a), consensus(b)
    if left is None or right is None:
        return None
    # One similar frame does not suffice. Both directions must agree.
    return max(distance(left, right), median(distance(x.look, right) for x in a),
               median(distance(x.look, left) for x in b))
