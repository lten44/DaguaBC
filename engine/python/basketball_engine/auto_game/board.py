"""Short-gap support and optional grouping of stationary hoop fragments.

Compare the rigid part of a backboard at fixed image coordinates. Never warp
through camera motion, synthesize a detector sample or fill the space between
two reacquired tracks. Patches live only in the current scan.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .vision import Box


def _paint(image: np.ndarray) -> np.ndarray:
    b, g, r = cv2.split(image.astype(np.int16))
    return np.minimum(r-g, r-b) > 26


@dataclass(frozen=True, eq=False)
class Board:
    pts: int
    x: int
    top: int
    half: int
    gray: np.ndarray
    paint: np.ndarray | None = None

    @classmethod
    def capture(cls, image: np.ndarray, box: Box, pts: int):
        x, y, d = round(box.x), round(box.t), round(1.25*box.w)
        h, w = image.shape[:2]
        if (not 16 <= d <= 128 or y < d or x-d < 0 or x+d > w or y+d//3 > h):
            return None
        crop = image[y-d:y+d//3, x-d:x+d]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        if gray[:d].std() < 12:
            return None
        return cls(pts, x, y, d, gray, _paint(crop))

    def _crop(self, left, right, above, below):
        x, y = self.x-self.half, self.top-self.half
        return self.gray[above-y:below-y, left-x:right-x]

    def compare(self, other: Board) -> dict | None:
        d = min(self.half, other.half)
        if (max(self.half, other.half) > 1.22*d or abs(self.x-other.x) > .14*d or
                abs(self.top-other.top) > .14*d):
            return None
        l = max(self.x-self.half, other.x-other.half)
        r = min(self.x+self.half, other.x+other.half)
        top = max(self.top-self.half, other.top-other.half)
        bottom = min(self.top, other.top)
        a, b = (p._crop(l, r, top, bottom) for p in (self, other))
        # Require support on both sides of the central square. A player or
        # ball filling the rectangle cannot supply a high score on one side.
        if min(a.std(), b.std()) < 12:
            return None
        score = float(cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0])
        loss = float((cv2.absdiff(a, b) > 16).mean())
        if score < .93 or loss > .12:
            return None
        sides = []
        for j in (slice(None, d//2), slice(-d//2, None)):
            u, v = a[:, j], b[:, j]
            if min(u.std(), v.std()) < 6 or np.mean(cv2.absdiff(u, v) > 18) > .18:
                return None
            sides.append(float(cv2.matchTemplate(u, v, cv2.TM_CCOEFF_NORMED)[0, 0]))
        if min(sides) < .84:
            return None
        return dict(pts=other.pts, reference=self.pts, similarity=round(score, 4),
                    changed=round(loss, 4), sides=[round(s, 4) for s in sides])

    def support(self, image, box, pts):
        """Additionally verify exposed shoulders on both sides of the rim."""
        now = self.capture(image, box, pts)
        if now is None:
            return None
        proof = self.compare(now)
        if not proof:
            return None
        lower = min(self.top+self.half//3, now.top+now.half//3)
        upper = max(self.top, now.top) - self.half//8
        if lower-upper < .23*self.half:
            return None
        offset = 3*self.half//4
        shoulders = []
        for x in (self.x-offset, self.x+offset):
            l = max(x-self.half//4, self.x-self.half, now.x-now.half)
            r = min(x+self.half//4, self.x+self.half, now.x+now.half)
            a, b = (p._crop(l, r, upper, lower) for p in (self, now))
            if min(a.std(), b.std()) < 6 or np.mean(cv2.absdiff(a, b) > 20) > .14:
                return None
            score = float(cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0])
            if score < .90:
                return None
            shoulders.append(round(score, 4))
        proof["shoulders"] = shoulders
        return proof

    def one_rim(self, image: np.ndarray, primary: Box, small: Box, ball: Box):
        """Demand one exposed painted rim and a registered board outside the measured ball.

        Deliberately unavailable on unpainted, featureless or moving structures.
        A second horizontal edge in the earlier, unobscured view is a veto.
        """
        h, w = image.shape[:2]
        cx, cy, span = primary.rim(w, h)
        u, v, d = small.rim(w, h)
        if (self.paint is None or span < 20 or d < 10 or abs(cx-self.x) > .1*span
                or abs(primary.t-self.top) > .1*span or abs(self.half-1.25*span) > .19*span):
            return None
        left, top = self.x-self.half, self.top-self.half
        now = image[top:top+self.gray.shape[0], left:left+self.gray.shape[1]]
        if now.shape[:2] != self.gray.shape:
            return None
        # Check where the putative second rim would sit before the ball arrived.
        l, r = round(u-.46*d)-left, round(u+.46*d)-left
        t = round(v-.21*d)-top
        b = min(round(v+.15*d), round(cy-.19*span))-top
        if not (0 <= l < r <= now.shape[1] and 0 <= t < b <= now.shape[0] and b-t >= 4):
            return None
        patch = self.gray[t:b, l:r].astype(np.int16)
        if (self.paint[t:b, l:r].mean(1).max() > .38 or
                (np.abs(patch[2:]-patch[:-2]) > 18).mean(1).max() > .39):
            return None
        # Compare the same pixels on both outer sides. Exclude the moving
        # ball, not the surrounding fixed rectangle or any second fixture.
        gray = cv2.cvtColor(now, cv2.COLOR_BGR2GRAY)
        yy, xx = np.indices(gray.shape)
        dx, dy = xx+left-cx, yy+top-cy
        good = (xx+left-ball.x)**2+(yy+top-ball.y)**2 > (.7*max(ball.w, ball.h))**2
        visible = good & (dy < -.20*span)
        scores = []
        for region in (visible, visible & (dx < -.57*span), visible & (dx > .57*span)):
            if region.sum() < .31*span**2:
                return None
            a, z = self.gray[region], gray[region]
            if min(a.std(), z.std()) < 6 or (cv2.absdiff(a, z) > 19).mean() > .10:
                return None
            scores.append(float(cv2.matchTemplate(a, z, cv2.TM_CCOEFF_NORMED)[0, 0]))
        if min(scores) < .91:
            return None
        x = dx[0]
        band = (dy[:, 0] >= -.23*span) & (dy[:, 0] <= .1*span)
        if band.sum() < 4:
            return None
        common = (self.paint & _paint(now))[band]
        sides = []
        for sign in (-1, 1):
            side = (x*sign >= .28*span) & (x*sign <= .46*span)
            if side.sum() < 3:
                return None
            sides.append(common[:, side].mean(1))
        exposed = int((np.minimum(*sides) >= .60).sum())
        if exposed < max(2, round(.05*span)):
            return None
        return dict(reference=self.pts, exposed_rows=exposed, structure=[round(p, 4) for p in scores])

    def cleared(self, image: np.ndarray, small: Box, ref: Box) -> bool:
        """Check that the region occupied by the extra rim has cleared in a later frame."""
        h, w = image.shape[:2]
        x, y, width = small.rim(w, h)
        a, b = round(x-.44*width), round(x+.44*width)
        top, bottom = round(y-.26*width), min(round(y+.18*width), round(ref.t))
        if not (0 <= top < bottom <= h and 0 <= a < b <= w):
            return False
        template = self._crop(a, b, top, bottom)
        now = cv2.cvtColor(image[top:bottom, a:b], cv2.COLOR_BGR2GRAY)
        if min(now.shape) < 4 or template.shape != now.shape:
            return False
        return float((cv2.absdiff(template, now) > 16).mean()) < .09


def same_boards(hoops, moving: set[int]) -> dict:
    """Display-only suggestions. Reject overlapping tracks and non-clique bridges."""
    candidates = [h for h in hoops if h.board is not None and h.epoch not in moving
                  and h.reliable and h.samples >= 3 and not h.conflicts and h.reference is None]
    edges = {h.key: {} for h in candidates}
    for i, a in enumerate(candidates):
        for b in candidates[i+1:]:
            if a.epoch != b.epoch or a.verified >= b.first:
                continue
            proof = a.board.compare(b.board)
            if proof:
                edges[a.key][b.key] = edges[b.key][a.key] = proof
    result = {}
    for name, neighbors in edges.items():
        if not neighbors:
            continue
        keys = set(neighbors) | {name}
        if any(set(edges[k]) | {k} != keys for k in neighbors):
            continue
        first = min(keys, key=lambda k: int(k[1:]))
        result[name] = dict(id=first, links=neighbors)
    return result
