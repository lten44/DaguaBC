"""Disambiguate a ball-sized one-frame extra rim in a stable, verifiable board.

Do not resolve an ambiguous pair by detector score. A possible alias stays
on the review record. A later unobstructed measurement is required before
a nearby physical passage may be promoted.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot
from statistics import median

from .vision import Box


@dataclass
class Check:
    pts: int
    ref: Box
    small: Box
    evidence: dict
    reads: list[tuple[Box, Box]]
    resolved: int | None = None
    disputed: bool = False

    def export(self, sx, sy):
        def raw(box):
            return [*box.scale(sx, sy).rounded(), round(box.conf, 4)]
        return dict(pts=self.pts, resolved=self.resolved, disputed=self.disputed,
                    raw=raw(self.small), reference_box=raw(self.ref), **self.evidence,
                    scales=[dict(size=n, hoop=raw(h), ball=raw(b))
                            for n, (h, b) in zip((320, 512), self.reads)])

    def later(self, frame, boxes, board, base, moving):
        dt = (frame.pts-self.pts)*base
        if self.disputed or self.resolved is not None or dt <= 0:
            return
        z = self.ref
        near = [b for b in boxes if b.distance(z) <= 1.25*z.w]
        if moving or dt > 1.12 or len(near) > 1:
            self.disputed = True
            return
        if len(near) != 1 or dt < .21:
            return
        now, = near
        if (now.conf < .54 or abs(now.x-z.x) > .11*z.w or abs(now.t-z.t) > .12*z.w
                or not .81 <= now.w/z.w <= 1.23 or not board.support(frame.image, now, frame.pts)):
            return
        # The upper structure must reappear. A second rim behind the ball
        # or a coloured patch that never clears is not a transient alias.
        if board.cleared(frame.image, self.small, z):
            self.resolved = frame.pts


def _confirm(frame, ref, small, model):
    h, w = frame.image.shape[:2]
    x, y, _ = small.rim(w, h)
    focus = ref.focus(w, h)
    reads = []
    for size in (320, 512):
        balls, hoops = model.objects(frame.image, focus, size=size)
        seen = [p for p in hoops if p.conf >= .24 and p.distance(ref) < 1.45*ref.w]
        nearby = [p for p in balls if p.conf >= .16 and abs(p.x-ref.x) < 1.5*ref.w
                  and abs(p.y-ref.t) < 1.45*ref.w]
        if len(seen) != 1 or len(nearby) != 1:
            return None
        hoop, ball = seen[0], nearby[0]
        if (hoop.conf < .52 or abs(hoop.x-ref.x) > .11*ref.w or abs(hoop.t-ref.t) > .11*ref.w
                or not .85 <= hoop.w/ref.w <= 1.18 or hoop.iou(ref) < .63 or ball.conf < .55
                or not .33 <= ball.w/ref.w <= .68 or not .67 <= ball.h/ball.w <= 1.48
                or hypot(x-ball.x, y-ball.y) > .29*ball.w or not .72 <= ball.w/small.w <= 1.35):
            return None
        reads.append((hoop, ball))
    if reads[0][0].iou(reads[1][0]) < .70 or reads[0][1].iou(reads[1][1]) < .60:
        return None
    return reads


def check_extra(frame, boxes, active, model, base, moving):
    """Isolate a ball alias only with dual local observations in a stationary shot."""
    rejected = []
    for hoop in active:
        if hoop.checks:
            hoop.checks[-1].later(frame, boxes, hoop.board, base, moving)
        if (moving or len(boxes) < 2 or hoop.board is None or hoop.reference is not None or
                (hoop.checks and hoop.checks[-1].resolved is None) or
                hoop.samples < 4 or hoop.conflicts or (frame.pts-hoop.seen)*base > .57 or
                any(q is not hoop and q.box.distance(hoop.box) <= 1.65*max(q.box.w, hoop.box.w)
                    for q in active)):
            continue
        observed = [b for _, b in hoop.observations[-4:]]
        if median(p.conf for p in observed) < .60:
            continue
        ref = Box(*(median(c) for c in zip(*(p.xyxy for p in observed))),
                  conf=median(p.conf for p in observed))
        near = [b for b in boxes if b.distance(ref) < 1.25*ref.w]
        if len(near) != 2:
            continue
        big, small = sorted(near, key=lambda b: -b.conf)
        if (big.conf < .58 or small.conf >= .47 or big.conf-small.conf < .18 or
                big.iou(ref) < .55 or big.iou(small) < .16 or not .41 <= small.w/ref.w <= .76
                or abs(small.x-ref.x) > .34*ref.w or small.t > ref.t-.18*ref.w):
            continue
        reads = _confirm(frame, ref, small, model)
        if not reads:
            continue
        proof = hoop.board.one_rim(frame.image, ref, small, reads[-1][1])
        if proof:
            hoop.checks.append(Check(frame.pts, ref, small, proof, reads))
            rejected.append(small)
    return [b for b in boxes if b not in rejected]


def verify_passages(events, maps, video):
    """Never turn unresolved extra structures or discrepant ball paths into strong events."""
    for e in events:
        if e["result"] != "likely":
            continue
        h = maps[e["hoop"]]
        for check in h.get("rim_checks", ()):
            dt = abs((e["pts"]-check["pts"])*video.base)
            if dt > 1.1:
                continue
            if check["resolved"] is None or check["disputed"]:
                e.update(reason="competing_hoop", result="review")
                break
            if dt > .28:
                continue
            source = Box(*check["scales"][-1]["ball"])
            observed = next((p for p in e["path"] if p[0] == check["pts"]), None)
            pos = next((b for t, *b in h["roi_updates"] if t == check["pts"]), None)
            if observed is None or pos is None or not e.get("passage"):
                e.update(reason="competing_hoop", result="review")
                break
            x, y, w = Box(*pos).rim(video.width, video.height)
            if (observed[4] < .24 or not .76 <= w*observed[3]/source.w <= 1.35
                    or hypot(x+w*observed[1]-source.x, y+w*observed[2]-source.y) > .25*source.w):
                e.update(reason="competing_hoop", result="review")
                break
