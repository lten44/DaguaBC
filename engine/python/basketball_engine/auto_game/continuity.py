"""Bounded, direct evidence of the same visible body between two releases."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from .appearance import distance
from .groups import Entry
from .tracks import Person, Scene, associate


@dataclass
class Anchor:
    entry: Entry
    hoop: str
    pts: int
    body: Person
    scenes: list[Scene]


def eligible(a: Anchor, b: Anchor, coverage: list[dict], base: Fraction) -> bool:
    if (a.hoop != b.hoop or a.entry.epoch != b.entry.epoch
            or a.entry.batch == b.entry.batch or not 0 < (b.pts-a.pts)*base <= 9.
            or b.scenes[0].pts <= a.scenes[-1].pts+1 or (b.scenes[0].pts-a.scenes[-1].pts)*base > 6.):
        return False
    through = a.pts
    for row in coverage:
        if row["end"] <= through:
            continue
        if (row["start"] > through or row["state"] != "sampled" or a.hoop not in row["hoops"]
                or row["epoch"] != a.entry.epoch):
            return False
        through = row["end"]
        if through > b.pts:
            return True
    return False


def _aligned(scenes, base, first: Person, *, backwards=False, velocity=True, joint=False):
    seq = [Scene(-s.pts, s.people, [], s.rim) for s in reversed(scenes)] if backwards else scenes
    tracks = associate(seq, base, joint=joint, velocity=velocity)
    key = next((i for i, p in tracks.at[seq[0].pts].items() if p is first), None)
    if key is None or any((s.pts, key) in tracks.ambiguous for s in seq):
        return []
    bodies = [tracks.at[s.pts].get(key) for s in seq]
    return bodies[::-1] if backwards else bodies


def continuity(scenes: list[Scene], base: Fraction, first: Person, last: Person) -> dict | None:
    """All four passes must use the very same original boxes, without filling a missing frame."""
    if len(scenes) < 9 or not 0 < (scenes[-1].pts-scenes[0].pts)*base <= 9.:
        return None
    if any(not 0 < (r.pts-l.pts)*base <= .105 for l, r in zip(scenes, scenes[1:])):
        return None
    bodies = _aligned(scenes, base, first, joint=True)
    if not bodies or bodies[-1] is not last or any(p is None for p in bodies):
        return None
    for ref in (_aligned(scenes, base, first),
                _aligned(scenes, base, last, backwards=True, joint=True),
                _aligned(scenes, base, first, velocity=False)):
        if len(ref) != len(bodies) or any(p is not q for p, q in zip(bodies, ref)):
            return None
    previous = None
    seen, clean, overlaps = None, 0, []
    for s, body in zip(scenes, bodies):
        box = body.box
        if (box.conf < .35 or body.occlusion > .12 or
                any(other is not body and other.box.conf >= .22 and box.iou(other.box) > .14
                    for other in s.people)):
            return None
        if previous is not None:
            scale = min(box.h, previous.h)
            overlaps.append(box.iou(previous))
            if (overlaps[-1] < .46 or abs(box.x-previous.x) > .22*scale or
                    abs(box.b-previous.b) > .28*scale or max(box.h, previous.h) > 1.36*scale):
                return None
        previous = box
        if body.look is not None:
            if seen is not None and ((s.pts-seen[0])*base > .18 or distance(seen[1], body.look) > .37):
                return None
            seen = (s.pts, body.look)
            clean += 1
    if first.look is None or last.look is None or clean < .8*len(scenes):
        return None
    return dict(start=scenes[0].pts, end=scenes[-1].pts, frames=len(scenes), appearance_frames=clean,
                min_overlap=round(min(overlaps), 3))
