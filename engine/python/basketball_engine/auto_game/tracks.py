"""Short, game-local tracklets. A temporary track number is never a player's identity."""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from math import log

import numpy as np

from .events import Ball
from .imprint import Reading
from .vision import Box


@dataclass
class Person:
    box: Box
    look: np.ndarray | None = None
    occlusion: float = 0.
    marking: Reading | None = None


@dataclass
class Scene:
    pts: int
    people: list[Person]
    balls: list[Ball]   # pixels in the source plane, not rim widths
    rim: tuple[float, float, float]


@dataclass
class Trace:
    key: int
    points: dict[int, Person] = field(default_factory=dict)
    stopped: bool = False
    look: np.ndarray | None = None
    last: int = 0
    estimate: Box | None = None

    def observe(self, t: int, person: Person) -> None:
        self.last = t
        self.points[t] = person
        # Only a fixed, unoccluded anchor can veto later matches. No recursive self-training.
        if self.look is None and person.look is not None and person.occlusion < .15 and person.box.conf >= .38:
            self.look = person.look

    def predict(self, t: int, base: Fraction) -> Box:
        last = self.points[self.last].box
        for p in reversed(self.points):
            dt = (self.last - p) * base
            if dt > .25:
                break
            if dt >= .075:
                factor = min(1.5, (t - self.last) / (self.last - p))
                old = self.points[p].box
                return last.shift((last.x - old.x) * factor, (last.b - old.b) * factor)
        return last

    def cost(self, p: Person, *, velocity: bool) -> float | None:
        box = p.box
        old = self.points[self.last].box
        ref = self.estimate if self.estimate is not None and velocity else old
        scale = min(ref.h, box.h)
        dx, dy = abs(ref.x - box.x) / scale, abs(ref.b - box.b) / scale
        if dx > .39 or dy > .42 or not .55 < box.h / ref.h < 1.74:
            return None
        overlap = ref.iou(box)
        if not velocity:
            return 1-overlap if overlap > .25 else None
        if overlap < .12 and (dx > .19 or dy > .21):
            return None
        drift = 0.
        if self.look is not None and p.look is not None and p.occlusion < .22:
            drift = float(np.linalg.norm(self.look - p.look))
            if drift > .69:
                return None
        return (.44 * (1-overlap) + .9*dx + .45*dy + .23*abs(log(box.h / ref.h))
                + .25*drift + (1-p.box.conf)*.023)


@dataclass
class Tracks:
    traces: list[Trace] = field(default_factory=list)
    at: dict[int, dict[int, Person]] = field(default_factory=dict)
    ambiguous: set[tuple[int, int]] = field(default_factory=set)
    low_links: int = 0


def assignment(costs: list[list[float]], limit: float) -> dict[int, int]:
    """Minimum cost one-to-one assignment, with one reject option for every row."""
    if not costs:
        return {}
    rows, cols = len(costs), len(costs[0])
    if any(len(line) != cols for line in costs):
        raise ValueError("Ragged association matrix")
    n = cols + rows
    u, v, at, parent = [0.]*(rows+1), [0.]*(n+1), [0]*(n+1), [0]*(n+1)
    for row in range(1, rows+1):
        at[0], j = row, 0
        distance = [float("inf")]*(n+1)
        visited = [False]*(n+1)
        while at[j] != 0:
            visited[j] = True
            i, step, next_col = at[j], float("inf"), 0
            for k in range(1, n+1):
                if visited[k]:
                    continue
                value = (costs[i-1][k-1] if k <= cols else limit) - u[i] - v[k]
                if value < distance[k]:
                    parent[k], distance[k] = j, value
                if distance[k] < step:
                    step, next_col = distance[k], k
            for k in range(n+1):
                if visited[k]:
                    u[at[k]] += step
                    v[k] -= step
                else:
                    distance[k] -= step
            j = next_col
        while j:
            at[j] = at[parent[j]]
            j = parent[j]
    return {at[k]-1: k-1 for k in range(1, cols+1) if at[k] and costs[at[k]-1][k-1] < limit}


def _global(edges, limit):
    if not edges:
        return []
    left, right = sorted({i for _, i, _ in edges}), sorted({j for _, _, j in edges})
    scores = {(i, j): cost for cost, i, j in edges}
    matrix = [[scores.get((i, j), limit+1) for j in right] for i in left]
    links = assignment(matrix, limit)
    return sorted((matrix[r][c], left[r], right[c]) for r, c in links.items())


def associate(scenes: list[Scene], base: Fraction, *, velocity: bool = True, joint: bool = False) -> Tracks:
    """Two confidence passes with mutual uniqueness, optional motion and appearance veto.

    A collision terminates the track instead of propagating a name through an
    unresolved crossing. Low-score detections can extend, never start a track.
    """
    result = Tracks()
    active: list[Trace] = []
    previous = None
    for scene in scenes:
        t, people = scene.pts, scene.people
        if previous is not None and t <= previous:
            raise ValueError("Non-monotonic person observations")
        previous = t
        active = [tr for tr in active if not tr.stopped and (t-tr.last)*base <= .22]
        for tr in active:
            tr.estimate = tr.predict(t, base) if velocity else None
        now = result.at[t] = {}
        used, disputed = set(), set()
        for high in (True, False) if velocity else (True,):
            detections = [j for j, p in enumerate(people) if (p.box.conf >= .30) == high and p.box.conf >= .105]
            edges = sorted((score, i, j) for i, tr in enumerate(active) if tr.key not in now and not tr.stopped
                           for j in detections if (score := tr.cost(people[j], velocity=velocity)) is not None
                           and score < (.72 if high else .52))
            pairs = _global(edges, .72 if high else .52) if joint else edges
            for cost, i, j in pairs:
                tr = active[i]
                if tr.key in now or tr.stopped or j in used or j in disputed:
                    continue
                margin = .021 if joint else .078
                rivals = [(k, m) for value, k, m in edges if (i == k) != (j == m)
                          and active[k].key not in now and m not in used and abs(value-cost) < margin]
                if rivals:
                    for k, m in [(i, j)] + rivals:
                        active[k].stopped = True
                        disputed.add(m)
                    continue
                tr.observe(t, people[j])
                now[tr.key] = people[j]
                used.add(j)
                if not high:
                    result.low_links += 1
        for j, p in enumerate(people):
            if j in used or p.box.conf < .30:
                continue
            tr = Trace(len(result.traces))
            tr.observe(t, p)
            result.traces.append(tr)
            active.append(tr)
            now[tr.key] = p
            if j in disputed or any(p.box.iou(q.box) > .55 for k, q in enumerate(people) if k != j):
                result.ambiguous.add((t, tr.key))
        for key, p in now.items():
            if p.occlusion > .58 or any(p.box.iou(q.box) > .55 for k, q in now.items() if k != key):
                result.ambiguous.add((t, key))
    return result
