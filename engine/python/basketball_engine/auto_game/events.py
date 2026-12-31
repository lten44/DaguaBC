"""Two independent proposal paths. All decisions here describe physical evidence, not scores."""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field, replace
from fractions import Fraction
from math import hypot, log
from statistics import median

import cv2
import numpy as np

from .vision import Box


@dataclass(frozen=True)
class Ball:
    pts: int
    x: float
    y: float
    d: float
    conf: float

    def compact(self) -> list:
        return [self.pts, *(round(v, 4) for v in (self.x, self.y, self.d, self.conf))]


def normalized(pts: int, boxes: list[Box], rim: tuple[float, float, float]) -> list[Ball]:
    """Observed positions in rim widths. Retain weak observations for continuity only."""
    x, y, w = rim
    result = []
    for box in sorted(boxes, key=lambda o: -o.conf):
        a, b, d = (box.x - x) / w, (box.y - y) / w, .5 * (box.w + box.h) / w
        if (abs(a) <= 4 and -4 <= b <= 3.5 and .12 <= d <= 1.12 and
                .48 < box.w / box.h < 2.1 and box.conf >= .045 and
                not any(hypot(a - p.x, b - p.y) < .36 * min(p.d, d) for p in result)):
            result.append(Ball(pts, a, b, d, box.conf))
    return result


@dataclass
class Path:
    points: list[Ball]
    conflicts: list[int] = field(default_factory=list)

    def cost(self, p: Ball, base: Fraction, gap: float) -> float | None:
        last = self.points[-1]
        dt = float((p.pts - last.pts) * base)
        if not 0 < dt <= gap or not .51 <= p.d / last.d <= 1.96:
            return None
        speed = hypot(p.x - last.x, p.y - last.y)
        if speed > .18 + 17.5 * dt:
            return None
        x, y = last.x, last.y
        if len(self.points) >= 2:
            prev = self.points[-min(3, len(self.points))]
            step = min(2.5, (p.pts - last.pts) / (last.pts - prev.pts))
            x += (last.x - prev.x) * step
            y += (last.y - prev.y) * step
            if hypot(p.x - x, p.y - y) > .24 + dt * 7.:
                return None
        return hypot(p.x - x, p.y - y) + .13 * speed + .12 * abs(log(p.d / last.d))


def paths(rows: list[tuple[int, list[Ball]]], base: Fraction, *, gap: float) -> list[Path]:
    """Associate only mutually unambiguous observations. No interpolated evidence."""
    tracks: list[Path] = []
    active: list[Path] = []
    last = None
    for pts, observations in rows:
        if last is not None and pts <= last:
            raise ValueError("Out-of-order observations")
        last = pts
        active = [tr for tr in active if (pts - tr.points[-1].pts) * base <= gap]
        if any(p.pts != pts for p in observations):
            raise ValueError("Observation PTS does not match its frame")
        edges = sorted((cost, i, j) for i, tr in enumerate(active)
                       for j, p in enumerate(observations) if (cost := tr.cost(p, base, gap)) is not None)
        matched, used = set(), set()
        for cost, i, j in edges:
            if i in matched or j in used:
                continue
            rivals = [(k, m) for other, k, m in edges if (i == k) != (j == m)
                      and k not in matched and m not in used and other < cost + .095]
            if rivals:
                for k in {i, *(k for k, _ in rivals)}:
                    active[k].conflicts.append(pts)
                continue
            active[i].points.append(observations[j])
            matched.add(i)
            used.add(j)
        for j, p in enumerate(observations):
            if j not in used and p.conf >= .13:
                tr = Path([p], [pts] if any(m == j for _, _, m in edges) else [])
                active.append(tr)
                tracks.append(tr)
    return tracks


@dataclass(frozen=True)
class Seed:
    pts: int
    channel: str
    evidence: list
    track: int | None = None
    hold: dict | None = None


def ball_seeds(tracks: list[Path], base: Fraction) -> list[Seed]:
    """Coarse approach candidates remain actionable even if the dense detector loses the ball."""
    out = []
    for i, track in enumerate(tracks):
        run = []
        def emit():
            if run:
                a, b = min(run, key=lambda p: (min(abs(p[0].y), abs(p[1].y)), p[1].pts))
                anchor = min((a, b), key=lambda p: abs(p.y))
                out.append(Seed(anchor.pts, "ball", [a.compact(), b.compact()], i))
        for a, b in zip(track.points, track.points[1:]):
            dt = float((b.pts - a.pts) * base)
            if (b.y - a.y >= max(.095, 1.1 * dt) and a.y <= .62 and b.y >= -.88 and
                    min(abs(a.x), abs(b.x)) <= 1.04 and -.99 <= b.y <= 2.25 and
                    max(a.conf, b.conf) >= .18):
                run.append((a, b))
            elif run and (b.y < a.y - .09 or (b.pts - run[-1][1].pts) * base > .22):
                emit()
                run.clear()
        emit()
    return out


def gap_seeds(rows: list[tuple[int, list[Ball]]], base: Fraction, primary: list[Seed]) -> list[Seed]:
    """Two strong straddling observations can request a rescan but cannot certify continuity."""
    out = []
    for i, (start, above) in enumerate(rows):
        for a in above:
            if not (a.conf >= .28 and -.01 > a.y >= -1.9 and abs(a.x) <= .98):
                continue
            for end, lower in rows[i+1:i+6]:
                dt = float((end - start) * base)
                if dt > .40:
                    break
                if dt < .14:
                    continue
                options = [b for b in lower if b.conf >= .24 and .10 <= b.y <= 1.8 and abs(b.x) < 1.0
                           and abs(b.x - a.x) <= .96 and .5 <= b.d / a.d <= 1.9
                           and 1.2 <= (b.y - a.y) / dt <= 15.]
                if len(options) != 1:
                    continue
                b = options[0]
                # Another ball can cross in this interval. Suppress a repeated
                # request only when the detector actually shared a raw point.
                if any(a.compact() in seed.evidence or b.compact() in seed.evidence
                       for seed in primary + out if start <= seed.pts <= end):
                    continue
                if (any(hypot(p.x-b.x, p.y-b.y) < .15 for p in above) or
                        any(hypot(p.x-a.x, p.y-a.y) < .15 for p in lower)):
                    continue
                anchor = min((a, b), key=lambda p: abs(p.y))
                out.append(Seed(anchor.pts, "gap", [a.compact(), b.compact()]))
                break
    return out


@dataclass
class NetSignal:
    """Causal gray background and side controls. Never uses a ball box or detector score."""
    history: list[tuple[int, float, float, float]] = field(default_factory=list)
    background: np.ndarray | None = None
    last: int | None = None
    resets: set[int] = field(default_factory=set)

    def _holds(self, rows, base):
        """Look back from an observed descending exit to the onset of a sustained response."""
        stamps = [t for t, *_ in self.history]
        for i, (t, detected) in enumerate(rows):
            below = [p for p in detected if .56 <= p.y <= 1.48 and abs(p.x) <= .62
                     and .23 <= p.d <= .82 and p.conf >= .32]
            if len(below) != 1:
                continue
            z, = below
            earlier = rows[max(0, i-11):i+1]
            local = [p for u, balls in earlier if (t-u)*base <= .96 for p in balls
                     if abs(p.x) <= 1.22 and -1.8 <= p.y <= 1.7 and .18 <= p.d <= .94 and p.conf >= .15]
            if len(local) not in (2, 3) or local[-1] is not z:
                continue
            a = local[0]
            if (not .40 < (t-a.pts)*base <= .96 or a.conf < .35 or abs(a.x) > .52
                    or not -1.8 <= a.y <= -.34 or not .67 < z.d/a.d < 1.48):
                continue
            if len(local) == 3:
                q = local[1]
                if not (.078 < (t-q.pts)*base <= .16 and .56 <= q.y < z.y-.20 and
                        abs(q.x-z.x) <= .18 and .68 <= q.d/z.d <= 1.48 and q.conf >= .2):
                    continue
            start = bisect_left(stamps, a.pts-round(.30/base))
            end = bisect_left(stamps, t+round(.36/base))
            signal = self.history[start:end]
            if (len(signal) < 10 or any(u in self.resets for u, *_ in signal)
                    or any(not 0 < (r[0]-l[0])*base <= .105 for l, r in zip(signal, signal[1:]))):
                continue
            quiet = [u for u, *bands in signal if (a.pts-u)*base >= .095 and max(bands) < .055]
            upper = [u for u, hi, c, lo in signal if abs(u-a.pts)*base <= .12
                     and hi >= .13 and hi > c+.045 and lo < .08]
            middle = [u for u, hi, c, lo in signal if a.pts <= u < t and c >= .09 and c > hi and lo < .08]
            if len(quiet) < 2 or not upper or not middle or not min(upper) < middle[0]:
                continue
            onset = middle[0]
            plateau = [(u, hi, c, lo) for u, hi, c, lo in signal if onset <= u <= t]
            if (len(plateau) < 5 or (t-onset)*base < .30 or (onset-a.pts)*base > .20
                    or any(c < .085 or hi > .14 for u, hi, c, lo in plateau[1:])
                    or max(c for u, hi, c, lo in plateau) < .19):
                continue
            tail = [(u, lo) for u, hi, c, lo in signal if abs(u-t)*base <= .15 and lo >= .14 and hi < .07]
            if len(tail) < 2 or not any(.12 <= (u-t)*base <= .36 and c < .15 and
                                        lo < .72*max(value for _, value in tail)
                                        for u, _, c, lo in signal):
                continue
            yield local, onset, upper, [u for u, _ in tail], signal

    def with_holds(self, rows, base, ordinary):
        """Keep every trigger. Extend a unique one only on shared raw samples."""
        claimed = {tuple(q) for s in ordinary if s.channel != "motion" for q in s.evidence}
        out = list(ordinary)
        # A second sample from the same descent completes an observation,
        # not another request. Competing continuations invalidate the hold.
        runs = {}
        contested = set()
        for record in self._holds(rows, base):
            points = record[0]
            first = points[0]
            if first in runs and runs[first][0] != points[:-1]:
                contested.add(first)
            runs[first] = record
        for local, onset, upper, tail, signal in runs.values():
            a, z = local[0], local[-1]
            if a in contested or any(tuple(p.compact()) in claimed for p in local[1:]):
                continue
            # Accept a longer search only when the original detector saw the
            # same incoming ball, or used samples of this very same pulse.
            related = [(i, s) for i, s in enumerate(ordinary) if a.pts <= s.pts <= z.pts]
            if len(related) == 1:
                idx, s = related[0]
                pulse = (s.channel == "motion" and len(s.evidence) == 3 and
                         abs(s.evidence[0][0]-onset)*base <= .12 and 0 <= (s.pts-onset)*base <= .22 and
                         s.pts < s.evidence[2][0] <= z.pts and
                         all(any(raw == [u, *(round(c, 4) for c in bands)] for u, *bands in signal)
                             for raw in s.evidence))
                direct = (s.channel == "ball" and s.pts == a.pts and a.compact() in s.evidence
                          and len(local) == 3)
                if pulse or direct:
                    hold = dict(points=[p.compact() for p in local], onset=onset, upper=upper, tail=tail)
                    out[idx] = replace(s, hold=hold)
                    continue
            if len(local) != 2 or a.y < -1.65 or tuple(a.compact()) in claimed:
                continue
            if any(s.channel == "motion" and len(s.evidence) == 3 and s.evidence[0][0] in upper
                   and onset <= s.pts and s.evidence[2][0] in tail for _, s in related):
                continue
            evidence = [a.compact(), z.compact()]
            claimed.update(map(tuple, evidence))
            out.append(Seed(onset, "delayed", evidence))
        return out

    def recheck(self, pts, rows, base):
        """Request a native pass only. A net pulse cannot certify a crossing."""
        window = [v for v in self.history if -.36 <= (v[0]-pts)*base <= .36]
        if len(window) < 7 or any(t in self.resets for t, *_ in window):
            return None
        if any((b[0]-a[0])*base > .105 for a, b in zip(window, window[1:])):
            return None
        peak, _, center, lower = max(window, key=lambda v: v[2])
        if abs(pts-peak)*base > .13 or center < .23 or lower < .12:
            return None
        if (not any(-.31 < (t-peak)*base < -.09 and max(c, d) < .06 for t, _, c, d in window)
                or not any(.14 < (t-peak)*base < .35 and c < center*.62 and d < lower*.75
                           for t, _, c, d in window)
                or sum(c >= .17 and d >= .12 for _, _, c, d in window) < 3):
            return None
        points = [p for t, obs in rows if -.44 <= (t-peak)*base <= .50 for p in obs
                  if .22 < p.d < .82 and p.conf >= .15 and abs(p.x) <= 1.5 and abs(p.y) <= 1.95]
        if len(points) != 2:
            return None
        a, b = points
        if (not .09 < (peak-a.pts)*base < .41 or not .12 < (b.pts-peak)*base < .50 or
                a.conf < .28 or a.y >= -.45 or b.y <= .58 or abs(b.x) > 1.04 or
                not .76 < b.d/a.d < 1.31 or not .29 < (b.pts-a.pts)*base < .70):
            return None
        crossing = a.x - a.y*(b.x-a.x)/(b.y-a.y)
        if abs(crossing) > .46:
            return None
        return Seed(peak, "occlusion", [a.compact(), b.compact()])

    def observe(self, image: np.ndarray, pts: int, rim: tuple[float, float, float], base: Fraction) -> None:
        x, y, w = rim
        # Three lanes around the rim. Side lanes are negative controls.
        if min(x - 1.5*w, y - 1.2*w, image.shape[1] - x - 1.5*w, image.shape[0] - y - 1.45*w) < 0:
            self.background = None
            return
        scale = w / 32.
        affine = np.array([[scale, 0., x - 48 * scale], [0., scale, y - 38 * scale]], np.float32)
        patch = cv2.warpAffine(image, affine, (96, 84), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        gray = cv2.GaussianBlur(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY), (3, 3), .65).astype(np.float32)
        dt = 0. if self.last is None else float((pts - self.last) * base)
        self.last = pts
        if self.background is None or not 0 < dt <= .18:
            self.background = gray
            self.resets.add(pts)
            self.history.append((pts, 0., 0., 0.))
            return
        change = gray - self.background
        change -= np.median(change)
        active = (np.abs(change) >= 18).astype(np.float32)
        cv2.accumulateWeighted(gray, self.background, min(.42, dt / .46))
        bands = []
        for low, high in ((5, 29), (29, 52), (52, 81)):
            row = active[low:high]
            center = float(row[:, 34:62].mean())
            side = max(float(row[:, 2:30].mean()), float(row[:, 66:94].mean()))
            bands.append(max(0., center - .8 * side) if side < .42 and center < .78 else 0.)
        self.history.append((pts, *bands))

    def seeds(self, base: Fraction) -> list[Seed]:
        obs = self.history
        out = []
        consumed = -1
        for i in range(1, len(obs) - 1):
            t, _, center, _ = obs[i]
            if center < .065 or center < obs[i - 1][2] or center <= obs[i + 1][2]:
                continue
            before = [j for j in range(max(consumed + 1, i - 10), i)
                      if 0 < (t - obs[j][0]) * base <= .24 and obs[j][1] > .075 and obs[j][1] > obs[j][3] + .035]
            after = [j for j in range(i + 1, min(i + 12, len(obs)))
                     if 0 < (obs[j][0] - t) * base <= .30 and obs[j][3] > .075 and obs[j][3] > obs[j][1] + .035]
            # A fast lateral pull can peak in the middle and lower bands on
            # one sampled frame. Require an independent upper arrival and a
            # receding tail. This requests native-frame verification only.
            _, upper, _, lower = obs[i]
            tail, next_upper, next_center, next_lower = obs[i+1]
            if (before and not after and 0 < (tail-t)*base <= .11 and center >= .18
                    and lower >= .10 and lower > upper+.06 and lower > next_lower+.04
                    and lower > obs[i-1][3]+.05 and next_upper <= .06 and next_center < center-.04):
                after.append(i+1)
            if not before or not after:
                continue
            a = max(before, key=lambda j: obs[j][1])
            b = max(after, key=lambda j: obs[j][3])
            if any(obs[j][0] in self.resets or (obs[j][0] - obs[j-1][0]) * base > .18
                   for j in range(a+1, b+1)):
                continue
            out.append(Seed(t, "motion", [[obs[j][0], *(round(v, 4) for v in obs[j][1:])] for j in (a, i, b)]))
            consumed = b
        return out


@dataclass
class Crossing:
    pts: int
    track: int
    result: str
    reason: str
    route: list[Ball]
    cross_x: float


def crossings(tracks: list[Path], base: Fraction) -> list[Crossing]:
    """Certify an observed downward trajectory, with explicit vetoes for conflicting evidence."""
    out: list[Crossing] = []
    for index, path in enumerate(tracks):
        points = path.points
        for a, b in zip(points, points[1:]):
            if not a.y <= 0 < b.y or (b.pts - a.pts) * base > .15:
                continue
            x = a.x + (b.x - a.x) * (-a.y / (b.y - a.y))
            if abs(x) > .84:
                continue
            near = [p for p in points if -.34 <= (p.pts - b.pts) * base <= .44]
            approach = [p for p in near if p.pts <= a.pts]
            below = [p for p in near if p.pts >= b.pts]
            if not approach or min(p.y for p in approach) > -.16 or max(p.y for p in below) < .18:
                continue
            exit_points = [p for p in below if .55 <= p.y <= 1.55]
            width = median(p.d for p in near)
            anchored = [p for p in near if -.6 <= p.y <= 1.35 and p.conf >= .23]
            # Reject strong, observed alternatives only. Partial tracks remain unknown.
            result = "review"
            if any(-.31 <= (t - b.pts) * base <= .36 for t in path.conflicts):
                reason = "competing_ball"
            elif max(p.y for p in below) < .74 and any(p.y < -.14 for p in below):
                result, reason = "outside", "bounce"
            elif abs(x) >= .60 and exit_points and min(abs(p.x) for p in exit_points) > .67:
                result, reason = "outside", "outside_path"
            elif abs(x) > .30 or any(abs(p.x) > .42 for p in exit_points):
                reason = "edge_or_side"
            elif len(approach) < 2 or len(anchored) < 3 or not .25 <= width <= .82:
                reason = "weak_observation"
            elif not exit_points or max(p.y for p in exit_points) < .92 or len(exit_points) < 2:
                reason = "no_exit"
            elif max(p.conf for p in exit_points) < .19 or max(p.conf for p in approach) < .24:
                reason = "weak_exit"
            elif any((q.pts - p.pts) * base > .095 or q.y < p.y - .11
                     for p, q in zip(near, near[1:]) if -.48 <= p.y <= 1.12 and q.pts >= a.pts):
                reason = "gap_or_reversal"
            else:
                result, reason = "likely", "observed_descent"
            out.append(Crossing(b.pts, index, result, reason, near, x))
    return out
