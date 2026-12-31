"""Connect an actual possession-to-flight transition to a rim event.

This module cannot read a roster, a player name or a review. A plausible
location is only a suggestion. Its evidence must survive a competing free-flight
explanation before it can support even an anonymous group.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from fractions import Fraction
from math import hypot, log
from statistics import median

import numpy as np

from .events import Ball
from .tracks import Scene, Tracks
from .vision import Box


@dataclass
class Arc:
    points: list[Ball]
    contests: list[int] = field(default_factory=list)
    breaks: list[tuple[int, int]] = field(default_factory=list)
    exit_pts: frozenset[int] = frozenset()

    def cost(self, b: Ball, base: Fraction) -> float | None:
        a = self.points[-1]
        dt = float((b.pts - a.pts) * base)
        distance = hypot(a.x-b.x, a.y-b.y)
        if not 0 < dt <= .19 or not .51 < a.d/b.d < 1.9 or distance > .21+dt*max(20., a.d*34):
            return None
        error = distance
        if len(self.points) > 1:
            p = self.points[-min(3, len(self.points))]
            reach = min(2.6, (b.pts - a.pts) / (a.pts - p.pts))
            error = hypot(b.x-a.x-reach*(a.x-p.x), b.y-a.y-reach*(a.y-p.y))
            if error > .26+max(8., 14*a.d)*dt:
                return None
        return .70*error + .22*distance + .16*abs(log(a.d/b.d)) + .07*(1-b.conf)


def _norm(scene: Scene):
    x, y, width = scene.rim
    if width <= 0:
        raise ValueError("Invalid reference width")
    found: list[Ball] = []
    for p in sorted(scene.balls, key=lambda p: -p.conf):
        if p.pts != scene.pts:
            raise ValueError("Observation PTS does not match its frame")
        if not (.14 <= p.d / width <= 1.93 and p.conf >= .06):
            continue
        b = Ball(p.pts, (p.x-x)/width, (p.y-y)/width, p.d/width, p.conf)
        if not any(hypot(q.x-b.x, q.y-b.y) <= .43*min(q.d, b.d) for q in found):
            found.append(b)
    return found


def arcs(scenes: list[Scene], base: Fraction) -> list[Arc]:
    """Build forward ball trajectories without allowing an event or player to choose a swap."""
    all_tracks: list[Arc] = []
    active: list[Arc] = []
    for scene in scenes:
        obs = _norm(scene)
        active = [a for a in active if (scene.pts-a.points[-1].pts)*base <= .19]
        edges = sorted((v, i, j) for i, arc in enumerate(active) for j, b in enumerate(obs)
                       if (v := arc.cost(b, base)) is not None)
        used, matched, disputed = set(), set(), set()
        for cost, i, j in edges:
            if i in matched or j in used or j in disputed:
                continue
            ties = [(k, m) for v, k, m in edges if (i == k) != (j == m)
                    and k not in matched and m not in used and v < cost+.10]
            if ties:
                for k, m in [(i, j)] + ties:
                    active[k].contests.append(scene.pts)
                    disputed.add(m)
                continue
            active[i].points.append(obs[j])
            matched.add(i)
            used.add(j)
        for j, b in enumerate(obs):
            if j not in used and b.conf >= .17:
                tr = Arc([b], [scene.pts] if j in disputed else [])
                all_tracks.append(tr)
                active.append(tr)
    return _join(all_tracks, base)


def _bridge(one: Arc, two: Arc, base: Fraction) -> float | None:
    """Challenge a break using ONLY measured points on each side of the gap."""
    a, b = one.points[-1], two.points[0]
    dt = float((b.pts-a.pts)*base)
    if not 0 < dt <= .67 or not .52 < a.d/b.d < 1.92:
        return None
    if max(a.y, b.y) > 3.2 or hypot(b.x-a.x, b.y-a.y) > .24+dt*max(19., a.d*27):
        return None
    if any(a.pts <= t <= b.pts for t in one.contests + two.contests):
        return None
    left = [p for p in one.points[-9:] if (a.pts-p.pts)*base < .28]
    right = [p for p in two.points[:9] if (p.pts-b.pts)*base < .28]
    if min(len(left), len(right)) < 3 or min(max(p.conf for p in seq) for seq in (left, right)) < .26:
        return None
    # Large gaps must be in the airborne portion. Require a real rising and
    # falling section, never use an interpolated point for possession or entry.
    if dt > .29 and (max(a.y, b.y) > -.6 or left[0].y-a.y < .2 or right[-1].y-b.y < .2):
        return None
    observed = left + right
    ts = np.array([float((p.pts-a.pts)*base) for p in observed])
    xy = np.array([(p.x, p.y) for p in observed])
    matrix = np.column_stack((np.ones(len(ts)), ts, ts*ts))
    coeff = np.linalg.lstsq(matrix, xy, rcond=None)[0]
    residual = np.linalg.norm(matrix @ coeff - xy, axis=1)
    if abs(coeff[2, 0]) > 9. or not (-3. if dt < .19 else 1.) <= coeff[2, 1] <= 33.:
        return None
    if np.max(residual) > .35 or np.median(residual) > .14:
        return None
    return float(np.mean(residual)) + dt*.26 + .12*abs(log(a.d/b.d))


def _join(raw: list[Arc], base: Fraction) -> list[Arc]:
    pieces = [a for a in raw if len(a.points) >= 3]
    edges = []
    for i, one in enumerate(pieces):
        for j, two in enumerate(pieces):
            if i != j and (score := _bridge(one, two, base)) is not None:
                edges.append((score, i, j))
    links = {}
    for score, i, j in edges:
        if not any((k == i) != (m == j) and cost < score+.09 for cost, k, m in edges):
            links[i] = j
    roots = set(links.values())
    out = []
    for i, tr in enumerate(pieces):
        if i in roots:
            continue
        combined = Arc(tr.points[:], tr.contests[:])
        while i in links:
            i = links[i]
            next_piece = pieces[i]
            combined.breaks.append((combined.points[-1].pts, next_piece.points[0].pts))
            combined.points.extend(next_piece.points)
            combined.contests.extend(next_piece.contests)
        out.append(combined)
    return out


def _arrival(arc: Arc, target: int, base: Fraction, route: list[Ball]) -> int | None:
    close = [p for p in arc.points if -.42 <= (p.pts-target)*base <= .23
             and p.pts not in arc.exit_pts and abs(p.x) <= 1.20 and -2.2 <= p.y <= 1.3]
    if route:
        # Match evidence from the independently decoded native-frame pass.
        close = [p for p in close if any(q.d > 0 and abs(q.pts-p.pts)*base <= .037
                 and hypot(q.x-p.x, q.y-p.y) < .34 and .51 < p.d/q.d < 1.9 for q in route)]
    elif not (any(p.y < -.32 for p in close) and any(p.y > .05 for p in close)):
        return None
    falling = [(a, b) for a, b in zip(close, close[1:]) if (b.pts-a.pts)*base <= .17
               and b.y-a.y > .072 and b.y > (-1.68 if route else -.78)
               and abs(b.pts-target)*base <= (.32 if route else .22) and max(a.conf, b.conf) >= .19]
    if not falling:
        return None
    return min((b for _, b in falling), key=lambda b: (abs(target-b.pts), abs(b.x))).pts


def separate_exit(flights: list[Arc], scenes: list[Scene], target: int, base: Fraction, route: list[Ball]):
    """Don't count an already measured exit as another incoming flight.

    Only mark the actual matching points for the current release query.
    Retain every arc, any subsequent approach and the immutable physical event.
    """
    hits = [f for f in flights if _arrival(f, target, base, route) is not None]
    if not route or len(hits) != 2 or any(f.contests or f.exit_pts for f in hits):
        return flights
    before, after = sorted(hits, key=lambda f: f.points[0].pts)
    if (before.points[0].pts >= target or after.points[0].pts <= target or
            len(after.points) < 3 or after.breaks):
        return flights
    measured = {q.pts: q for q in route if q.conf >= .17}
    if len(measured) != sum(q.conf >= .17 for q in route):
        return flights

    def same(p):
        q = measured.get(p.pts)
        return (q is not None and p.conf >= .17 and .70 <= p.d/q.d <= 1.40
                and hypot(p.x-q.x, p.y-q.y) <= .08)

    incoming = [p for p in before.points if 0 < (target-p.pts)*base <= .42 and
                p.y < -.38 and abs(p.x) < 1.2 and same(p)]
    if not any(0 < (q.pts-p.pts)*base*1000 <= 90 and q.y-p.y >= .07
               for p, q in zip(incoming, incoming[1:])):
        return flights
    tail = after.points[:3]
    for p in after.points[3:]:
        # Do not skip an intervening mismatch or a new touch further down.
        if (p.pts-target)*base > .23 or p.y > 1.30 or not same(p):
            break
        tail.append(p)
    if (any(p.y <= .85 or not same(p) for p in tail) or
            any(not 0 < (q.pts-p.pts)*base*1000 <= 60 or q.y <= p.y or abs(q.x-p.x) > .25
                for p, q in zip(tail, tail[1:])) or
            any(q.y < p.y-.12 or q.y < .75 for p, q in zip(after.points, after.points[1:]))):
        return flights
    # Check the independent native path between all the matches as well.
    chain = [q for q in route if tail[0].pts <= q.pts <= tail[-1].pts]
    if any(not 0 < (q.pts-p.pts)*base*1000 <= 50 or q.y <= p.y or abs(q.x-p.x) > .22
           for p, q in zip(chain, chain[1:])):
        return flights
    index = {s.pts: s for s in scenes}
    weak = []
    for p in tail:
        if p.pts not in index:
            return flights
        scene = index[p.pts]
        cx, cy, w = scene.rim
        x, y, pad = cx+p.x*w, cy+p.y*w, .5*p.d*w
        if any(o.conf >= .17 and abs(o.x-x) <= 1.5*w and abs(o.y-y) <= 1.5*w and
               hypot(o.x-x, o.y-y) > .35*p.d*w for o in scene.balls):
            return flights
        near = max((o.box.conf for o in scene.people if o.box.l-pad <= x <= o.box.r+pad and
                    o.box.t-pad <= y <= o.box.b+pad), default=0.)
        if near >= .22:
            weak.append(p.pts)
        if near >= .36 or (weak and (weak[-1]-weak[0])*base*1000 >= 40):
            return flights
    overlap = frozenset(p.pts for p in tail)
    revised = replace(after, exit_pts=overlap)
    if _arrival(revised, target, base, route) is not None:
        return flights
    return [revised if f is after else f for f in flights]


@dataclass(frozen=True)
class Release:
    pts: int
    key: int
    box: Box
    ball: int
    held: tuple[int, ...]
    depart: tuple[int, ...]
    change: float
    fit_error: float
    score: float
    arrival: int

    def compact(self):
        return dict(pts=self.pts, track=self.key, box=self.box.rounded(), ball=self.ball,
                    coupled=list(self.held), departed=list(self.depart), arrival=self.arrival,
                    change=round(self.change, 3), free_error=round(self.fit_error, 3), score=round(self.score, 3))


@dataclass
class Localization:
    reason: str
    selected: Release | None = None
    choices: list[Release] = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)
    path: list[Ball] = field(default_factory=list)


def _relative(person: Box, p: Ball, rim: tuple[float, float, float]):
    x, y, d = rim
    return ((x+p.x*d-person.x)/person.h, (y+p.y*d-person.t)/person.h, p.d*d/person.h)


def _change(before: list[Ball], now: Ball, future: list[Ball], base: Fraction):
    """Forward launch vs. interception of an already free, rising ball.

    Compare pre-contact observations with an extrapolation of the FIRST
    observed flight. Gravity is fitted only over a short, pre-rim interval.
    """
    post = [now, *future]
    t = np.array([float((p.pts-now.pts)*base) for p in post])
    xy = np.array([(p.x, p.y) for p in post])
    coeff = np.linalg.lstsq(np.stack((t*0+1, t, t*t), axis=1), xy, rcond=None)[0]
    # Do not let an ill-conditioned short arc "explain" an arbitrary prior position.
    accel = np.clip(coeff[2], [-5., 1.5], [5., 35.])
    linear = np.linalg.lstsq(np.stack((t*0+1, t), axis=1), xy - t[:, None]**2*accel, rcond=None)[0]
    def distance(p):
        dt = float((p.pts-now.pts)*base)
        state = linear[0] + dt*linear[1] + dt*dt*accel
        return hypot(state[0]-p.x, state[1]-p.y) / now.d
    residual = median(distance(p) for p in post)
    prior = [p for p in before if .075 <= (now.pts-p.pts)*base <= .24]
    err = median(distance(p) for p in prior) if prior else 0.
    return float(err), float(residual), float(linear[1][1])


def _transitions(index, arc, arrival, scene_at, tracks, base, diag):
    result = []
    for i, now in enumerate(arc.points):
        if not .25 <= (arrival-now.pts)*base <= 2.32 or now.conf < .12:
            continue
        future = [p for p in arc.points[i+1:] if (p.pts-now.pts)*base <= .32 and p.pts <= arrival]
        if len(future) < 3 or (future[-1].pts-now.pts)*base < .14:
            continue
        if now.y-min(p.y for p in future) < max(.37, .81*now.d):
            continue
        if any(now.pts <= t <= arrival for t in arc.contests):
            diag["competing_ball"] += 1
            continue
        if max(p.conf for p in future) < .31:
            continue
        before = [p for p in arc.points[:i] if (now.pts-p.pts)*base <= .29]
        if len(before) < 2 or (now.pts-before[0].pts)*base < .075:
            diag["missing_hold"] += 1
            continue
        for key, person in tracks.at[now.pts].items():
            box = person.box
            x, y, ratio = _relative(box, now, scene_at[now.pts].rim)
            if not (abs(x) < box.w/box.h*.53+.095 and -.23 < y < .43 and .060 < ratio < .238):
                continue
            if (now.pts, key) in tracks.ambiguous or box.conf < .25:
                diag["occluded_body"] += 1
                continue
            trace = tracks.traces[key]
            held, torso = [], []
            contested = 0
            for p in before:
                earlier = trace.points.get(p.pts)
                if earlier is None or (p.pts, key) in tracks.ambiguous:
                    continue
                dx, dy, r = _relative(earlier.box, p, scene_at[p.pts].rim)
                if abs(dx) < .55*earlier.box.w/earlier.box.h+.095 and -.18 < dy < .76 and .055 < r < .256:
                    held.append(p)
                    torso.append((dx, dy, abs(dx)*earlier.box.h/earlier.box.w))
                    # Count competing bodies even when the opponent's tracker
                    # breaks. A longer track is not possession evidence.
                    for rival in scene_at[p.pts].people:
                        if rival is earlier or rival.box.conf < .23:
                            continue
                        px, py, depth = _relative(rival.box, p, scene_at[p.pts].rim)
                        if (abs(px) <= .5*rival.box.w/rival.box.h and -.18 <= py <= .42
                                and .055 <= depth <= .24):
                            contested += 1
                            break
            if (len(held) < 2 or (now.pts-held[0].pts)*base < .075 or
                    (now.pts-held[-1].pts)*base > .115 or
                    max(row[0] for row in torso)-min(row[0] for row in torso) > .43):
                diag["uncoupled"] += 1
                continue
            if median(d for _, _, d in torso) > .50 or contested*2 > len(held):
                diag["disputed_hold"] += 1
                continue
            post = [p for p in future if (p.pts-now.pts)*base >= .12]
            depart = [p for p in post if p.pts in trace.points and (p.pts, key) not in tracks.ambiguous
                      and _relative(trace.points[p.pts].box, p, scene_at[p.pts].rim)[1] < -.045
                      and now.y-p.y > .73 * now.d and p.conf > .13]
            if len(depart) < 2 or abs(depart[-1].x) > abs(now.x) + .58:
                diag["no_separation"] += 1
                continue
            delta, fit, vy = _change(held, now, future, base)
            if fit > .22 or vy > -1.8:
                diag["broken_flight"] += 1
                continue
            if delta < max(.39, fit*3.6):
                diag["free_flight"] += 1
                continue
            score = (min(delta, 1.7)*.38 + min(5, len(held))*.055 + min(3, len(depart))*.075
                     + .18*box.conf - .45*abs(x) - .43*abs(y-.04) - fit)
            result.append(Release(now.pts, key, box, index, tuple(p.pts for p in held),
                                  tuple(p.pts for p in depart), delta, fit, float(score), arrival))
    return result


def localize(scenes: list[Scene], tracks: Tracks, target: int, base: Fraction, *,
             route: list[Ball] | None = None, flights: list[Arc] | None = None) -> Localization:
    """Input coordinates are source pixels. Only route and returned ball path use rim widths."""
    flights = arcs(scenes, base) if flights is None else flights
    scene_at = {s.pts: s for s in scenes}
    diag = Counter()
    options = []
    for index, flight in enumerate(flights):
        arrival = _arrival(flight, target, base, route or [])
        if arrival is None:
            continue
        diag["arrivals"] += 1
        options.extend(_transitions(index, flight, arrival, scene_at, tracks, base, diag))
    if not options:
        return Localization("no_departure" if diag["arrivals"] else "missing_route", diagnostics=dict(diag))
    ranked: list[Release] = []
    for opt in sorted(options, key=lambda a: (-a.score, a.pts, a.key)):
        if not any(other.key == opt.key and other.ball == opt.ball
                   and abs(other.pts-opt.pts)*base <= .32 for other in ranked):
            ranked.append(opt)
    best = ranked[0]
    why = "suggested"
    prior = [p for p in flights[best.ball].points if .1 <= (best.pts-p.pts)*base <= 1.15]
    prior_attempt = any(a.y <= 0 < b.y and abs(a.x) < .95 and abs(b.x) < .95
                        for a, b in zip(prior, prior[1:]))
    if prior_attempt:
        # A put-back after a rebound and a deflection can share a continuous
        # trajectory, but the participant may change at the second touch.
        why = "second_touch"
    elif any(best.held[0] <= a < best.arrival and (b-a)*base > .19
             for a, b in flights[best.ball].breaks):
        why = "interrupted_flight"
    elif len({o.ball for o in ranked}) > 1:
        why = "competing_ball"
    elif len(ranked) > 1 and (best.score-ranked[1].score < .32 or
                              any(abs(o.pts-best.pts)*base <= .14 for o in ranked[1:])):
        why = "competing_people"
    elif best.score < .50:
        why = "weak_departure"
    return Localization(why, best if why == "suggested" else None, ranked[:4], dict(diag),
                        [p for p in flights[best.ball].points if best.held[0] <= p.pts <= best.arrival])
