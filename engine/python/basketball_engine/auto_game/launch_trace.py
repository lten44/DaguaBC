"""Trace a pending rim visit to a shot without deciding whether the shot went in.

A coarse ball seed is not a release. A second crop of the *same* frames is
only a check for disagreement. Require an independently tracked possession,
departure and flight from the wider view, including the whole rebound if any.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot

import numpy as np

from .events import Ball, paths
from .flight import localize
from .groups import trusted_span


@dataclass(frozen=True)
class Visit:
    seed: str
    source: tuple[Ball, Ball]
    event: dict
    contact: int
    points: tuple[Ball, ...]
    rebound: bool
    landing: Ball | None


def _near(rows):
    return [p for p in rows if abs(p.x) <= 2.1 and -2.3 <= p.y <= 1.65 and .12 <= p.d <= 1.12]


def _same(a, b):
    return (a.pts == b.pts and hypot(a.x-b.x, a.y-b.y) <= .14
            and .72 <= a.d/b.d <= 1.38)


def _moves(seq, base):
    """Repeated positions provide no extra support. Do not compress elapsed time."""
    result = []
    for p in seq:
        if result:
            a = result[-1]
            dt = float((p.pts-a.pts)*base)
            dist = hypot(p.x-a.x, p.y-a.y)
            if dist < .019:
                continue
            if not 0 < dt <= .078 or dist > .18+17.5*dt or not .72 <= a.d/p.d <= 1.38:
                return []
        result.append(p)
    return result


def _bounce(points, base):
    if len(points) < 12 or not .35 <= (points[-1].pts-points[0].pts)*base <= 1.05:
        return False
    if any(not 0 < (b.pts-a.pts)*base <= .078 or abs(b.y-a.y) > .38
           for a, b in zip(points, points[1:])):
        return False
    if any(p.conf < .36 or abs(p.x) > .67 or not -2.2 < p.y < -.09 for p in points):
        return False
    if not .22 <= abs(points[0].x) <= .47 or abs(points[-1].x) > .26:
        return False
    apex = min(range(len(points)), key=lambda i: points[i].y)
    if (min(apex, len(points)-1-apex) < 4 or points[apex].y > -.9
            or any(b.y > a.y+.04 if i < apex else b.y < a.y-.04
                   for i, (a, b) in enumerate(zip(points, points[1:])))):
        return False
    # A single free rise and return: no catch, second impulse or lateral transfer.
    dt = np.array([float((p.pts-points[0].pts)*base) for p in points])
    x, y = np.array([(p.x, p.y) for p in points]).T
    # Compare each observation to its own two neighbours in source time.
    # A diagonal flight is fine; a ball that jumps to another lane and back isn't.
    expected = x[:-2]+(x[2:]-x[:-2])*(dt[1:-1]-dt[:-2])/(dt[2:]-dt[:-2])
    coeff = np.polyfit(dt, y, 2)
    return (3 < coeff[0] < 25 and np.max(np.abs(y-np.polyval(coeff, dt))) < .14
            and np.max(np.abs(expected-x[1:-1])) < .105
            and np.max(np.abs(np.diff(x))) <= .23
            and np.ptp(x) < .87)


def _below(points):
    a, b = points[-2:]
    return (.17 <= a.y <= .47 and abs(a.x) <= .32 and
            max(.23, a.y-.04) <= b.y <= .69 and abs(b.x) <= .6)


def nominate(events, rows, base):
    """Nominate at most one incoming limb per isolated window of dense evidence."""
    seeds = [e for e in events if e["reason"] == "no_crossing" and e["channels"] == ["ball"]
             and len(e["seeds"]) == 1 and not e["path"]]
    if (len(seeds) != 1 or len(events) > 2 or len(rows) > 110
            or any(e["result"] != "review" or e["conflicts"] or e.get("passage") or
                   any(p["direction"] in {"side", "multiple"} for p in e.get("pixels", ()))
                   for e in events)):
        return None
    seed, = seeds
    evidence = seed["seeds"][0]["evidence"]
    if len(evidence) != 2:
        return None
    a, b = (Ball(*p) for p in evidence)
    if (not 0 < (b.pts-a.pts)*base <= .19 or b.y <= a.y+.15 or
            min(a.conf, b.conf) < .25 or seed["pts"] not in {a.pts, b.pts}):
        return None
    rebound = len(events) == 2
    event = next((e for e in events if e is not seed), seed)
    if rebound and (event["reason"] != "edge_or_side" or not event["path"]
                    or not .35 <= (event["pts"]-seed["pts"])*base <= 1.06
                    or event["cross_x"] is None or abs(event["cross_x"]) > .23):
        return None
    samples = [(t, _near(balls)) for t, balls in rows]
    found = []
    for i, (t, balls) in enumerate(samples):
        if len(balls) != 1 or abs(t-seed["pts"])*base > .13:
            continue
        p, = balls
        if not (-.35 <= p.y <= -.15 if rebound else -.12 <= p.y <= .06 and abs(p.x) <= .23):
            continue
        end = (next((k for k, (u, _) in enumerate(samples) if u == event["pts"]), -1)
               if rebound else i+3)
        if end < i+3 or end > len(samples):
            continue
        first = i
        while first > 0 and len(samples[first-1][1]) == 1 and (t-samples[first-1][0])*base <= .19:
            first -= 1
        area = samples[first:end]
        if any(len(obs) != 1 for _, obs in area):
            continue
        seq = tuple(obs[0] for _, obs in area)
        if (any(not .30 <= q.d <= .76 or q.conf < .28 for q in seq)
                or any(not 0 < (b.pts-a.pts)*base <= .05 for a, b in zip(seq, seq[1:]))):
            continue
        approach = _moves(seq[:i-first+1], base)
        if (len(approach) < 4 or approach[-1] != p or (t-approach[0].pts)*base < .088
                or approach[0].y > -1 or p.y-approach[0].y < .90
                or any(b.y-a.y < .08 for a, b in zip(approach, approach[1:]))):
            continue
        if not any(point.pts == seed["pts"] and _same(point, ref)
                   for point in seq for ref in (a, b)):
            continue
        fall = seq[i-first:] if rebound else _moves(seq[i-first:], base)
        landing = None
        if rebound:
            path = {r[0]: Ball(*r) for r in event["path"]}
            last = samples[end][1]
            if (not _bounce(fall, base) or (event["pts"]-seq[-1].pts)*base > .05 or
                    len(last) != 1 or event["pts"] not in path or not _same(last[0], path[event["pts"]]) or
                    not .0 < last[0].y < .37 or abs(last[0].x) > .27 or last[0].conf < .32 or
                    hypot(last[0].x-seq[-1].x, last[0].y-seq[-1].y) > .55 or
                    any(q.pts not in path or not _same(q, path[q.pts]) for q in fall[-4:])):
                continue
            landing = last[0]
        elif len(fall) != 3 or not _below(fall):
            continue
        found.append(Visit(seed["id"], (a, b), event, t, seq, rebound, landing))
    return found[0] if len(found) == 1 else None


def corroborate(visit, alternate, base):
    """Retain original measurements. Do not create a new candidate or change its result."""
    other = dict(alternate)
    for source in visit.source:
        obs = _near(other.get(source.pts, ()))
        if len(obs) != 1 or not _same(source, obs[0]) or obs[0].conf < .20:
            return None
    second = []
    for p in visit.points:
        obs = _near(other.get(p.pts, ()))
        if len(obs) != 1 or not _same(p, obs[0]):
            return None
        q, = obs
        if q.conf < (.14 if q.pts == visit.contact else .28):
            return None
        second.append(q)
    if {t for t in other if second[0].pts <= t <= second[-1].pts} != {q.pts for q in second}:
        return None
    if visit.rebound:
        last = _near(other.get(visit.landing.pts, ()))
        if (len(last) != 1 or not _same(last[0], visit.landing) or last[0].conf < .32
                or not .0 < last[0].y < .37 or abs(last[0].x) > .27
                or not _bounce([p for p in second if p.pts >= visit.contact], base)):
            return None
        second.append(last[0])
    elif not _below(second):
        return None
    return dict(seed=visit.seed, contact=visit.contact, rebound=visit.rebound,
                main=[p.compact() for p in visit.points]+([visit.landing.compact()] if visit.landing else []),
                check=[p.compact() for p in second])


def stable(history, visit, coverage, base):
    """Local registration, including the first impact, must survive camera motion."""
    lo, hi = visit.points[0].pts, (visit.landing or visit.points[-1]).pts
    key = visit.event["hoop"]
    if not any(r["start"] <= lo <= hi < r["end"] and r["state"] == "sampled"
               and key in r["hoops"] for r in coverage):
        return False
    current = [b for t, b in history if lo <= t <= hi]
    prior = next((b for t, b in reversed(history) if t <= lo and (lo-t)*base <= .35), None)
    return bool(prior and current and all(abs(b.x-prior.x) < .09*prior.w and
                abs(b.t-prior.t) < .09*prior.w and .91 < b.w/prior.w < 1.09 for b in current))


def _untouched(scene, point):
    """A player reaching the ball could be tipping or shooting a second time."""
    x, y, w = scene.rim
    cx, bottom = x+point.x*w, y+(point.y+.5*point.d)*w
    visible = False
    for body in scene.people:
        b = body.box
        if b.conf < .16:
            continue
        visible |= b.conf >= .4 and b.h >= 2*w and abs(b.x-x) < 2*w
        if (abs(b.x-cx) <= .5*b.w+.4*b.h+.5*w*point.d and
                bottom >= b.t-.29*b.h):
            return False
    return visible


def _wide_view(probe, scenes, repeated, base):
    """Reject a missing image, an ambiguous association or any rival along the route."""
    first = probe["contact"]
    main, check = [[Ball(*row) for row in probe[key]] for key in ("main", "check")]
    times = {p.pts for p in main}
    seen = {s.pts: s for s in scenes if main[0].pts <= s.pts <= main[-1].pts}
    if (first in repeated or times-set(repeated) != set(seen)
            or any(p.pts not in seen for p in main[-2:])):
        return None
    for rows in (main, check):
        incoming = [p for p in rows if p.pts <= first and p.pts in seen]
        # Challenge an apparent track collision again on the original timestamps
        # without the repeated exposures. An alternative association still vetoes.
        paths_in = paths([(p.pts, [p]) for p in incoming], base, gap=.078)
        if (len(incoming) < 4 or len(paths_in) != 1 or paths_in[0].points != incoming
                or paths_in[0].conflicts):
            return None
        if probe["rebound"] and not _bounce([p for p in rows[:-1] if p.pts >= first and p.pts in seen], base):
            return None
    wide = []
    for p in main:
        if p.pts not in seen:
            continue
        scene = seen[p.pts]
        if not _untouched(scene, p):
            return None
        # The flight builder merges close measurements. Look before that merge:
        # even a weak adjacent detection can contradict a hand-off at the rim.
        x, y, w = scene.rim
        if w <= 0 or any(b.pts != p.pts for b in scene.balls):
            return None
        near = _near(Ball(p.pts, (b.x-x)/w, (b.y-y)/w, b.d/w, b.conf)
                     for b in scene.balls)
        # The rail may mask the final crossing only. Both local measurements
        # and an unobstructed wide view of nearby bodies are still required.
        if not near and p.pts == (main[-1].pts if probe["rebound"] else first):
            continue
        if len(near) != 1 or not _same(near[0], p) or near[0].conf < .1:
            return None
        wide.append(near[0])
    return [p for p in wide if p.pts <= first]


def follow(probe, scenes, repeated, base, flights, tracks, strict, reverse):
    """The full-frame flight must independently arrive at the first rim contact."""
    incoming = _wide_view(probe, scenes, repeated, base)
    if not incoming or len(incoming) < 3:
        return None
    first = probe["contact"]
    route = [Ball(*row) for row in probe["main"] if row[0] <= first]
    results = [localize(scenes, t, first, base, route=route, flights=flights) for t in (tracks, strict)]
    for z in results:
        q = z.selected
        if (q is None or len(z.choices) != 1 or q.score < .86 or len(q.held) < 4 or len(q.depart) < 3
                or z.diagnostics.get("arrivals") != 1 or q.arrival != incoming[-1].pts
                or flights[q.ball].contests or flights[q.ball].breaks
                or any(p not in z.path for p in incoming)):
            return None
    a, b = results
    if (a.selected.pts != b.selected.pts or
            not trusted_span(tracks, a.selected, strict, b.selected, reverse, base)):
        return None
    return a, b


def verified_swing(event):
    """Only a probe belonging to the same isolated entry can survive promotion."""
    probe = event.get("launch_probe")
    passage = event.get("passage") or {}
    return bool(probe and not probe["rebound"] and event["result"] == "likely"
                and event["reason"] == "lateral_passage" and not event["path"]
                and probe["seed"] == event["id"] and passage.get("contact") == probe["contact"]
                and passage.get("mesh", {}).get("net_swing"))


def isolated(event, events, base):
    """A rebound's early proposal is retained, but cannot consume the same release."""
    link = event["launch_probe"]
    if event["conflicts"] or event.get("projection") or (event["result"] != "review" and not verified_swing(event)):
        return False
    for other in events:
        if other is event or other["epoch"] != event["epoch"]:
            continue
        if other["id"] == link["seed"]:
            if (other["reason"] != "no_crossing" or other["conflicts"]
                    or other.get("projection") or other.get("launch_probe")):
                return False
            continue
        if ((other["pts"]-link["contact"])*base >= -.45
                and (other["pts"]-event["pts"])*base <= .45):
            return False
    return True


def unique_releases(events, base):
    """Withhold a new proposal if another event could be using the same lift."""
    proposed = [e for e in events if e["shooter"].get("first_impact") is not None]
    pool = [e for e in events if e["shooter"].get("release")]
    return {e["id"] for e in proposed if e["shooter"].get("release") and any(
        other is not e and abs(e["shooter"]["release"]["pts"]-other["shooter"]["release"]["pts"])*base <= .23
        for other in pool)}
