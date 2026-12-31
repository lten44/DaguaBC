"""Verify an independent, full-width airborne motion trace against two local releases."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from math import hypot, sqrt
from statistics import median

from .appearance import obstruction
from .events import Ball
from .flight import (Arc, Localization, Release, _arrival, _relative, _transitions, arcs)
from .groups import trusted_span
from .media import frames
from .sky import Flight, measure
from .tracks import Person, Scene, associate


@dataclass
class Launch:
    crop: tuple[int, ...]
    arc: Arc
    frames: list[Scene]
    choices: list[Release]
    span: dict[int, Person]


def _crop(video, flight: Flight, scale: int):
    p = flight.points[0]
    x, y, w = flight.rim
    diameter = median(o.d for o in flight.points[:4])*w
    side = min(video.height, video.width, round(scale*diameter))
    if diameter < 14 or side < diameter*12:
        return None
    dx = min(2.9*diameter, max(-2.9*diameter, 1.5*(p.x-flight.points[4].x)*w))
    left = max(0, min(video.width-side, round(x+p.x*w+dx-.5*side)))
    top = max(0, min(video.height-side, round(y+p.y*w+4.8*diameter-.5*side)))
    return left, top, side, side


def _observe(model, tools, video, start, stop, crop, size, rim):
    x, y, w, h = crop
    seen = []
    for f in frames(tools, video, start, stop, width=4096, crop=crop):
        if len(seen) >= 56:
            return []
        def intact(p):
            return min(p.l, p.t, w-p.r, h-p.b) > 2
        people = [p.shift(x, y) for p in model.persons(f.image) if intact(p)]
        bodies = [Person(p, None, obstruction(p, people)) for p in people]
        balls = [Ball(f.pts, p.x+x, p.y+y, sqrt(p.w*p.h), p.conf)
                 for p in model.objects(f.image, size=size)[0] if intact(p) and .48 < p.w/p.h < 2.1]
        seen.append(Scene(f.pts, bodies, balls, rim))
    return seen


def _aligned(arc, sky, base):
    lookup = {p.pts: p for p in sky.points}
    hits = [p for p in arc.points if p.pts in lookup and
            hypot(p.x-lookup[p.pts].x, p.y-lookup[p.pts].y) < .32*p.d]
    return (len(hits) >= 3 and (hits[0].pts-sky.points[0].pts)*base*1000 <= 60
            and (hits[-1].pts-hits[0].pts)*base*1000 >= 60)


def _departed(p, observed, sky, base):
    if (len(p.held) < 3 or len(p.depart) < 2 or p.score < .86 or
            (p.pts-p.held[0])*base*1000 < 80 or (p.pts-p.held[-1])*base*1000 > 60):
        return False
    # The first measured free flight decides timing, not the detector score.
    # A ball already in flight before the alleged possession is a veto.
    if not -.24 <= (p.pts-sky.points[0].pts)*base <= .02:
        return False
    before = [t for t in p.held if 60 <= (p.pts-t)*base*1000 <= 240
              and (sky.points[0].pts-t)*base*1000 <= 320]
    if len(before) < 2 or median(sky.deviation(observed[t]) for t in before) < .57:
        return False
    post = [q for t, q in observed.items() if 0 <= (t-p.pts)*base <= .21]
    return (len(post) >= 4 and sky.deviation(observed[p.pts]) <= .195 and
            all(sky.deviation(q) <= .27 for q in post) and
            not any(sky.deviation(observed[t]) <= .195 and (p.pts-t)*base > .055 for t in before))


def _local(scenes, crop, sky, target, base):
    routes = [(j, f) for j, f in enumerate(arcs(scenes, base)) if _aligned(f, sky, base)]
    if len(routes) != 1:
        return None
    j, arc = routes[0]
    if arc.contests or arc.breaks:
        return None
    by_pts = {p.pts: p for p in arc.points}
    index = {s.pts: s for s in scenes}
    tracks = associate(scenes, base, joint=True)
    options = _transitions(j, arc, target, index, tracks, base, Counter())
    if len({p.key for p in options}) != 1:
        return None
    strict = associate(scenes, base)
    reverse = associate([Scene(-s.pts, s.people, [], s.rim) for s in reversed(scenes)], base, joint=True)
    guards = _transitions(j, arc, target, index, strict, base, Counter())
    if len({p.key for p in guards}) != 1:
        return None
    candidates = []
    for p in options:
        if not _departed(p, by_pts, sky, base):
            continue
        guard = next((g for g in guards if g.pts == p.pts and g.box == p.box), None)
        common = trusted_span(tracks, p, strict, guard, reverse, base)
        if set(p.held+p.depart) <= common:
            candidates.append(p)
    if not candidates:
        return None
    return Launch(crop, arc, scenes, candidates, tracks.traces[candidates[0].key].points)


def _background(ball, point, rim, views, base):
    """A much smaller stationary ball must remain separately visible on both scales."""
    x, y, w = rim
    if (ball.d >= .49*w*point.d or
            hypot(ball.x-x-point.x*w, ball.y-y-point.y*w) < 1.68*point.d*w):
        return False
    for view in views:
        seq = [s for s in view.frames if abs(s.pts-point.pts)*base <= .26]
        stamps = [s.pts for s in seq if any(p.conf > .055 and .7 < p.d/ball.d < 1.4 and
                  hypot(ball.x-p.x, ball.y-p.y) < .52*ball.d for p in s.balls)]
        if (point.pts not in stamps or len(stamps) < 8 or
                (point.pts-stamps[0])*base < .10 or (stamps[-1]-point.pts)*base < .10 or
                any((q-p)*base > .085 for p, q in zip(stamps, stamps[1:]))):
            return False
    return True


def _body_check(scene, person, point, rim, local, base, aside):
    """Reject rival holds even when the competing body has no track."""
    x, y, w = rim
    for ball in scene.balls:
        delta = hypot((ball.x-x)/w-point.x, (ball.y-y)/w-point.y)
        if ball.conf >= .15 and .43*point.d < delta < 2.4*point.d:
            if not _background(ball, point, rim, local, base):
                return False
            aside[point.pts] = ball.compact()
    for other in scene.people:
        if other is person or other.box.conf < .23:
            continue
        u, v, d = _relative(other.box, point, rim)
        if (.055 < d < .255 and -.18 < v < .45 and
                abs(u) < .5*other.box.w/other.box.h + .04):
            return False
    return True


def _native_dispute(left, right, sky, scenes, base, read_native):
    """Check both sampling phases before choosing a release on the wide clock.

    A shared time is a useful place to ask the reviewer, never a player label.
    The supplemental original frames can only veto a release, not establish one.
    """
    times = [s.pts for s in left.frames]
    if sum(15 <= (b-a)*base*1000 <= 26 for a, b in zip(times, times[1:])) < 4:
        return None
    common = sorted({p.pts for p in left.choices} & {p.pts for p in right.choices})
    if not common:
        return None
    origin = common[0]
    expected = [t for t in times if -200 <= (t-origin)*base*1000 <= 180]
    right_times = [s.pts for s in right.frames if -200 <= (s.pts-origin)*base*1000 <= 180]
    def disputed(t, reason, **context):
        return dict(stage="contested_launch", reason=reason, review_pts=t, first=origin,
                    expected_pts=expected, **context)
    if (len(expected) > 27 or expected != right_times or origin not in expected or
            any(not 15 <= (b-a)*base*1000 <= 26 for a, b in zip(expected, expected[1:]))):
        return disputed(origin, "irregular_cadence")
    known = {s.pts: s for s in scenes}
    if not set(expected) <= known.keys():
        extra, repeated = read_native(expected[0], expected[-1]+1, known)
        if (repeated or [s.pts for s in extra] != expected or
                any(s.pts in known and s is not known[s.pts] for s in extra)):
            return disputed(origin, "duplicate_or_missing")
        known.update((s.pts, s) for s in extra)
    views = (left, right)
    points = [{p.pts: p for p in view.arc.points} for view in views]
    for t in expected:
        if t not in points[0] or t not in points[1]:
            continue
        if t not in left.span or t not in right.span:
            return disputed(t, "lost_body")
        full = known[t]
        close = [o for o in full.people if min(o.box.iou(v.span[t].box) for v in views) >= .47]
        if len(close) != 1:
            return disputed(t, "competing_people" if close else "lost_body",
                             boxes=[o.box.rounded() for o in close])
        body, = close
        for sample in points:
            if not _body_check(full, body, sample[t], sky.rim, views, base, {}):
                return disputed(t, "unclear_contact", ball=sample[t].compact(),
                                 boxes=[o.box.rounded() for o in full.people if o.box.conf >= .23])
    return None


def _synchronize(left, right, sky, scenes, tracks, base):
    if abs(left.choices[0].pts-right.choices[0].pts)*base*1000 > 60:
        return None
    wide = {s.pts: s for s in scenes}
    pool = [(p, q) for p in left.choices for q in right.choices if p.pts == q.pts and p.pts in wide]
    if not pool:
        return None
    p, q = pool[0]
    if (p.pts-min(left.choices[0].pts, right.choices[0].pts))*base > .046:
        return None
    held = tuple(sorted(t for t in set(p.held) & set(q.held) if (p.pts-t)*base*1000 < 200))
    depart = tuple(sorted(set(p.depart) & set(q.depart)))
    if (len(held) < 3 or len(depart) < 2 or (p.pts-held[0])*base*1000 < 80 or
            (p.pts-held[-1])*base*1000 > 60 or (depart[0]-p.pts)*base*1000 > 180):
        return None
    candidates = [(k, o) for k, o in tracks.at[p.pts].items()
                  if min(o.box.iou(p.box), o.box.iou(q.box)) >= .56]
    if len(candidates) != 1:
        return None
    key, person = candidates[0]
    trace = tracks.traces[key].points
    a, b = [{r.pts: r for r in view.arc.points} for view in (left, right)]
    l, r = [{s.pts: s for s in view.frames} for view in (left, right)]
    blocked = False
    overlap = []
    aside = {}
    def clear(view, body, point):
        return _body_check(view, body, point, sky.rim, (left, right), base, aside)

    for t in held + (p.pts,) + depart:
        if (hypot(a[t].x-b[t].x, a[t].y-b[t].y) > .25*min(a[t].d, b[t].d) or
                not .74 <= a[t].d/b[t].d <= 1.35 or
                left.span[t].box.iou(right.span[t].box) < .56):
            return None
        views = [(l[t], left.span[t]), (r[t], right.span[t])]
        if t in wide:
            o = trace.get(t)
            if not o or min(o.box.iou(v.box) for _, v in views) < .47:
                return None
            views.append((wide[t], o))
            overlap.append(t)
            blocked |= (t, key) in tracks.ambiguous
        if not all(clear(view, body, a[t]) for view, body in views):
            if t <= p.pts:
                return None
            blocked = True
    for t, box in sky.proof["first_body"]:
        if t not in trace or trace[t].box.rounded() != box:
            return None
    # Preserve earlier, independently measured hold frames for the wide
    # check only when every view saw the same single body and ball. The
    # sparse wide pass may sample either parity of a 50 fps source.
    earlier = sorted((set(p.held) & set(q.held) & set(wide))-set(held), reverse=True)
    for t in earlier:
        if (t not in trace or (t, key) in tracks.ambiguous or
                hypot(a[t].x-b[t].x, a[t].y-b[t].y) > .25*min(a[t].d, b[t].d) or
                not .74 <= a[t].d/b[t].d <= 1.35 or
                min(left.span[t].box.iou(right.span[t].box), trace[t].box.iou(left.span[t].box),
                    trace[t].box.iou(right.span[t].box)) < .56 or
                not all(clear(view, body, a[t]) for view, body in
                        ((l[t], left.span[t]), (r[t], right.span[t]), (wide[t], trace[t])))):
            break
        held = (t, *held)
        overlap.insert(0, t)
    if sum(t < p.pts for t in overlap) < 2 or not any(t > p.pts for t in overlap):
        return None
    # Check both local tracks continuously between hold and separation, not
    # just at timestamps where the detector found the ball in both crops.
    for t in l:
        if not held[0] <= t <= depart[0]:
            continue
        if (t not in left.span or t not in right.span or
                left.span[t].box.iou(right.span[t].box) < .50):
            return None
        if t in wide and (t not in trace or trace[t].box.iou(left.span[t].box) < .45):
            return None
        for point in (a.get(t), b.get(t)):
            if not point:
                continue
            if not clear(l[t], left.span[t], point) or not clear(r[t], right.span[t], point):
                if t <= p.pts:
                    return None
                blocked = True
    release = replace(p, key=key, box=person.box, held=held, depart=depart,
                      score=min(p.score, q.score), change=min(p.change, q.change),
                      fit_error=max(p.fit_error, q.fit_error))
    return release, blocked or bool(aside), overlap, list(aside.values())


def _wide_guard(left, p, scenes, tracks, strict, base):
    """Require a third, wide-view possession decision before using any clothing."""
    index = {s.pts: s for s in scenes}
    arc = Arc([o for o in left.arc.points if o.pts in index])
    choices = []
    for assignment in (tracks, strict):
        body = next((k for k, o in assignment.at[p.pts].items()
                     if o is tracks.at[p.pts][p.key]), None)
        if body is None:
            return None
        results = _transitions(p.ball, arc, p.arrival, index, assignment, base, Counter())
        if {v.key for v in results} != {body} or not any(
                abs(v.pts-p.pts)*base <= .06 and v.score >= .86 for v in results):
            return None
        choices.append(replace(p, key=body))
    return choices[-1]


def reconcile(sky, left, right, scenes, tracks, strict, base, old, route):
    agreement = _synchronize(left, right, sky, scenes, tracks, base)
    if not agreement:
        return None
    p, blocked, overlap, aside = agreement
    if any(o.key != p.key or abs(o.pts-p.pts)*base*1000 > 120 for o in old.choices):
        return None
    # The detector is responsible for the end of travel. Do not substitute
    # a motion centroid for a missing rim detection.
    arrival = sky.proof["rim_match"][-1]
    p = replace(p, arrival=arrival, ball=0)
    guard = None if blocked else _wide_guard(left, p, scenes, tracks, strict, base)
    path = {o.pts: o for o in sky.points}
    path.update({o.pts: o for o in left.arc.points if o.pts >= p.held[0]})
    path.update({o.pts: o for o in route if o.pts in sky.proof["rim_match"]})
    ordered = [path[t] for t in sorted(path) if p.held[0] <= t <= arrival]
    if max((q.pts-o.pts)*base for o, q in zip(ordered, ordered[1:])) > .125:
        return None
    proof = dict(sky.proof, stage="measured_launch", baseline=old.reason,
                 views=[dict(crop=list(v.crop), measured=[o.compact() for o in v.arc.points],
                             first=v.choices[0].pts, frames=len(v.frames),
                             held=list(next(c.held for c in v.choices if c.pts == p.pts)))
                        for v in (left, right)],
                 native_pts=[s.pts for s in left.frames],
                 shared=overlap, position_only=guard is None, separate_ball=aside)
    return Localization("suggested", p, [p], old.diagnostics, ordered), guard, proof


def recover(model, tools, video, scenes, tracks, strict, target, route, flights, old, *, read_native=None, missing_sky=None):
    """Attempt at most one full-width test and two bounded crops per event."""
    base = video.base
    if (old.reason not in ("no_departure", "missing_route", "interrupted_flight") or
            len(old.choices) > 1 or old.diagnostics.get("competing_ball") or
            sum(_arrival(f, target, base, route) is not None for f in flights) > 1):
        return None
    sky = measure(tools, video, scenes, target, route,
                  **({"missing_sky": missing_sky} if missing_sky is not None else {}))
    if not sky:
        return None
    origin = sky.points[0].pts
    start = max(scenes[0].pts, origin-video.ticks(540))
    stop = min(scenes[-1].pts, origin+video.ticks(245))
    if ((origin-start)*base < .32 or (stop-origin)*base < .14 or
            any(start <= t <= target for f in flights for t in f.contests)):
        return None
    areas = [_crop(video, sky, factor) for factor in (17, 23)]
    if None in areas or areas[0][2]*1.12 > areas[1][2]:
        return None
    parts = []
    for crop, size in zip(areas, (512, 640)):
        observed = _observe(model, tools, video, start, stop, crop, size, sky.rim)
        proposal = _local(observed, crop, sky, target, base)
        if not proposal:
            return None
        parts.append(proposal)
    if read_native:
        dispute = _native_dispute(*parts, sky, scenes, base, read_native)
        if dispute:
            dispute["baseline"] = old.reason
            return Localization("unclear_contact", choices=old.choices, diagnostics=old.diagnostics,
                                path=old.path), None, dispute
    return reconcile(sky, *parts, scenes, tracks, strict, base, old, route)
