"""Supplement position only, never a basket, an identity or a detector path."""
from __future__ import annotations

from fractions import Fraction
from math import hypot
from statistics import median

import numpy as np

from . import airborne, arm_lift, flight, reach, shirt_lift
from .events import Ball
from .groups import trusted_span
from .media import frames
from .vision import is_repeat


def _position(scene, point):
    x, y, w = scene.rim
    return Ball(point.pts, x+w*point.x, y+w*point.y, w*point.d, point.conf)


def _clock(stamps, repeats, base):
    """Keep PTS. Use an additional geometric test only for regular duplicated exposures."""
    deleted = sorted(t for t in repeats if stamps[0] < t < stamps[-1])
    times = sorted(stamps+deleted)
    steps = [b-a for a, b in zip(times, times[1:])]
    if not steps or len(set(steps)) != 1 or not .023 <= steps[0]*base <= .043:
        return None
    if not deleted:
        return steps[0]*base
    period = {(b-a)//steps[0] for a, b in zip(deleted, deleted[1:])}
    if len(period) != 1:
        return None
    n = period.pop()
    if (not 4 <= n <= 10 or max(deleted[0]-times[0], times[-1]-deleted[-1]) >= n*steps[0]):
        return None
    return steps[0]*base*Fraction(n, n-1)


def _ballistics(points, repeated, base, rim, distant):
    """All hold-out partitions must agree. Fits never provide missing ball positions."""
    stamps = [p.pts for p in points]
    step = _clock(stamps, repeated, base)
    if not step or len(points) < 15:
        return None
    independent = [Ball(i, p.x, p.y, p.d, p.conf) for i, p in enumerate(points)]
    stats = []
    tests = [(independent, step)]
    if distant:
        tests.append((points, base))
    for seq, clock in tests:
        for i in range(3):
            start = 3 if distant else 1
            train = [p for j, p in enumerate(seq) if j >= start and j % 3 != i]
            held = [p for j, p in enumerate(seq) if j >= start and j % 3 == i]
            fit = airborne._projection(train, held, clock, rim, complete=True)
            if not fit:
                return None
            report, deviation = fit
            if seq is independent:
                if (distant and (max(deviation(p) for p in seq[:3]) > .18 or report["max_error"] > .19)
                        or not distant and deviation(seq[1]) > .20):
                    return None
            stats.append(report)
    return dict(pts=stamps, period=[step.numerator, step.denominator], fits=stats)


def _overlap(arc, route, scenes, base, distant):
    # Require one-to-one observations on independent exposures, not nearest timestamps.
    by_pts = {p.pts: p for p in route}
    if len(by_pts) != len(route) or any(p.d <= 0 for p in route):
        return []
    common = [p for p in arc.points if p.pts in by_pts and
              min(p.conf, by_pts[p.pts].conf) >= .3 and by_pts[p.pts].y < -.45]
    if len(common) < (2 if distant else 5):
        return []
    for p in common:
        q = by_pts[p.pts]
        if (p.pts not in scenes or not arm_lift._one(scenes[p.pts], p)
                or hypot(p.x-q.x, p.y-q.y) > .23*min(p.d, q.d) or not .78 < p.d/q.d < 1.29):
            return []
    if (common[0].y > -.9 or common[-1].y-common[0].y < .32
            or any(not 0 < (b.pts-a.pts)*base <= .085 or b.y <= a.y for a, b in zip(common, common[1:]))):
        return []
    return [p.pts for p in common]


def _second_ball(at, stamps, points):
    """Do not ignore a persistent weak rival just because it cannot start an arc."""
    previous = []
    for t in stamps:
        if t not in points:
            previous = []
            continue
        main = _position(at[t], points[t])
        nearby = [p for p in at[t].balls if p.conf >= .06 and .52*main.d <= p.d <= 1.6*main.d
                  and .34*main.d < hypot(p.x-main.x, p.y-main.y) < 5*main.d]
        if any(hypot(p.x-q.x, p.y-q.y) < 2.2*max(q.d, p.d) and .70 < q.d/p.d < 1.42
               for p in nearby for q in previous):
            return True
        previous = nearby
    return False


def _windows(scenes, tracks, strict, reverse, arcs, event, base, distant):
    at = {s.pts: s for s in scenes}
    stamps = list(at)
    path = (event["passage"]["approach"] + [event["path"][-1]] if distant else
            [p for p in event["path"] if p[0] <= event["passage"]["contact"]])
    route = [Ball(*p) for p in path]
    target = event["pts"]
    links = [(i, f) for i, f in enumerate(arcs) if flight._arrival(f, target, base, route) is not None]
    if len(links) != 1 or len(at) != len(scenes):
        return []
    index, arc = links[0]
    common = _overlap(arc, route, at, base, distant)
    if not common or (target-common[-1])*base > .19 or arc.exit_pts or arc.breaks:
        return []
    points = {p.pts: p for p in arc.points}
    finish = stamps.index(common[-1])
    if distant:
        trials = [flight.localize(scenes, m, target, base, route=route, flights=arcs) for m in (tracks, strict)]
        if any(not z.selected or z.selected.ball != index or z.diagnostics.get("arrivals") != 1
               or len(z.choices) != 1 or z.selected.score < .85 or len(z.selected.held) < 5
               or len(z.selected.depart) < 4 for z in trials):
            return []
        a, b = (z.selected for z in trials)
        if a.pts != b.pts or a.pts not in at:
            return []
        trusted = trusted_span(tracks, a, strict, b, reverse, base)
        options = [stamps.index(a.pts)+1]
    else:
        options = range(3, finish-12)
    found = []
    for i in options:
        if i < 3 or i+2 >= finish or stamps[i] not in points:
            continue
        t, point = stamps[i], points[stamps[i]]
        if distant:
            if not .85 <= (common[-1]-t)*base <= 1.55 or abs(point.x) < 4.:
                continue
        elif not (.35 <= (common[0]-t)*base <= .91 and abs(point.x) < 2.5 and .18 < point.y < 2.2):
            continue
        lift = stamps[i-3:i+3]
        times = stamps[i:finish+1]
        if (_second_ball(at, lift[:3]+times, points)
                or any(n not in points or points[n].conf < .3 for n in lift)
                or any(lift[0] <= u <= target for u in arc.contests)
                or any(not 0 < (n-m)*base <= .085 for m, n in zip(lift[:3]+times, lift[1:3]+times))
                or np.max(np.ptp([at[n].rim for n in lift[:3]+times], axis=0)) > .12*at[t].rim[2]):
            continue
        balls = [arm_lift._one(at[n], points[n]) for n in lift]
        if not all(balls):
            continue
        d = median(b.d for b in balls)
        if not 25 <= d <= 68 or any(not .8*d <= p.d <= 1.23*d for p in balls):
            continue
        if distant:
            if not set(lift).issubset(trusted) or not all(
                    .3*d < p.y-q.y < 1.3*d and abs(p.x-q.x) < 1.12*d for p, q in zip(balls, balls[1:])):
                continue
            bodies = [tracks.at[n][a.key] for n in lift]
        else:
            if (not arm_lift._rising(balls, d, base)
                    or any(n not in points or points[n].conf < .23 or not arm_lift._one(at[n], points[n])
                           for n in times)):
                continue
            bodies = None
        found.append((lift, balls, bodies, times, points, common))
    return found if len(found) <= 7 else []


def _measure(model, tools, video, at, times, points, repeats, check):
    """Recover weak or missing airborne samples with bounded native crops.

    Interpolation places a search window only. Both detector sizes must see the
    same single actual ball, including on each missing full-court observation.
    """
    known = {t: _position(at[t], points[t]) for t in times if t in points}
    if times[0] not in known or times[-1] not in known or not 20 <= len(times) <= 44:
        return None
    weak = {i for i, t in enumerate(times) if t not in known or known[t].conf < .32}
    probes = {0, 1, len(times)-2, len(times)-1}
    for i in weak:
        probes.update((i-1, i, i+1))
    if min(probes) < 0 or max(probes) >= len(times) or len(probes) > 20:
        return None
    if any((b-a)*video.base > .18 for a, b in zip(known, list(known)[1:])):
        return None
    tiles = {}
    for t in times:
        x, y, d = (float(np.interp(t, list(known), [getattr(p, k) for p in known.values()]))
                   for k in ("x", "y", "d"))
        if not 22 < d <= 72:
            return None
        tiles[t] = (2*round((x-2.5*d)/2), 2*round((y-2.5*d)/2), 2*round(2.5*d))
    l = min(x for x, _, _ in tiles.values())
    top = min(y for _, y, _ in tiles.values())
    w = max(x+d-l for x, _, d in tiles.values())
    h = max(y+d-top for _, y, d in tiles.values())
    if (min(l, top) < 0 or l+w > video.width or top+h > video.height or w*h > 1300000):
        return None
    wanted = {times[i] for i in probes}
    previous, sequence, observed = None, [], []
    for f in frames(tools, video, times[0], times[-1]+1, crop=(l, top, w, h), width=4096):
        t = f.pts
        check()
        if previous is not None:
            # Require both the full-view copy flag and a copy in the last
            # ball patch. Distant compression noise is not evidence of motion.
            old, region = previous
            if is_repeat(old, f.image[region]):
                if t not in repeats or t in at:
                    return None
                continue
        if t not in at or t not in tiles:
            return None
        sequence.append(t)
        x, y, size = tiles[t]
        region = np.s_[y-top:y-top+size, x-l:x-l+size]
        image = f.image[region]
        previous = image, region
        if t not in wanted:
            continue
        if image.shape[:2] != (size, size):
            return None
        pair = []
        for scale in (320, 512):
            found, _ = model.objects(image, size=scale)
            if len(found) != 1:
                return None
            p, = found
            if (p.conf < .40 or not .14*size < p.w < .26*size or not .76 < p.w/p.h < 1.32
                    or hypot(p.x-.5*size, p.y-.5*size) > .105*size):
                return None
            pair.append(Ball(t, x+p.x, y+p.y, .5*(p.w+p.h), p.conf))
        if (not airborne._agree(*pair) or (t in known and not airborne._agree(known[t], pair[0]))):
            return None
        observed.append([p.compact() for p in pair])
        known[t] = pair[0]
    if sequence != times or any(t not in known for t in times):
        return None
    for t in times:
        p = known[t]
        rivals = [b for b in at[t].balls if b.conf >= .06 and .45*p.d < b.d < 1.85*p.d
                  and hypot(b.x-p.x, b.y-p.y) <= 4*p.d]
        if len(rivals) > 1 or any(not airborne._agree(q, p) for q in rivals):
            return None
        if t > times[1] and any(o.box.conf >= .20 and o.box.h > 3.6*p.d
                                and abs(o.box.x-p.x) <= .5*o.box.w+.85*p.d
                                and o.box.t-1.3*p.d < p.y < o.box.b for o in at[t].people):
            return None
    return [known[t] for t in times], observed


def _torso(stamps, images, balls, bodies, at, origin):
    x, y = origin
    local = [Ball(p.pts, p.x-x, p.y-y, p.d, p.conf) for p in balls]
    samples = shirt_lift.locate([images[t] for t in stamps], local, bodies is None)
    if not samples:
        return None
    d = median(p.d for p in balls)
    support = []
    for i, (panel, arm, guide) in enumerate(samples):
        t, p = stamps[i], balls[i]
        cx, cy = x+panel.center[0], y+panel.center[1]
        people = [o for o in at[t].people if o.box.conf >= .40 and 5.5*d < o.box.h < 11*d
                  and o.box.l < cx < o.box.r and abs(o.box.x-cx) < .82*d
                  and .20 < (cy-o.box.t)/o.box.h < .61]
        if len(people) != 1:
            return None
        if bodies is not None and (people[0] is not bodies[i] or bodies[i].occlusion > .14
                or any(q is not bodies[i] and q.box.conf >= .20 and q.box.h > 3.6*d
                       and q.box.l-.9*d < p.x < q.box.r+.9*d and q.box.t-1.6*d < p.y < q.box.b
                       for q in at[t].people)):
            return None

        def source(xy):
            return [round(x+xy[0], 2), round(y+xy[1], 2)]
        support.append(dict(pts=t, center=source(panel.center), area=round(panel.area, 3),
                            source=people[0].box.rounded(), cuff=source(arm.cuff),
                            shoulder=source(arm.shoulder), gap=round(arm.gap, 3),
                            guide=source(guide.cuff) if guide else None))
    if support[0]["center"][1]-support[3]["center"][1] < .4*d:
        return None
    cx, cy = support[3]["center"]
    box = [cx-.59*d, cy-.86*d, cx+.59*d, cy+.86*d]
    return [round(n, 2) for n in box], support


def _same_passage(event):
    """A descent may already have an independently verified net response.

    Reuse neither a neighbouring response nor a different-scale approach. All
    points including the contact must belong to this exact observed path.
    """
    proof = event.get("passage") or {}
    mesh = proof.get("mesh") or {}
    if (event["reason"] != "observed_descent" or proof.get("previous") != event["reason"]
            or proof.get("contact") != event["pts"] or proof.get("alternate") is not False
            or proof.get("lead_in") or mesh.get("lateral") is not False or not mesh.get("after")
            or not mesh.get("peak") or proof.get("dwell") or proof.get("supporting_records")):
        return False
    approach, exit_path = proof.get("approach") or [], proof.get("exit") or []
    if (len(approach) < 5 or len(exit_path) < 2 or approach[-1][0] != event["pts"]
            or not event["pts"] < mesh["peak"][0] < mesh["after"][-1][0]):
        return False
    route = event["path"]
    observed = {row[0]: row for row in route}
    chain = [*approach, *exit_path]
    return (len(observed) == len(route) and all(a[0] < b[0] for a, b in zip(chain, chain[1:]))
            and all(observed.get(p[0]) == p for p in chain))


def eligible(event, initial):
    if (event["result"] != "likely" or not event.get("passage") or not event.get("path")
            or event["conflicts"] or initial.choices or initial.selected
            or any(event.get(k) for k in ("projection", "launch_probe", "shot_anchor"))):
        return False
    if initial.reason == "missing_route":
        return bool(event["passage"].get("mesh", {}).get("net_pull"))
    return (initial.reason == "no_departure" and initial.diagnostics.get("arrivals") == 1
            and not initial.diagnostics.get("competing_ball")
            and (event["reason"] == "net_passage" or _same_passage(event)))


def verify(model, tools, video, scenes, tracks, strict, reverse, arcs, event, initial, repeats, check):
    distant = initial.reason == "missing_route"
    if not eligible(event, initial):
        return None
    peer = flight.localize(scenes, strict, event["pts"], video.base,
                           route=[Ball(*p) for p in event["path"]], flights=arcs)
    if not eligible(event, peer) or peer.reason != initial.reason:
        return None
    found = _windows(scenes, tracks, strict, reverse, arcs, event, video.base, distant)
    if not found:
        return None
    all_balls = {p.pts: p for _, balls, *_ in found for p in balls}
    stamps = sorted(all_balls)
    d = max(p.d for p in all_balls.values())
    left = 2*round((min(p.x for p in all_balls.values())-2.55*d)/2)
    top = 2*round((min(p.y for p in all_balls.values())-1.25*d)/2)
    width = 2*round((max(p.x for p in all_balls.values())+2.55*d-left)/2)
    height = 2*round((max(p.y for p in all_balls.values())+5*d-top)/2)
    if (min(left, top) < 0 or left+width > video.width or top+height > video.height
            or width*height*len(stamps)*3 > 14*1024**2):
        return None
    images = reach._sample(tools, video, stamps, (left, top, width, height), check)
    if not images:
        return None
    at = {s.pts: s for s in scenes}
    answers = []
    for lift, balls, bodies, times, points, common in found:
        result = _torso(lift, images, balls, bodies, at, (left, top))
        if result:
            answers.append((result, lift, balls, times, points, common))
    if len(answers) != 1:
        return None
    (box, views), lift, balls, times, points, common = answers[0]
    if distant:
        result = _measure(model, tools, video, at, times, points, repeats, check)
        if not result:
            return None
        measured, reread = result
    else:
        measured = [_position(at[t], points[t]) for t in times]
        reread = []
    proof = _ballistics(measured, repeats, video.base, at[times[0]].rim, distant)
    if not proof:
        return None
    proof.update(views=views, overlap=common, reread=reread, baseline=initial.reason,
                 source_balls=[p.compact() for p in balls])
    return (dict(pts=lift[3], box=box, method="distant_sleeve" if distant else "guided_lift",
                 coupled=lift[:3], departed=lift[4:]), proof)
