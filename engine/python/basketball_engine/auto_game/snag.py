"""A trapped ball can pull a net sideways before falling clear.

Two triggers may only be reconciled when both original approaches, the weak
fragment at the turn and the actual exit belong to one observed ball. Preserve
both records if any other passage, structure or competing attempt is present.
"""
from __future__ import annotations

from copy import deepcopy
from math import hypot

from . import lateral, net_pull
from .events import Ball
from .media import frames
from .passage import Transit, Witness, response
from .silhouette import patch
from .time_guard import stationary
from .vision import Box, is_repeat


def _pair(events, base):
    if len(events) != 2 or any(
            e["result"] != "review" or e["conflicts"] or e["channels"] != ["ball"]
            or any(e.get(k) for k in ("passage", "projection", "launch_probe", "shot_anchor"))
            or len(e["seeds"]) != 1 or e["seeds"][0].get("hold")
            or len(e["seeds"][0]["evidence"]) != 2
            or any(p["direction"] != "unknown" for p in e["pixels"]) for e in events):
        return None
    first, other = events
    if (first["reason"] != "weak_observation" or other["reason"] != "no_crossing"
            or first["id"] == other["id"] or first["hoop"] != other["hoop"]
            or first["epoch"] != other["epoch"] or first["cross_x"] is None
            or abs(first["cross_x"]) > .18 or not first["path"] or other["path"]):
        return None
    a, b, c, d = [Ball(*row) for e in events for row in e["seeds"][0]["evidence"]]
    t = first["pts"]
    if (not a.pts < b.pts < t < c.pts < d.pts or c.pts != other["pts"]
            or b.pts != first["seeds"][0]["pts"] or c.pts != other["seeds"][0]["pts"]
            or not .09 <= (b.pts-a.pts)*base <= .18 or not .09 <= (d.pts-c.pts)*base <= .18
            or not .11 <= (c.pts-t)*base <= .32 or min(a.conf, b.conf, d.conf) < .40
            or not .07 <= c.conf < .2 or min(p.d for p in (a, b, c, d)) <= 0
            or not -1.68 < a.y < -.9 or not -.47 < b.y < -.15
            or c.x*d.x <= 0 or not .46 < abs(d.x) < .88 or not .18 < d.y < .55):
        return None
    return a, b, c, d


def _supports(anchors, route, grids):
    """The broad weak trigger supplies no vote. It must contain the only disk."""
    a, b, c, d = anchors
    if any(p.d <= 0 for p in route) or any(p.pts >= q.pts for p, q in zip(route, route[1:])):
        return False
    for grid in grids:
        for p in [a, b, d, *route]:
            if not grid.get(p.pts) or not lateral._agree(p, grid[p.pts][0]):
                return False
        if not grid.get(c.pts):
            return False
        q = grid[c.pts][0]
        if (q.conf < .45 or not 1.1 <= c.d/q.d <= 1.5
                or hypot(q.x-c.x, q.y-c.y) > .36*q.d or abs(c.y-q.y) > .14*q.d):
            return False
    return True


def _exposures(images, grids):
    source, repeated = {}, []
    last = None
    for t, image in images.items():
        if last is not None and is_repeat(source[last], image):
            for grid in grids:
                if bool(grid[t]) != bool(grid[last]):
                    return None
                if grid[t]:
                    p, q = grid[t][0], grid[last][0]
                    if hypot(p.x-q.x, p.y-q.y) > .08*p.d or not .9 < q.d/p.d < 1.12:
                        return None
            repeated.append(t)
            continue
        source[t] = image
        last = t
    return source, repeated


def inspect(events, rows, other, images, grid, rim_at, base):
    anchors = _pair(events, base)
    if (not anchors or not lateral._consistent(rows, other)
            or list(images) != [t for t, _ in rows]):
        return None
    grids = [dict(rows), dict(other)]
    start, prior, turn, release = anchors
    route = [Ball(*p) for p in events[0]["path"]]
    entered = events[0]["pts"]
    if (len(route) < 3 or route[-1].pts != entered or route[-2].pts != prior.pts
            or route[0].pts < start.pts or not _supports(anchors, route, grids)):
        return None
    distinct = _exposures(images, grids)
    if not distinct:
        return None
    series, repeated = distinct
    middle = [t for t in series if prior.pts < t < entered]
    if (any(p.pts not in series for p in anchors) or entered not in series or len(middle) != 1
            or (entered-prior.pts)*base > .08):
        return None
    cross, = middle
    first = rim_at(rows[0][0])
    joined, end = {}, None
    for t in series:
        pair = [lateral._project(p, rim_at(t), first) for lookup in grids for p in lookup[t]]
        if t < start.pts or end is not None:
            if any(-1.78 < p.y < 1.55 for p in pair):
                return None
            continue
        if t == cross:
            if pair:
                return None
        elif len(pair) != 2 or any(p.conf < .36 or not .42 < p.d < .72 for p in pair):
            return None
        joined[t] = pair
        if t > release.pts and min(p.y for p in pair) >= 1.43:
            end = t
    if end is None or len(joined) < 15:
        return None
    times = [prior.pts, cross, entered]
    sign = 1 if release.x > 0 else -1
    return _verify(series, grid, joined, times, turn.pts, release.pts, sign, base, first, grids, repeated)


def _verify(series, grid, joined, times, turn, release, sign, base, first, grids, repeated):
    prior, cross, entered = times
    proof = net_pull.verify(series, grid, joined, times, turn, sign, base)
    if not proof:
        return None
    # The one unseen tick has pixel evidence only and is never backfilled.
    def transit(table, second):
        seq = [table[t][0] for t in joined if t != cross]
        return Transit(tuple(p for p in seq if p.pts <= prior),
                       tuple(p for p in seq if p.pts >= release), True,
                       tuple(p for p in seq if entered <= p.pts < release),
                       tuple(second[t][-1] for t in joined if t != cross))

    patches = [(t, patch(im, grid)) for t, im in series.items()]
    if any(im is None for t, im in patches):
        return None
    tr = transit(joined, joined)
    mesh = response(patches, tr, base, joined)
    if not mesh or not mesh.get("new_states") or mesh["after"][0][0] <= release:
        return None
    proof.update(rim=list(first), origin=[first[0]-grid[0], first[1]-grid[1]],
                 repeated=repeated, turn=turn)
    return Witness(transit(*grids), {**mesh, "net_pull": proof})


def _dense_triggers(events, base):
    """Separate entry and outlet triggers in the presence of net motion.

    These are *requests* for a check. Neither trigger is a measurement of
    passage. Do not reinterpret a shot already vetoed for competing evidence.
    """
    if len(events) != 2:
        return None
    a, b = events
    if (a["reason"] != "weak_observation" or b["reason"] != "no_crossing" or b["path"]
            or a["hoop"] != b["hoop"] or a["epoch"] != b["epoch"] or a["id"] == b["id"]
            or a["cross_x"] is None or abs(a["cross_x"]) > .18 or len(a["path"]) < 3
            or not .11 <= (b["pts"]-a["pts"])*base <= .45
            or any(e["result"] != "review" or e["conflicts"]
                   or any(e.get(k) for k in ("passage", "projection", "launch_probe", "shot_anchor"))
                   or any(p["direction"] != "unknown" for p in e["pixels"]) for e in events)):
        return None
    triggers = []
    for e in events:
        seeds = e["seeds"]
        if (e["channels"] not in (["ball"], ["ball", "motion"])
                or sorted(s["channel"] for s in seeds) != e["channels"]
                or any(s.get("hold") or (s["channel"] == "motion"
                       and abs(s["pts"]-a["pts"])*base > .12) for s in seeds)):
            return None
        ball, = (s for s in seeds if s["channel"] == "ball")
        if len(ball["evidence"]) != 2:
            return None
        triggers.extend(Ball(*r) for r in ball["evidence"])
    first, upper, lower, tail = triggers
    if (first.pts >= upper.pts or not upper.pts < a["pts"] < lower.pts < tail.pts
            or not .09 <= (upper.pts-first.pts)*base <= .18
            or not .09 <= (tail.pts-lower.pts)*base <= .18
            or min(q.conf for q in triggers) < .40 or min(q.d for q in triggers) <= 0
            or first.y >= -.9 or upper.y >= -.15 or lower.x*tail.x <= 0 or tail.y <= lower.y):
        return None
    return triggers


def _fixed_visit(events, rows, other, images, grid, rim_at, base):
    """Require both original scales at *every* distinct exposure except the iron.

    The registration at the start is fixed before looking at the ball. The
    instantaneous boxes remain the coordinate system of the stored points.
    """
    seeds = _dense_triggers(events, base)
    if (not seeds or not lateral._consistent(rows, other) or list(images) != [t for t, _ in rows]):
        return None
    grids = [dict(rows), dict(other)]
    route = [Ball(*p) for p in events[0]["path"]]
    entered, prior = events[0]["pts"], route[-2].pts
    if (route[-1].pts != entered or prior >= entered or (entered-prior)*base > .08
            or any(a.pts >= b.pts for a, b in zip(route, route[1:]))):
        return None
    for p in seeds+route:
        found = [q for table in grids for q in table.get(p.pts, ())]
        if (not found or (len(found) < 2 and p.y > -1.78)
                or not all(q.conf >= .36 and lateral._agree(p, q) for q in found)):
            return None
    distinct = _exposures(images, grids)
    if not distinct:
        return None
    series, repeated = distinct
    between = [t for t in series if prior < t < entered]
    if (len(between) != 1 or prior not in series or entered not in series
            or any(q.pts not in series for q in seeds)):
        return None
    cross, = between
    first = rim_at(rows[0][0])
    joined, finished, weak = {}, False, []
    for t in series:
        pair = [lateral._project(p, rim_at(t), first) for table in grids for p in table[t]]
        if not joined and all(p.y < -1.78 for p in pair):
            continue
        if finished:
            if any(p.y <= 1.43 for p in pair):
                return None
            continue
        if t == cross:
            # At most one weak return at the edge. It can veto this explanation
            # but cannot replace a detection or the independent pixel test.
            if len(pair) > 1 or (pair and (pair[0].conf >= .12 or not .35 < pair[0].d < .8)):
                return None
            weak, pair = pair, []
        elif len(pair) != 2 or any(p.conf < .36 or not .42 < p.d < .72 for p in pair):
            return None
        joined[t] = pair
        if t > seeds[-1].pts and min(p.y for p in pair) >= 1.43:
            finished = True
    if (not finished or len(joined) < 15 or prior not in joined or cross not in joined
            or entered not in joined or seeds[1].pts not in joined or seeds[2].pts not in joined):
        return None
    turns = [min((t for t in joined if t > entered), key=lambda t: joined[t][i].y) for i in (0, 1)]
    if abs(turns[0]-turns[1])*base > .05:
        return None
    turn = min((t for t in joined if t > entered), key=lambda t: sum(p.y for p in joined[t]))
    sign = 1 if seeds[-1].x > 0 else -1
    release = next((t for t in joined if t > turn and all(
        sign*p.x > .50 and p.y > .2 for p in joined[t])), None)
    if release is None or release > seeds[-1].pts:
        return None
    witness = _verify(series, grid, joined, [prior, cross, entered], turn, release, sign,
                      base, first, grids, repeated)
    if not witness:
        return None
    before, after = [p.d for p in joined[prior]], [p.d for p in joined[entered]]
    if not .83 < min(before+after)/max(before+after) <= 1:
        return None
    proof = witness.mesh["net_pull"]
    if weak:
        p, = weak
        x, y = next((x, y) for t, x, y in proof["centers"] if t == cross)
        # Require the measured disk centre inside this sole weak detection.
        if hypot(p.x-x, p.y-y) >= .5*p.d:
            return None
    proof["fixed_visit"] = dict(weak=[p.compact() for p in weak], turns=turns,
                               measured=[t for t in joined if t != cross])
    return witness


def _bracket(info, video, reference, times, registration):
    """Independent raw hoop observations before and after the complete ball passage."""
    x, y, w = reference
    before, after = [], []
    for t, *coords, conf in info["observations"]:
        if conf < .48 or t not in registration["observations"]:
            continue
        a, b, d = Box(*coords).rim(video.width, video.height)
        if not .90 < d/w < 1.10 or hypot(a-x, b-y) > .09*w:
            continue
        if .10 <= (times[0]-t)*video.base <= .75:
            before.append(t)
        if .10 <= (t-times[-1])*video.base <= .75:
            after.append(t)
    return [max(before), min(after)] if before and after else None


def check_registered(events, rows, other, info, context, rim_at, tools, video, tick, *, alternate_pts):
    """A brief detector contraction is distinct from real movement of the board."""
    if (not _dense_triggers(events, video.base) or not lateral._consistent(rows, other)
            or not 26 <= len(rows) <= 64):
        return None
    stable = stationary(context, info, rows[0][0], rows[-1][0], video.base)
    if not stable:
        return None
    x, y, w = rim_at(rows[0][0])
    at = events[0]["pts"]
    sequence = [(t, *rim_at(t)) for t, _ in rows]
    # An initial and recovered registration are both required. No search over scales.
    if (not .82*w < rim_at(at)[2] <= .90*w
            or not all(.82*w < d < 1.10*w and hypot(a-x, b-y) <= .09*w for _, a, b, d in sequence)
            or sum(.96*w <= d <= 1.04*w for t, _, _, d in sequence if (at-t)*video.base >= .18) < 5
            or not all(.94*w <= d <= 1.06*w for _, _, _, d in sequence[-2:])):
        return None
    sample = _sample(rows, info, events[0]["epoch"], context["coverage"], (x, y, w), tools, video, tick)
    if not sample:
        return None
    witness = _fixed_visit(events, rows, other, *sample, rim_at, video.base)
    if not witness or witness.mesh["net_pull"]["order"]["pts"] != alternate_pts:
        return None
    visit = witness.mesh["net_pull"]["fixed_visit"]
    lock = _bracket(info, video, (x, y, w), visit["measured"], stable)
    if not lock or not visit["weak"] or visit["weak"][0][0] != alternate_pts:
        return None
    visit.update(registration=stable, bracket=lock, alternate_pts=alternate_pts)
    return witness


def check(events, rows, other, info, coverage, rim_at, tools, video, tick):
    """Reuse the two existing detector passes. Decode only an isolated local patch."""
    if not _pair(events, video.base) or not lateral._consistent(rows, other):
        return None
    sample = read_patch(events, rows, info, coverage, rim_at, tools, video, tick)
    if not sample:
        return None
    return inspect(events, rows, other, *sample, rim_at, video.base)


def read_patch(events, rows, info, coverage, rim_at, tools, video, tick):
    """A fixed, bounded ROI covering the approach, iron, net and outlet."""
    if not rows:
        return None
    x, y, w = rim_at(rows[0][0])
    if any(hypot(a-x, b-y) > .09*w or not .9 < d/w < 1.1
           for a, b, d in (rim_at(t) for t, _ in rows)):
        return None
    return _sample(rows, info, events[0]["epoch"], coverage, (x, y, w), tools, video, tick)


def _sample(rows, info, epoch, coverage, grid, tools, video, tick):
    if (not video.square or not info["competition_ready"] or info.get("conflicts")
            or info.get("rim_checks") or not 26 <= len(rows) <= 64):
        return None
    stamps = [t for t, _ in rows]
    if (not all(.023 <= (b-a)*video.base <= .043 for a, b in zip(stamps, stamps[1:]))
            or not any(r["state"] == "sampled" and r["epoch"] == epoch
                       and info["id"] in r["hoops"] and r["start"] <= stamps[0]
                       and stamps[-1] < r["end"] for r in coverage)):
        return None
    x, y, w = grid
    if not 48 <= w <= 96:
        return None
    left, top = 2*round((x-1.8*w)/2), 2*round((y-2.02*w)/2)
    width, height = 2*round(1.8*w), 2*round(2.12*w)
    if (min(left, top) < 0 or left+width > video.width or top+height > video.height
            or width*height*len(stamps)*3 > 30*1024**2):
        return None
    images = {}
    for frame in frames(tools, video, stamps[0], stamps[-1]+1,
                        width=4096, crop=(left, top, width, height)):
        if len(images) % 10 == 0:
            tick()
        if len(images) >= len(stamps) or frame.pts != stamps[len(images)]:
            return None
        images[frame.pts] = frame.image
    if len(images) != len(stamps):
        return None
    return images, (x-left, y-top, w)


def attach(events, proofs, base):
    """Competition checks run first. Any neighboring attempt preserves both reviews."""
    removed = set()
    for first, extra, witness in proofs:
        fixed = witness.mesh.get("net_pull", {}).get("fixed_visit")
        triggers = _dense_triggers if fixed else _pair
        if (not any(e is first for e in events) or not any(e is extra for e in events)
                or not triggers([first, extra], base)):
            continue
        if any(
                e is not first and e is not extra and e["epoch"] == first["epoch"]
                and (e["pts"]-first["pts"])*base >= -.65 and (e["pts"]-extra["pts"])*base <= .65
                for e in events):
            continue
        passage = witness.evidence()
        passage["previous"] = first["reason"]
        passage["supporting_records"] = [
            {k: extra[k] for k in ("id", "pts", "reason", "box", "result", "ms")}]
        if fixed:
            # Auditable before/after linkage, including the two original IDs and
            # triggers. No names, edits or release decisions exist during a scan.
            passage["original_events"] = deepcopy([first, extra])
            first["channels"] = sorted(set(first["channels"] + extra["channels"]))
        first.update(result="likely", reason="lateral_passage", passage=passage)
        first["seeds"] += extra["seeds"]
        first["pixels"] += extra["pixels"]
        removed.add(extra["id"])
    return [e for e in events if e["id"] not in removed]
