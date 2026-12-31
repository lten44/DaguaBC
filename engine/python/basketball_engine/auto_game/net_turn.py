"""Reconcile an internal pair of crossings only with an independent net reversal.

A rising outlet can cross the detector plane again on the way down. Track ID,
overlap, direction and timing only schedule the test. They never vote for it.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from math import hypot

from . import lateral, snag, turn_pixels
from .events import Ball
from .passage import Transit, Witness, response
from .silhouette import patch
from .vision import is_repeat


@dataclass(frozen=True)
class Proof:
    original: list
    witness: Witness


def _pair(events, base):
    if len(events) != 2 or any(
            e["result"] != "review" or e["reason"] != "edge_or_side" or e["conflicts"]
            or e["channels"] != ["ball"] or e["cross_x"] is None or not e["path"]
            or any(e.get(k) for k in ("passage", "projection", "launch_probe", "shot_anchor"))
            or not e["seeds"] or any(s.get("hold") or s["channel"] != "ball" or
                                     len(s["evidence"]) != 2 for s in e["seeds"])
            or not e["pixels"] or any(p["direction"] != "unknown" for p in e["pixels"])
            for e in events):
        return None
    first, second = events
    if (first["id"] == second["id"] or first["hoop"] != second["hoop"]
            or first["epoch"] != second["epoch"] or abs(first["cross_x"]) > .21
            or not .42 <= abs(second["cross_x"]) <= .72
            or not .12 <= (second["pts"]-first["pts"])*base <= .28):
        return None
    early, late = (e["path"] for e in events)
    if not early[0][0] < late[0][0] < first["pts"] < second["pts"] < early[-1][0] < late[-1][0]:
        return None
    overlap = [p for p in early if p[0] >= late[0][0]]
    if len(overlap) < 9 or overlap != [p for p in late if p[0] <= early[-1][0]]:
        return None
    route = [Ball(*p) for p in early+late[len(overlap):]]
    if (any(p.pts >= q.pts for p, q in zip(route, route[1:]))
            or not all(e["pts"] in {p.pts for p in route} for e in events)):
        return None
    return route


def eligible(events, candidates, base):
    return (len(candidates) == 2 and candidates[0].track == candidates[1].track
            and [c.pts for c in candidates] == [e["pts"] for e in events]
            and _pair(events, base) is not None)


def _peripheral(p):
    # Small hand-shaped detections far below this play have no evidential value.
    return p.y-.5*p.d > 2.35 or (p.d < .39 and p.y-.5*p.d > 1.50)


def _supports(events, raw, rim_at, fixed, first, last):
    for e in events:
        for seed in e["seeds"]:
            a, b = [Ball(*p) for p in seed["evidence"]]
            if (seed["pts"] not in (a.pts, b.pts) or not first <= a.pts < b.pts <= last
                    or min(a.d, b.d) <= 0):
                return False
            for p in (a, b):
                if (p.pts != seed["pts"] and p.conf < .10 and
                        _peripheral(lateral._project(p, rim_at(p.pts), fixed))):
                    continue
                if p.pts not in raw or len(raw[p.pts]) != 2 or not all(
                        lateral._agree(p, q) for q in raw[p.pts]):
                    return False
    return True


def _chain(events, route, rows, other, rim_at, base):
    stamps = [t for t, _ in rows]
    if (not 26 <= len(stamps) <= 64 or [t for t, _ in other] != stamps
            or any(not .023 <= (v-u)*base <= .043 for u, v in zip(stamps, stamps[1:]))):
        return None
    first, turn = [e["pts"] for e in events]
    side = 1 if events[1]["cross_x"] > 0 else -1
    fixed = rim_at(stamps[0])
    start, stop = route[0].pts, route[-1].pts
    path = {p.pts: p for p in route}
    if not path.keys() <= set(stamps):
        return None
    within = [t for t in stamps if start <= t <= stop]
    gaps = [t for t in within if t not in path]
    if (len(gaps) != 1 or within.index(first) < 5 or within.index(first) > len(within)-6
            or gaps[0] != within[within.index(first)-1]):
        return None
    i = within.index(first)
    prior, gap, entered = within[i-2], gaps[0], within[i+1]
    raw, projected = {}, {}
    end = None
    for (t, l), (_, r) in zip(rows, other):
        if any(p.pts != t or p.d <= 0 for p in l+r):
            return None
        rim = rim_at(t)

        def project(p):
            return lateral._project(p, rim, fixed)

        if not start <= t <= stop:
            if any(-1.38 <= project(p).y <= 1.45 for p in l+r):
                return None
            continue
        pair = [[p for p in group if not _peripheral(project(p))] for group in (l, r)]
        if t == gap:
            if any(pair):
                return None
            raw[t], projected[t] = [], []
            continue
        if list(map(len, pair)) != [1, 1]:
            return None
        p, q = pair[0][0], pair[1][0]
        if (p.compact() != path[t].compact() or not lateral._agree(p, q)
                or (t <= entered or t > turn) and min(p.conf, q.conf) < .36):
            return None
        raw[t], projected[t] = [p, q], [project(p), project(q)]
        if any(not .42 < k.d < .72 for k in projected[t]):
            return None
        if end is None and t > turn and min(k.y for k in projected[t]) >= 1.31:
            end = t
    if (end is None or not _supports(events, raw, rim_at, fixed, start, stop)
            or any(sum(min(p.conf for p in pair) >= .36 for t, pair in projected.items()
                       if a <= t <= z and pair) < 3 for a, z in ((start, prior), (first, turn), (turn, end)))):
        return None
    release = next((t for t in within if turn < t <= end and
                    all(.30 < p.y < .65 and side*p.x > .40 for p in projected[t])), None)
    if release is None or (end-release)*base < .10:
        return None
    used = {t: ps for t, ps in projected.items() if t <= end}
    # The measured points on the two sides of the invisible exposure
    # must still be close enough to describe one width of one ball.
    if (any(hypot(q.x-p.x, q.y-p.y) > .48 for a, z in zip(within, within[1:])
            for p, q in zip(projected[a], projected[z])) or
            any(hypot(q.x-p.x, q.y-p.y) > 1.08*min(p.d, q.d) or not .78 < p.d/q.d < 1.28
                for p, q in zip(projected[prior], projected[first]))):
        return None

    def transit(table):
        return Transit(tuple(table[t][0] for t in used if t <= prior),
                       tuple(table[t][0] for t in used if t >= release), True,
                       tuple(table[t][0] for t in used if first <= t < release),
                       tuple(table[t][1] for t in used if t != gap))

    return used, [prior, gap, entered], side, transit(raw), transit(projected)


def check(events, rows, other, info, coverage, rim_at, tools, video, tick):
    route = _pair(events, video.base)
    if (not route or info["id"] != events[0]["hoop"] or not rows or
            any(r["start"] <= rows[-1][0] and r["end"] > rows[0][0]
                and (r["state"] != "sampled" or r["epoch"] != events[0]["epoch"]
                     or info["id"] not in r["hoops"]) for r in coverage)):
        return None
    chain = _chain(events, route, rows, other, rim_at, video.base)
    if not chain:
        return None
    sample = snag.read_patch(events, rows, info, coverage, rim_at, tools, video, tick)
    return inspect(events, chain, *sample, rim_at(rows[0][0]), video.base) if sample else None


def inspect(events, chain, images, grid, fixed, base):
    pairs, times, side, native, projected = chain
    ticks = list(images)
    if (not ticks or [t for t in ticks if min(pairs) <= t <= max(pairs)] != list(pairs)
            or any(is_repeat(images[a], images[b]) for a, b in zip(ticks, ticks[1:]))):
        return None
    proof = turn_pixels.verify(images, grid, pairs, times, events[1]["pts"], side, base)
    if not proof:
        return None
    patches = [(t, patch(im, grid)) for t, im in images.items()]
    if any(im is None for _, im in patches):
        return None
    mesh = response(patches, projected, base, pairs)
    if not mesh or not mesh.get("new_states") or mesh["after"][0][0] <= projected.exit[0].pts:
        return None
    proof.update(rim=list(fixed), origin=[fixed[0]-grid[0], fixed[1]-grid[1]])
    return Proof(deepcopy(events), Witness(native, {**mesh, "net_turn": proof}))


def attach(events, proofs, base):
    """Resolve only this exact mutual competition, after all other events are known."""
    by_id = {e["id"]: e for e in events}
    for proof in proofs:
        early, late = proof.original
        first, second = [by_id.get(e["id"]) for e in proof.original]
        if (first != dict(early, conflicts=[late["id"]], reason="competing_ball") or
                second != dict(late, conflicts=[early["id"]], reason="competing_ball") or
                any(e is not first and e is not second and (e["pts"]-early["pts"])*base >= -.65
                    and (e["pts"]-late["pts"])*base <= .65 for e in events)):
            continue
        passage = proof.witness.evidence()
        passage.update(previous=early["reason"], supporting_records=[late],
                       resolved=[deepcopy(first), deepcopy(second)])
        first.update(result="likely", reason="lateral_passage", passage=passage, conflicts=[],
                     shot_anchor=passage["contact"], seeds=early["seeds"]+late["seeds"],
                     pixels=early["pixels"]+late["pixels"])
        del by_id[late["id"]]
    return [e for e in events if e["id"] in by_id]


def incoming(route, launch, path, contact, base):
    """A proposed release must approach before the first contact, not the outlet."""
    measured = {p.pts: p for p in route if launch < p.pts < contact and p.conf >= .30}
    hits = []
    for p in path:
        q = measured.get(p.pts)
        if (q and p.conf >= .20 and p.y < -.15 and .72 < p.d/q.d < 1.40
                and hypot(q.x-p.x, q.y-p.y) <= .25*q.d):
            hits.append(p)
    return next(([p.pts, q.pts] for p, q in zip(hits, hits[1:])
                 if 0 < (q.pts-p.pts)*base <= .14 and (contact-q.pts)*base <= .16
                 and q.y-p.y >= .10 and measured[q.pts].y-measured[p.pts].y >= .10), None)
