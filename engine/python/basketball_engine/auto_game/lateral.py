"""A second reading of one side exit when the rim detector temporarily shrinks.

The first sampled rim is the only reference. Never choose a scale to obtain
a crossing. A stationary board, two occlusion orders, continuous source
foreground and an independent mesh response are all necessary.
"""
from __future__ import annotations

from dataclasses import replace
from itertools import product
from math import hypot

from . import weave
from .events import Ball
from .media import frames
from .passage import Witness, response, supplement, transits
from .silhouette import patch
from .vision import is_repeat


def eligible(events, hoop, coverage, rows, rim_at, base):
    """One supported near-centre entry, no sparse recovery or neighboring visit."""
    if (len(events) != 1 or not hoop["competition_ready"] or hoop.get("conflicts")
            or hoop.get("rim_checks") or not 20 <= len(rows) <= 64):
        return False
    e = events[0]
    if (e["reason"] != "edge_or_side" or e["result"] != "review" or e["conflicts"]
            or e.get("passage") or e.get("projection") or e["cross_x"] is None or abs(e["cross_x"]) > .22
            or e["channels"] != ["ball"] or len(e["seeds"]) != 1 or e["seeds"][0].get("hold")
            or len(e["seeds"][0]["evidence"]) != 2 or not e["path"]
            or any(p["direction"] in ("multiple", "side") for p in e["pixels"])):
        return False
    lo, hi = rows[0][0], rows[-1][0]
    if not any(r["state"] == "sampled" and r["start"] <= lo <= hi < r["end"]
               and hoop["id"] in r["hoops"] for r in coverage):
        return False
    if any(not .025 <= (t-s)*base <= .042 for (s, _), (t, _) in zip(rows, rows[1:])):
        return False
    x, y, w = rim_at(lo)
    if not 48 <= w <= 110 or not .81*w <= rim_at(e["pts"])[2] <= .90*w:
        return False
    # Before entry the pixel grid must have been stable for several exposures.
    prior = [rim_at(t) for t, _ in rows if (e["pts"]-t)*base >= .18]
    return (len(prior) >= 5 and all(hypot(i-x, j-y) < .04*w and abs(r-w) < .04*w for i, j, r in prior)
            and all(hypot(i-x, j-y) < .12*w and .81*w <= r <= 1.08*w
                    for i, j, r in (rim_at(t) for t, _ in rows)))


def _project(p, src, dst):
    x, y, w = src
    a, b, d = dst
    return Ball(p.pts, (x-a+w*p.x)/d, (y-b+w*p.y)/d, w*p.d/d, p.conf)


def _agree(p, q):
    return (.72 < p.d/q.d < 1.39 and hypot(p.x-q.x, p.y-q.y) <= .22*min(p.d, q.d))


def _stable(rows, tr, w, base):
    """Refuse borderline visits that disappear under a small calibration error."""
    for dx, dy, scale in product((-2, 2), (-2, 2), (.97, 1.03)):
        grid = (dx/w, dy/w, scale)
        shifted = [(t, [_project(p, (0, 0, 1), grid) for p in ps]) for t, ps in rows]
        found = transits(shifted, base)
        if (len(found) != 1 or not found[0].dwell or found[0].contact.pts != tr.contact.pts
                or abs(found[0].exit[0].pts-tr.exit[0].pts)*base > .045):
            return False
    return True


def _link(event, tr, tracks, repeated):
    """Both coarse samples and both ends of the original event must match."""
    if event["pts"] != tr.contact.pts:
        return False
    seeds = event["seeds"][0]["evidence"]
    if seeds[0][0] >= seeds[1][0] or any(s[0] in repeated for s in seeds):
        return False
    for raw in seeds:
        p = Ball(*raw)
        if not tr.approach[0].pts <= p.pts <= tr.exit[-1].pts:
            return False
        if any(len(g.get(p.pts, ())) != 1 or not _agree(g[p.pts][0], p) for g in tracks):
            return False
    route = {p[0]: Ball(*p) for p in event["path"]}
    for seq in (tr.approach, tr.exit):
        if sum(p.pts in route and _agree(p, route[p.pts]) and route[p.pts].conf >= .3 for p in seq) < 2:
            return False
    return True


def _consistent(rows, other):
    """Reject rival observations, even on a repeat, before decoding any pixels."""
    if not rows or [t for t, _ in rows] != [t for t, _ in other]:
        return False
    for (t, primary), (_, secondary) in zip(rows, other):
        if (len(primary) > 1 or len(secondary) > 1 or
                any(p.pts != t or p.d <= 0 for p in primary+secondary) or
                (primary and secondary and not _agree(primary[0], secondary[0]))):
            return False
    return True


def _route(rows, other, repeated, rim_at, base):
    fixed = rim_at(rows[0][0])
    grids = [{t: [_project(p, rim_at(t), fixed) for p in ps] for t, ps in data}
             for data in (rows, other)]
    reduced = [[(t, ps) for t, ps in grid.items() if t not in repeated] for grid in grids]
    found = transits(reduced[1], base)
    if (len(found) != 1 or not found[0].lateral or not found[0].dwell or
            not _stable(reduced[1], found[0], fixed[2], base)):
        return None
    tr = found[0]
    if any(f.contact.pts != tr.contact.pts or not f.lateral or
           abs(f.exit[0].pts-tr.exit[0].pts)*base > .045 for f in transits(reduced[0], base)):
        return None
    joined = {}
    previous = None
    original = None
    missing = 0
    for t in grids[0]:
        pair = grids[0][t]+grids[1][t]
        if not tr.approach[0].pts <= t <= tr.exit[-1].pts:
            if any(abs(p.x) < .9 and -.28 < p.y < 1.2 for p in pair):
                return None
            continue
        if not pair or max(p.conf for p in pair) < .14:
            return None
        if t in repeated:
            if previous is None or any(not _agree(p, q) for p in pair for q in previous):
                return None
            # A detector may jitter slightly, but an object should not
            # travel within the *same scale* on a copied exposure.
            for g in grids:
                if g[t] and not g[original]:
                    return None
                if g[t]:
                    p, q = g[t][0], g[original][0]
                    if (hypot(p.x-q.x, p.y-q.y) > .10*min(p.d, q.d)
                            or not .84 < p.d/q.d < 1.19):
                        return None
            continue
        if len(pair) < 2:
            if not tr.contact.pts < t < tr.exit[0].pts:
                return None
            missing += 1
        if previous and any(
                q.y-p.y < -.09 or q.y-p.y > .43 or abs(q.x-p.x) > .30
                or not .7 < p.d/q.d < 1.43 for p in previous for q in pair):
            return None
        joined[t] = previous = pair
        original = t
    if missing > 1 or any(len(joined[t]) < 2 for t in (tr.contact.pts, tr.exit[0].pts)):
        return None
    return tr, reduced, joined


def inspect(event, rows, other, images, grid, rim_at, base, log):
    if list(images) != [t for t, _ in rows] or not _consistent(rows, other):
        return None
    x, y, w = grid
    i, j = round(x-1.55*w), round(y-.82*w)
    width, height = round(3.10*w), round(2.25*w)
    if i < 0 or j < 0 or not images:
        return None
    source = {}
    repeated = set()
    last = None
    for t, image in images.items():
        area = image[j:j+height, i:i+width]
        if area.shape != (height, width, 3):
            return None
        if last is not None and is_repeat(last, area):
            repeated.add(t)
        else:
            source[t] = area
            last = area
    log["repeated"] = sorted(repeated)
    route = _route(rows, other, repeated, rim_at, base)
    if not route:
        return None
    tr, (primary, secondary), joined = route
    # The consumer, including passage._shares, expects original per-frame units.
    locked = rim_at(rows[0][0])

    def original(seq):
        return tuple(_project(p, locked, rim_at(p.pts)) for p in seq)

    mapped = replace(tr, approach=original(tr.approach), dwell=original(tr.dwell), exit=original(tr.exit))
    if not _link(event, mapped, (dict(rows), dict(other)), repeated):
        return None
    series = [(t, patch(images[t], grid)) for t in source]
    if any(im is None for _, im in series):
        return None
    mesh = response(series, tr, base, dict(secondary))
    if (not mesh or (mesh["after"][1][0]-mesh["after"][0][0])*base < .11 or
            not supplement([], [Witness(tr, mesh)], primary, base)):
        return None
    pixels = weave.verify(source, (x-i, y-j, w), tr, joined, base)
    if not pixels or mesh["after"][0][0] < pixels["foreground"][-1][0]:
        return None
    pixels.update(rim=list(locked), origin=[locked[0]-x+i, locked[1]-y+j],
                  repeated=log["repeated"], dwell=[p.compact() for p in tr.dwell],
                  exit=[p.compact() for p in tr.exit])
    log["pixel_witness"] = True
    return Witness(mapped, {**mesh, "fixed_grid": pixels}, True)


def check(event, rows, other, rim_at, tools, video, tick, log):
    """Decode only a bounded local patch. No additional model or saved images."""
    if not _consistent(rows, other):
        return None
    x, y, w = rim_at(rows[0][0])
    left, top, side = round(x-2.1*w), round(y-2*w), round(4.2*w)
    if left < 0 or top < 0 or left+side > video.width or top+side > video.height:
        return None
    images = {}
    for frame in frames(tools, video, rows[0][0], rows[-1][0]+1, width=4096, crop=(left, top, side, side)):
        if len(images) % 12 == 0:
            tick()
        if len(images) >= len(rows):
            return None
        images[frame.pts] = frame.image
    return inspect(event, rows, other, images, (x-left, y-top, w), rim_at, video.base, log)
