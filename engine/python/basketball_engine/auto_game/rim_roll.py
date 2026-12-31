"""Check whether an empty trigger was the *same* shot rattling across the rim.

Only a previously verified make can absorb an empty approach. Preserve the
original triggers and both timestamps. No player or score inference here.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot
from statistics import median

import cv2
import numpy as np

from . import low_flight
from .events import Ball
from .vision import is_repeat


@dataclass(frozen=True)
class _View:
    rim: tuple[float, float, float]


def _pair(events):
    if len(events) != 2:
        return None
    early, made = sorted(events, key=lambda e: e["pts"])
    passage = made.get("passage", {})
    mesh = passage.get("mesh", {})
    if (early["result"] != "review" or early["reason"] != "no_crossing" or early["path"]
            or early["channels"] != ["ball"] or len(early["seeds"]) != 1 or early.get("passage")
            or made["result"] != "likely" or made["reason"] != "observed_descent"
            or set(made["channels"]) != {"motion", "gap"} or len(made["seeds"]) != 2
            or not made["path"] or not mesh.get("relaxation") or mesh.get("lateral")
            or passage.get("contact") != made["pts"] or passage.get("supporting_records")
            or not passage.get("exit") or not passage.get("approach") or passage.get("dwell")
            or early["hoop"] != made["hoop"] or early["epoch"] != made["epoch"]
            or any(e["conflicts"] or e.get("projection") or e.get("launch_probe")
                   or e.get("shot_anchor") or e.get("shooter") or e.get("identity")
                   or any(p["direction"] in ("side", "multiple") for p in e["pixels"]) for e in events)):
        return None
    seed, = early["seeds"]
    approach = seed["evidence"]
    if (seed["channel"] != "ball" or seed.get("track") is None or seed.get("hold")
            or len(approach) != 2 or not approach[0][0] < approach[1][0] == early["pts"]
            or early["pts"] >= made["path"][0][0] or not any(p["direction"] == "center" for p in made["pixels"])):
        return None
    return early, made, approach


def _turn(line, seed, base):
    """Descend, reverse at one edge, roll across, rebound off the other, descend."""
    if (len(line) < 12 or any(not -.84 < p.y < -.12 or abs(p.x) > .69 for p in line)
            or any(not 0 < (b.pts-a.pts)*base <= .046
                   or hypot(a.x-b.x, a.y-b.y) > min(.41*a.d, 7.2*(b.pts-a.pts)*base)
                   for a, b in zip(line, line[1:]))):
        return None
    sign = 1 if line[0].x > 0 else -1
    x = np.array([p.x for p in line])*sign
    y = np.array([p.y for p in line])
    a, b = int(np.argmax(x)), int(np.argmin(x))
    if (not 2 <= a < b-2 or b > len(line)-6 or not .22 < x[a] < .60 or not -.60 < x[b] < -.19
            or x[a]-x[b] < .48 or not 0 <= (seed-line[a].pts)*base <= .13
            or not .09 < (line[b].pts-line[a].pts)*base < .34):
        return None
    apex = b+int(np.argmin(y[b:]))
    if (not b+2 <= apex < len(line)-2 or np.min(np.diff(y[:a+1])) < .03
            or y[a]-y[0] < .20 or np.max(abs(y[a:b+1]+.275)) > .15
            or np.max(np.diff(x[a:b+1])) > .032 or min(np.diff(x[b:])) < -.045
            or y[b]-y[apex] < .145 or y[-1]-y[apex] < .12
            or np.max(np.diff(y[b:apex+1])) > .045 or np.min(np.diff(y[apex:])) < -.045
            or x[-1]-x[b] < .095):
        return None
    return [line[i].pts for i in (a, b, apex)]


def _joint(times, main, other, made, start, base):
    # Every frame through the rebound has two independent detector sizes.
    route = {t: Ball(t, *q) for t, *q in made["path"]}
    if (len(route) != len(made["path"]) or list(route) != sorted(route)
            or min(route) not in times or made["pts"] not in route):
        return None
    end = made["pts"]
    left, right, weak, gaps, shared, exit_pts = [], [], {}, [], [], []
    for t in times:
        a, b = main[t], other[t]
        if not a and not b and t not in route and 0 < (t-end)*base <= .046 and not gaps:
            gaps.append(t)
            continue
        if (len(a) != 1 or not 1 <= len(b) <= 2 or any(q.pts != t for q in a+b)
                or t >= min(route) and (t not in route or any(
                    abs(v-u) > .00011 for v, u in zip(a[0].compact(), route[t].compact())))):
            return None
        p, q = a[0], b[0]
        if (not .36 < p.d < .68 or hypot(p.x-q.x, p.y-q.y) > .097
                or abs(p.d-q.d) > .10 or min(p.conf, q.conf) < .47):
            # A large box over the net cannot count as a second observation.
            # An already observed exit must be reacquired in both views.
            if (not gaps or not 0 < (t-gaps[0])*base <= .046 or len(b) != 1
                    or not .38 < p.d < .66 or p.conf < .5 or not .14 < p.y < .42
                    or not 1.3 < q.d/p.d < 1.82 or q.conf >= .45 or hypot(p.x-q.x, p.y-q.y) > .10):
                return None
        if len(b) > 1:
            extra = b[1]
            if (weak or not 0 < (end-t)*base < .12 or extra.conf >= .12
                    or not 1.3 < extra.d/p.d < 1.65 or min(p.conf, q.conf) < .70
                    or hypot(extra.x-p.x, extra.y-p.y) > .38*p.d):
                return None
            weak[t] = extra
        if t < end and p.y <= -.19:
            if min(p.conf, q.conf) < .60 or abs(p.d-q.d) > .083:
                return None
            left.append(p)
            right.append(q)
            if t in route and len(b) == 1:
                shared.append(t)
        elif t < end and (end-t)*base > .047:
            return None
        if t > end and p.y > .42:
            if len(b) != 1 or min(p.conf, q.conf) < .56 or abs(p.d-q.d) > .079:
                return None
            exit_pts.append(t)
    if (len(shared) < 5 or len(exit_pts) < 3 or not left or left[0].pts != start
            or any(t in weak and t > left[-1].pts for t in times)
            or any(not .42 < p.d < .68 for p in left+right)
            or not .035 < (end-left[-1].pts)*base < .104
            or any((b-a)*base > .046 for a, b in zip(shared, shared[1:]))
            or any(main[b][0].y <= main[a][0].y for a, b in zip(exit_pts, exit_pts[1:]))):
        return None
    return left, right, weak, gaps, shared, exit_pts


def _change(im, background, kernel):
    return np.maximum(cv2.subtract(im, cv2.dilate(background, kernel)),
                      cv2.subtract(cv2.erode(background, kernel), im)).max(axis=2)


def _single(view, times, main, weak, gaps, end, d, refs):
    """A lower second ball or a tip-in must not disappear in the collapse."""
    kernel = np.ones((5, 5), np.uint8)
    support = []
    last = None
    for t in times:
        im = view.images[t]
        if last is not None and is_repeat(last, im):
            return None
        last = im
        x, y, w = view.rims[t]
        yy, xx = np.indices(im.shape[:2])
        delta = np.minimum(*[_change(im, ref, kernel) for ref in refs])
        b, g, r = cv2.split(im.astype(np.int16))
        warm = (delta > 18) & (r-b > 30) & (r-g > 16) & (r > 58)
        at_edge = False
        if t in gaps:
            # A narrow vertical slot behind the iron, never a fabricated observation.
            radius = np.hypot(xx-x, np.maximum(abs(yy-y-.17*w)-.18*w, 0))/d
        else:
            p, = main[t]
            at_edge = t > end and p.y > .83
            if at_edge and p.y > 1.12:
                return None
            radius = np.hypot(xx-x-p.x*w, yy-y-p.y*w)/d
        # A dilation tolerates aliasing on a fixed board, but can mask
        # changed colour on a thin metal edge. Audit actual pixels too.
        raw = np.minimum(*[cv2.absdiff(im, ref).max(axis=2) for ref in refs])
        ink = (r-b > 32) & (r-g > 18) & (r > 68)
        if t == end and (ink & (raw > 26) & (radius < .39)).sum() < .09*d*d:
            return None
        if at_edge and (ink & (raw >= 40) & (radius > .60)).sum() > .045*d*d:
            return None
        rest = (delta > 18) & (radius > .59)
        components = cv2.connectedComponentsWithStats(rest.astype(np.uint8))[2][1:, 4]
        # Near the lower crop edge, motion of the mesh is expected,
        # but the visible ball must remain a single descending region.
        if (rest.sum() > .088*d*d or max(components, default=0) > .027*d*d
                or (rest & warm).sum() > (.016 if at_edge else .009)*d*d):
            return None
        if t in weak:
            q = weak[t]
            exclusive = (np.hypot(xx-x-q.x*w, yy-y-q.y*w) < .5*q.d*w) & (radius > .58)
            if (exclusive.sum() < .08*d*d or ((delta > 18) & exclusive).sum() > .009*d*d
                    or ((raw > 32) & exclusive).sum() > .025*d*d):
                return None
        inside = warm & (radius <= .59)
        under = inside & (yy > y+.10*w)
        if (t < end and (inside.sum() < .16*d*d or under.sum() > .008*d*d)
                or t == end and inside.sum() < .055*d*d
                or t > end and under.sum() < (.012 if t in gaps else .05)*d*d):
            return None
        support.append([t, int(inside.sum()), int(under.sum()), int(rest.sum())])
    return support


def check_pair(events, view, rows, other, coverage, base):
    pair = _pair(events)
    if not pair or not view or view.stop or not rows or not other:
        return None
    early, made, seed = pair
    first = seed[0][0]
    end = made["pts"]
    stop = made["passage"]["exit"][-1][0]
    stamps = list(view.images)
    if (not .27 < (end-early["pts"])*base < .87 or stamps != [t for t, _ in rows]
            or stamps != [t for t, _ in other] or stamps != list(view.rims)
            or first not in stamps or stop not in stamps or end not in stamps
            or any(not 0 < (b-a)*base <= .046 for a, b in zip(stamps, stamps[1:]))
            or not any(r["state"] == "sampled" and r["epoch"] == early["epoch"] and early["hoop"] in r["hoops"]
                       and r["start"] <= stamps[0] and stamps[-1] < r["end"] for r in coverage)):
        return None
    before = [t for t in stamps if .18 < (first-t)*base <= .49][-9:]
    after = [t for t in stamps if .08 < (t-stop)*base <= .41][:9]
    times = [t for t in stamps if first <= t <= stop]
    if (min(len(before), len(after)) < 5 or not times or not first < end < stop
            or np.max(np.ptp([view.rims[t] for t in times], axis=0)) > .075*view.rims[first][2]):
        return None
    main = dict(rows)
    joint = _joint(times, main, dict(other), made, first, base)
    if not joint:
        return None
    left, right, weak, gaps, shared, exits = joint
    for tick, u, v, size, conf in seed:
        if tick not in main or not main[tick] or conf < .45:
            return None
        p, = main[tick]
        if hypot(p.x-u, p.y-v) > .11 or abs(p.d-size) > .095:
            return None
    at = {t: _View(view.rims[t]) for t in stamps}
    d = round(median(p.d*view.rims[p.pts][2] for p in left))
    if not 22 <= d <= 52:
        return None
    images = {p.pts: view.images[p.pts] for p in left}
    tops = low_flight._tops(images, at, {p.pts: p for p in left}, (0, 0), d)
    if not tops:
        return None
    x, y, w = view.rims[first]
    caps = [Ball(t, (u-x)/w, (v+.46*d-y)/w, d/w, 0.) for t, u, v, _, _ in tops]
    turns = [_turn(track, early["pts"], base) for track in (left, right, caps)]
    if (not all(turns) or any((max(ts)-min(ts))*base > .075 for ts in zip(*turns))
            or not shared[0] <= turns[0][-1] < shared[-1]):
        return None
    refs = [np.median([view.images[t] for t in group], axis=0).astype(np.uint8)
            for group in (before, after)]
    visible = _single(view, [t for t in times if t <= exits[2]], main, weak, gaps, end, d, refs)
    if not visible:
        return None
    return early, made, dict(primary=[p.compact() for p in left], alternate=[p.compact() for p in right],
                             caps=tops, turns=turns, shared=shared, exit_pts=exits,
                             uncertain=[p.compact() for p in weak.values()], missing=gaps, support=visible,
                             before=before, after=after, size=d)


def attach(events, proofs, base):
    """Only fresh, unreviewed detections. Keep the complete early record, including ID."""
    removed = set()
    for early, made, proof in proofs:
        if (not _pair([early, made]) or not any(e is early for e in events) or not any(e is made for e in events)
                or any(e is not early and e is not made and e["epoch"] == made["epoch"]
                       and -.65 <= (e["pts"]-early["pts"])*base and (e["pts"]-made["pts"])*base <= .65
                       for e in events)):
            continue
        made["passage"]["rim_roll"] = proof
        made["passage"]["supporting_records"] = [early]
        removed.add(early["id"])
    return [e for e in events if e["id"] not in removed]
