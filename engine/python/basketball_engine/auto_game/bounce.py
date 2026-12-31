"""Attach an earlier rim bounce to a verified make. Never promote a shot here."""
from __future__ import annotations

from math import hypot
from statistics import median

import cv2
import numpy as np

from .disk import _fit
from .media import frames
from .vision import is_repeat


def _pair(events):
    if len(events) != 2:
        return None
    first, made = sorted(events, key=lambda e: e["pts"])
    mesh = made.get("passage", {}).get("mesh", {})
    if (first["result"] != "review" or first["reason"] != "no_crossing" or first["path"]
            or len(first["seeds"]) != 1 or first["channels"] != ["ball"]
            or made["result"] != "likely" or made["reason"] != "observed_descent"
            or not mesh.get("relaxation") or mesh.get("lateral")
            or made["passage"].get("contact") != made["pts"]
            or first["hoop"] != made["hoop"] or first["epoch"] != made["epoch"]
            or any(e["conflicts"] or e.get("projection") or e.get("launch_probe")
                   or any(p["direction"] in ("multiple", "side") for p in e["pixels"]) for e in events)):
        return None
    seed = first["seeds"][0]
    same = [s for s in made["seeds"] if s["channel"] == "ball" and s.get("track") == seed.get("track")]
    if seed.get("track") is None or len(same) != 1:
        return None
    a, b = seed["evidence"], same[0]["evidence"]
    if (seed.get("hold") or same[0].get("hold") or len(a) != 2 or len(b) != 2
            or not a[0][0] < a[1][0] == first["pts"] < b[0][0] < b[1][0] < made["pts"]):
        return None
    return first, made, a+b


def _turn(points, seed, base, repeated=()):
    """One edge impact, one apex and a continuing fall into the measured approach."""
    sign = 1 if points[0].x > 0 else -1
    if abs(points[0].x) < .29 or sign*(points[0].x-points[-1].x) < .40:
        return False
    # A frozen picture emitted at a new PTS cannot count as another movement.
    distinct = [points[0]]
    for p, q in zip(points, points[1:]):
        dt = (q.pts-p.pts)*base
        step = hypot(q.x-p.x, q.y-p.y)
        # Once the bottom touches the far side, it may roll back towards
        # the centre, still descending. A reversal above the ring is unsafe.
        inward = (-.26 < sign*p.x < 0 and abs(q.x) < abs(p.x) and
                  p.y >= -.5*p.d and q.y >= p.y and abs(q.x-p.x) <= .12*p.d)
        if (not 0 < dt <= .05 or step > min(.50*p.d, 8.5*dt)
                or ((q.x-p.x)*sign > .035 and not inward) or abs(q.d-p.d) > .065):
            return False
        prev = distinct[-1]
        if q.pts not in repeated and hypot(q.x-prev.x, q.y-prev.y) > .035:
            distinct.append(q)
    if len(distinct) < 7:
        return False
    changes = [b.y-a.y for a, b in zip(distinct, distinct[1:])]
    down = next((i for i, dy in enumerate(changes) if dy < -.035), None)
    if down is None or down < 2:
        return False
    up = next((i for i in range(down+1, len(changes)) if changes[i] > .035), None)
    if (up is None or sum(dy > .035 for dy in changes[:down]) < 2
            or sum(dy < -.035 for dy in changes[down:up]) < 2
            or sum(dy > .035 for dy in changes[up:]) < 2 or min(changes[up:]) < -.035):
        return False
    edge, peak = distinct[down], distinct[up]
    if (not .23 < sign*edge.x < .64 or abs(edge.y+edge.d/2) > .16
            or abs(seed-edge.pts)*base > .09 or edge.y-distinct[0].y < .24
            or edge.y-peak.y < .14 or distinct[-1].y-peak.y < .18):
        return False
    return True


def _bridge(made, seeds, rows, other, base):
    a, z = seeds[0][0], seeds[-1][0]
    exit_pts = made["passage"].get("exit")
    if not exit_pts or not .18 <= (z-a)*base <= .56:
        return None
    end = exit_pts[-1][0]
    path = {p[0]: p for p in made["path"]}
    if not path or not a < min(path) <= seeds[2][0] or z >= made["pts"] or end <= made["pts"]:
        return None
    times = [t for t, _ in rows if a <= t <= end]
    if not times or times[0] != a or times[-1] != end or any(
            not 0 < (v-u)*base <= .05 for u, v in zip(times, times[1:])):
        return None
    points, second = [], []
    if [t for t, _ in rows] != [t for t, _ in other]:
        return None
    for (t, left), (_, right) in zip(rows, other):
        if not a <= t <= end:
            continue
        if t >= min(path):
            # The accepted crossing must itself cover the rest of the sequence.
            # A weak duplicate detection on the same disk is not a second ball.
            if (t not in path or not left or any(hypot(b.x-path[t][1], b.y-path[t][2]) > .28
                                                for b in left+right)):
                return None
        if t >= made["pts"]:
            # The net can produce a weak, oversize duplicate around a measured
            # disk. Never excuse two ball-sized alternatives, even if close.
            for detections in (left, right):
                if len(detections) > 1 and (
                        len(detections) != 2 or min(p.conf for p in detections) >= .08
                        or min(detections, key=lambda p: p.conf).d < 1.55*path[t][3]):
                    return None
            continue
        if len(left) != 1 or len(right) != 1:
            return None
        p, q = left[0], right[0]
        if (p.pts != t or q.pts != t or hypot(p.x-q.x, p.y-q.y) > .075 or abs(p.d-q.d) > .09
                or any(b.conf < .5 or not .40 <= b.d <= .76 or
                       b.y >= (-.17 if t <= z else 0) for b in (p, q))):
            return None
        points.append(p)
        second.append(q)
    if not points or not all(_turn(track, seeds[1][0], base) for track in (points, second)):
        return None
    measured = {p.pts: p for p in points}
    for t, x, y, d, conf in seeds:
        p = measured.get(t)
        if not p or conf < .42 or hypot(p.x-x, p.y-y) > .115 or abs(d-p.d) > .105:
            return None
    return points, second


def _clear(image, background, point, diameter, near_rim):
    """Reject even a partial extra object, including an arm entering from below.

    Allow a two-pixel registration error at previously visible backboard edges.
    The reference must be a clean view from after the ball has left the net.
    """
    kernel = np.ones((5, 5), np.uint8)
    delta = np.maximum(cv2.subtract(image, cv2.dilate(background, kernel)),
                       cv2.subtract(cv2.erode(background, kernel), image)).max(axis=2)
    y, x = np.indices(delta.shape)
    distance = np.hypot(x-point[0], y-point[1])/diameter
    mask = (delta > 18) & (distance > .59)
    areas = cv2.connectedComponentsWithStats(mask.astype(np.uint8))[2][1:, 4]
    # The rim can hide the centre just before entry. Both independent disk
    # fits must still succeed, and no extra motion is allowed outside it.
    return (np.mean(delta[distance < .37] > 21) >= (.15 if near_rim else .58)
            and max(areas, default=0) < .04*diameter**2
            and mask.sum() < .20*diameter**2)


def _native(tools, video, rim_at, times, points, end, check):
    first = points[0].pts
    x, y, w = rim_at(first)
    if (not 32 <= w <= 104 or any(hypot(u-x, v-y) > .09*w or abs(a-w) > .07*w
                                 for u, v, a in map(rim_at, times))):
        return None
    left, top = round(x-w*1.55), round(y-w*1.72)
    crop = left, top, round(w*3.1), round(w*2.55)
    if min(left, top) < 0 or left+crop[2] > video.width or top+crop[3] > video.height:
        return None
    before = [t for t in times if .19 <= (first-t)*video.base <= .48][-9:]
    after = [t for t in times if 0 < (t-end)*video.base <= .40][:12]
    if min(len(before), len(after)) < 5:
        return None
    images = {}
    for f in frames(tools, video, before[0], after[-1]+1, crop=crop, width=4096):
        if len(images) % 15 == 0:
            check()
        images[f.pts] = f.image
    if list(images) != [t for t in times if before[0] <= t <= after[-1]]:
        return None
    backgrounds = [np.median([images[t] for t in stamps], axis=0).astype(np.uint8)
                   for stamps in (before, after)]
    d = median(p.d*rim_at(p.pts)[2] for p in points)
    if d < 15:
        return None
    trace, repeated = [], []
    prior = None
    for p in points:
        i, j, scale = rim_at(p.pts)
        target = (i-left+p.x*scale, j-top+p.y*scale)
        image = images[p.pts]
        if prior is not None and is_repeat(prior, image):
            repeated.append(p.pts)
        else:
            prior = image
        if not _clear(image, backgrounds[1], target, d, p.y > -.24):
            return None
        fits = [_fit(image, ref, d) for ref in backgrounds]
        if any(not fit or hypot(fit["center"][0]-target[0], fit["center"][1]-target[1]) > .13*d
               for fit in fits):
            return None
        trace.append([p.pts, *[fit["center"] for fit in fits]])
    return dict(crop=list(crop), before=before, after=after, diameter=round(d, 3),
                fits=trace, repeated=repeated)


def check_pair(events, rows, other, info, coverage, rim_at, tools, video, check):
    pair = _pair(events)
    if (not pair or not other or not video.square or not info["competition_ready"]
            or info.get("rim_checks") or info.get("conflicts")):
        return None
    first, made, seeds = pair
    bridge = _bridge(made, seeds, rows, other, video.base)
    if not bridge:
        return None
    points, second = bridge
    times = [t for t, _ in rows]
    if not any(r["state"] == "sampled" and r["epoch"] == first["epoch"] and first["hoop"] in r["hoops"]
               and r["start"] <= times[0] and times[-1] < r["end"] for r in coverage):
        return None
    native = _native(tools, video, rim_at, times, points, made["passage"]["exit"][-1][0], check)
    if native and all(_turn(track, first["pts"], video.base, native["repeated"])
                      for track in (points, second)):
        return (first, made, dict(primary=[p.compact() for p in points],
                                  alternate=[p.compact() for p in second], native=native))
    return None


def attach(events, proofs, base):
    """Only after projection and conflict checks. Preserve the original ID and all triggers."""
    removed = set()
    for first, made, evidence in proofs:
        if not _pair([first, made]) or any(
                e is not first and e is not made and e["epoch"] == made["epoch"] and
                (e["pts"]-first["pts"])*base >= -.6 and (e["pts"]-made["pts"])*base <= .6
                for e in events):
            continue
        made["passage"]["bounce"] = evidence
        made["passage"].setdefault("supporting_records", []).append(
            {k: first[k] for k in ("id", "pts", "reason", "box", "result", "ms")})
        made["seeds"] = first["seeds"]+made["seeds"]
        made["pixels"] = first["pixels"]+made["pixels"]
        removed.add(first["id"])
    return [e for e in events if e["id"] not in removed]
