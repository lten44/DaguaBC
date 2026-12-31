"""Validate the actual camera view across a reset, without merging hoop tracks."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from itertools import combinations, permutations

import cv2

from .board import Board
from .media import frames
from .vision import Box


def court(game, h, t, base):
    """Three simultaneous actual observations of the basket and two distant fixtures.

    This concerns two release views only. Never assign a basket role, repair
    missing evidence for a goal or extend a camera track with these anchors.
    """
    epoch = h["epoch"]
    if (epoch in game.get("moving_epochs", ()) or not game.get("source", {}).get("display_calibrated")
            or not h.get("competition_ready") or h.get("rim_checks") or h.get("manual")
            or (h.get("conflicts") and not local_before_dispute(h, t, base))):
        return None
    obs = {}
    for other in game["hoops"]:
        if (other["epoch"] != epoch or other.get("manual") or other.get("rim_checks")
                or other is not h and other.get("conflicts")):
            continue
        seen = {u: Box(*pos) for u, *pos in other.get("observations", ())
                if abs(u-t)*base <= .86 and pos[-1] >= .55}
        if (len(seen) < 3 or not min(seen) < t < max(seen) or
                any((b-a)*base > .56 for a, b in zip(sorted(seen), sorted(seen)[1:]))):
            continue
        center = seen[min(seen, key=lambda u: abs(u-t))]
        if all(center.distance(b) < .1*center.w and abs(b.w/center.w-1) < .15 for b in seen.values()):
            obs[other["id"]] = center, set(seen)
    if h["id"] not in obs:
        return None
    anchor, ticks = obs.pop(h["id"])
    return anchor, {k: (b, ticks & times) for k, (b, times) in obs.items()
                    if abs(b.x-anchor.x) > 3*max(anchor.w, b.w) and len(ticks & times) >= 3}


def fixtures(a, b, start, end, game, epoch):
    if (any(u <= end and v >= start for u, v, _ in game.get("motion_intervals", ()))
            or any(start <= row["pts"] <= end for row in game.get("transitions", ()))):
        return None
    cursor = start
    for row in game["coverage"]:
        if row["end"] <= start or row["start"] > end:
            continue
        if row["start"] > cursor or row["state"] != "sampled" or row["epoch"] != epoch:
            return None
        cursor = max(cursor, row["end"])
    if cursor <= end:
        return None
    def same(p, q):
        return p.distance(q) <= .1*min(p.w, q.w) and abs(p.w/q.w-1) <= .12
    if not same(a[0], b[0]):
        return None
    for (ka, (pa, ta)), (kb, (pb, tb)) in combinations(sorted(a[1].items()), 2):
        if abs(pa.x-pb.x) < 3*max(pa.w, pb.w) or len(ta & tb) < 3:
            continue
        for (kc, (pc, tc)), (kd, (pd, td)) in permutations(sorted(b[1].items()), 2):
            if len(tc & td) >= 3 and same(pa, pc) and same(pb, pd):
                return dict(first=[ka, kb], second=[kc, kd], coobserved=[sorted(ta & tb), sorted(tc & td)])


def local_before_dispute(h, t, base):
    # This is a cutoff for sampling a known actor. It cannot add an edge.
    lost = h.get("first_conflict")
    return bool(lost and h["conflicts"] == 1 and h["last"] == h.get("verified")
                and t+round(.86/base) < h["last"] < lost["pts"]
                and (lost["pts"]-h["last"])*base <= .56 and not h.get("rescans")
                and len(lost["detections"]) == len(lost["rivals"]) == 1)


def align(u, v):
    if u is None or v is None or abs(u.x-v.x) > 5 or abs(u.top-v.top) > 5:
        return None
    d = min(u.half, v.half)
    if d < 25 or max(u.half, v.half) > 1.13*d:
        return None
    # Search the central portion, then check BOTH outer wings independently.
    theta = 4
    x, y = (u.x+v.x)//2, min(u.top, v.top)
    w = d//2
    left, right, top = x-w, x+w, max(u.top-u.half, v.top-v.half)+theta
    big = u._crop(left-theta, right+theta, top-theta, y)
    tiny = v._crop(left, right, top, y-theta)
    _, peak, _, point = cv2.minMaxLoc(cv2.matchTemplate(big, tiny, cv2.TM_CCOEFF_NORMED))
    offset = (point[0]-theta, point[1]-theta)
    if peak < .94:
        return None
    proof = u.compare(replace(v, x=v.x+offset[0], top=v.top+offset[1]))
    if not proof or proof["similarity"] < .965 or min(proof["sides"]) < .9:
        return None
    return dict(offset=list(offset), **proof)


def register(a, b):
    """One rigid offset must independently fit both board wings at all three PTS."""
    if len(a) != 3 or len(b) != 3:
        return None
    matches = [align(u, v) for u, v in zip(a, b)]
    if all(matches) and all(row["offset"] == matches[0]["offset"] for row in matches):
        return matches


def support_frame(image, b, t):
    """Measure the frame and upright ABOVE the mouth, not a ball covering it."""
    x, top, w = b.x, b.t-.6*b.w, b.w
    return Board.capture(image, Box(x-w, top, x+w, top+w), t)


def eligible_refresh(h, t):
    """An uncertain or secondary hint can require a check but cannot prove it."""
    if (not h.get("competition_ready") or h.get("manual") or h.get("rim_checks")
            or h.get("rescans") or not h["start"] <= t <= h.get("verified", h["last"])):
        return False
    if not h.get("conflicts"):
        return True
    first = h.get("first_conflict")
    return bool(first and h["conflicts"] == 1 and t <= h["verified"] < first["pts"]
                and len(first["detections"]) == len(first["rivals"]) == 1)


def continuous(game, a, b, left, right, base, read):
    """Require a clock of measured landmarks and resolve every missing refresh."""
    start, end = left.pts, right.pts
    if end <= start or left.support is None or right.support is None:
        return None
    close = left.court[0]
    # A swinging or folded net moves the bottom of its detection while
    # the rim stays fixed. Measure the top edge, horizontal centre and span.
    def aligned(box):
        return (abs(close.x-box.x) <= .2*close.w and abs(close.t-box.t) <= .2*close.w
                and abs(box.w/close.w-1) <= .22)
    target, refresh, anchors = set(), set(), set()
    hits, external = Counter(), Counter()
    for h in game["hoops"]:
        if h["epoch"] != a.epoch:
            continue
        for t, *coords, confidence in h.get("observations", ()):
            if not start <= t <= end:
                continue
            refresh.add(t)
            box = Box(*coords)
            if aligned(box):
                hits[t] += 1
                if confidence >= .32 and eligible_refresh(h, t):
                    target.add(t)
            for key, (x, _) in left.court[1].items():
                if box.distance(x) <= .13*x.w and abs(box.w/x.w-1) <= .15:
                    external[t, key] += 1
                    if confidence >= .55 and eligible_refresh(h, t):
                        anchors.add((t, key))
    # Do not collapse co-located rival detections to one positive timestamp.
    target = {t for t in target if hits[t] == 1}
    sides = {t for t, key in anchors if external[t, key] == 1}
    ticks = [start, *sorted(refresh), end]
    if (not refresh or refresh != sides or any((v-u)*base > .56 for u, v in zip(ticks, ticks[1:]))
            or len(refresh-target) > 12 or not target):
        return None
    certain = [start, *sorted(target), end]
    if any((v-u)*base > 1.5 for u, v in zip(certain, certain[1:])):
        return None
    # A missing lock in the coverage record needs its own view, even if
    # a neighbouring court stayed continuously locked.
    holes = set(refresh-target)
    for row in game["coverage"]:
        lo, hi = max(row["start"], start), min(row["end"], end)
        if lo >= hi:
            continue
        clocks = {t for t in refresh if lo <= t < hi}
        if not any(k in row["hoops"] for k in (a.hoop, b.hoop)) and not clocks:
            return None
    if a.hoop != b.hoop:
        # Inspect both sides of each actual lock switch at real presentation timestamps.
        for h in game["hoops"]:
            if h["epoch"] != a.epoch or h.get("manual") or h.get("rim_checks"):
                continue
            times = [u for u, *coords, _ in h["observations"] if start <= u <= end
                     and aligned(Box(*coords))]
            if times and start <= h["last"] <= end:
                holes.add(max(times))
            if times and start <= h["start"] <= end:
                holes.add(min(times))
    if len(holes) > 18:
        return None
    refreshed = []
    for tick in sorted(holes):
        board = read(tick, close)
        proof = align(left.support, board)
        if not proof or board.pts != tick or not align(right.support, board):
            return None
        refreshed.append(proof)
    return dict(refreshes=len(refresh), detector=len(target), frames=refreshed)


def reader(tools, video, check):
    cache = {}
    def read(t, box):
        key = t, tuple(box.rounded())
        if key not in cache:
            if len(cache) >= 36:
                return None
            check()
            source = getattr(tools, "full_reader", None) or frames
            cache[key] = None
            for f in source(tools, video, t, t+1, width=1536):
                if f.pts == t:
                    h, w = f.image.shape[:2]
                    cache[key] = support_frame(f.image, box.scale(w/video.width, h/video.height), t)
        return cache[key]
    return read
