"""Resume automatic basket advice after a short, visually verified detector gap.

Never bridge coverage, merge basket IDs, infer a release or carry a manual
selection to another track. A recovered role cannot support a second jump.
"""
from __future__ import annotations

import cv2
import numpy as np

from .media import frames
from .second_look import _reason


def _measured(h):
    return (h["competition_ready"] and not h["manual"] and not h["conflicts"]
            and h["verified"] == h["last"] and not h.get("rim_checks") and not h.get("rescans")
            and h["median_conf"] >= .60 and len(h["observations"]) >= 12
            and h["observations"][-1][0] == h["last"] and h["observations"][0][0] == h["start"])


def _position(before, after, base):
    # Use the last local view, not the beginning of a possibly panned shot.
    tail, head = before["observations"][-7:], after["observations"]
    _, l, y, r, _, _ = tail[-1]
    x, w = (l+r)/2, r-l
    if not 28 <= w <= 160:
        return None
    for rows in (tail, head):
        if ((rows[6][0]-rows[0][0])*base < 1 or
                any(not 0 < (b[0]-a[0])*base <= .56 for a, b in zip(rows, rows[1:]))):
            return None
        for i, (_, left, top, right, _, conf) in enumerate(rows):
            # Allow an isolated weak, partial rim during a shot, but never
            # at the join or as a substitute for stable measurements.
            if conf < .60:
                if (i < 7 or i+1 == len(rows) or rows[i+1][-1] < .60
                        or abs((left+right)/2-x) > .32*w or abs(top-y) > .18*w):
                    return None
                continue
            if (abs((left+right)/2-x) > .09*w or abs(top-y) > .09*w
                    or abs((right-left)/w-1) > .22):
                return None
    return round(x), round(y), round(w)


def _span(a, b, context, base):
    lo = a["observations"][-7][0]
    hi = b["last"]
    if (any(lo <= c["pts"] <= hi for c in context["transitions"])
            or any(start <= hi and end > lo for start, end, *_ in context["motion_intervals"])
            or any(lo <= t <= hi for h in (a, b) for t in h["local_updates"])):
        return None
    resume, cursor = None, lo
    for row in context["coverage"]:
        if row["end"] <= lo or row["start"] > hi:
            continue
        state = row["state"]
        if (row["start"] > cursor or row["epoch"] != a["epoch"] or
                state not in {"sampled", "no_lock"}):
            return None
        if row["start"] <= a["last"] and (state != "sampled" or a["id"] not in row["hoops"]):
            return None
        if state == "sampled" and b["id"] in row["hoops"]:
            if resume is None:
                resume = row["start"]
        elif resume is not None:
            return None
        cursor = row["end"]
    if (cursor <= hi or resume is None or not b["start"] <= resume <= b["observations"][2][0]
            or (resume-a["last"])*base > 1.6):
        return None
    return max(resume, b["observations"][1][0])


def _register(tools, video, position, lo, first, stop, check):
    """Two textured panels at fixed native coordinates through the resumed sample."""
    x, y, w = position
    left, top = (x-round(2.5*w))//2*2, (y-2*w)//2*2
    width, height = 5*w+2, 3*w
    if min(left, top) < 0 or left+width > video.width or top+height > video.height:
        return None
    cx, cy = x-left, y-top
    strips = [np.s_[cy-round(1.7*w):cy+round(.2*w), cx+round(a*w):cx+round(b*w)]
              for a, b in ((-2.25, -.8), (.8, 2.25))]
    reference = []
    stamps = []
    minimum, changed = 1., 0.
    crop = left, top, width, height
    for frame in frames(tools, video, lo, stop+1, width=width, crop=crop):
        if len(stamps) % 16 == 0:
            check()
        if len(stamps) >= 160:
            return None
        gray = cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY)
        for j, strip in enumerate(strips):
            part = gray[strip]
            if not stamps:
                if part.std() < 18 or any(np.abs(cv2.Sobel(part, cv2.CV_32F, dx, 1-dx)).mean() < 10
                                          for dx in (0, 1)):
                    return None
                reference.append(part.copy())
                continue
            ref = reference[j]
            corr = float(cv2.matchTemplate(ref, part, cv2.TM_CCOEFF_NORMED)[0, 0])
            diff = float((cv2.absdiff(ref, part) > 18).mean())
            if not corr >= .965 or diff > .08:
                return None
            minimum, changed = min(minimum, corr), max(changed, diff)
        stamps.append(frame.pts)
    if len(stamps) < 8 or stamps[0] != lo or stamps[-1] != stop or first not in stamps:
        return None
    gaps = np.diff(stamps)
    if gaps.min() <= 0 or gaps.max()*video.base > .043 or np.ptp(gaps) > 1:
        return None
    return dict(start=lo, first=first, end=stop, frames=len(stamps), step=int(gaps.min()),
                position=list(position), min_similarity=round(minimum, 5), max_changed=round(changed, 5))


def suggest(hoops, roles, excluded, events, rapid, context, tools, video, check):
    """Only advise on an existing isolated make in an otherwise active lane."""
    if not video.square or context.get("motion_intervals") is None:
        return {}
    quick = {p[k] for p in rapid for k in ("first", "second")}
    out = {}
    for b in hoops:
        key = b["id"]
        if roles[key] != "choose" or key in excluded or not _measured(b):
            continue
        evidence = b["role_evidence"]
        if (evidence["independent_arrivals"] != 1 or evidence["active_windows"] < 3
                or evidence["active_windows"] != evidence["observed_windows"]):
            continue
        local = [e for e in events if e["hoop"] == key]
        made = [e for e in local if e["result"] == "likely"]
        if (len(made) != 1 or not b["start"] < made[0]["pts"] <= b["last"]
                or any(e["id"] in quick or e["conflicts"] or e.get("projection")
                       or _reason(e, preferred=True, lost=False) for e in local)):
            continue
        peers = [h for h in hoops if h["epoch"] == b["epoch"] and h["id"] != key]
        sources = [h for h in peers if roles[h["id"]] == "suggested"]
        if len(sources) != 1:
            continue
        a = sources[0]
        if (a["id"] in excluded or not a["role_evidence"]["supported"] or not _measured(a)
                or not 0 < (b["start"]-a["last"])*video.base <= 1.1):
            continue
        position = _position(a, b, video.base)
        if not position:
            continue
        x, y, w = position
        if any(h["id"] != a["id"] and h["start"] <= b["last"] and h["verified"] >= a["observations"][-7][0]
               and (h["competition_ready"] or h["visits"] or h["manual"] or h["conflicts"]
                    or any(abs((p[1]+p[3])/2-x) < 2*w and abs(p[2]-y) < 2*w for p in h["observations"]))
               for h in peers):
            continue
        stop = _span(a, b, context, video.base)
        if stop is None or made[0]["pts"] <= stop:
            continue
        proof = _register(tools, video, position, a["last"], b["start"], stop, check)
        if proof:
            out[key] = dict(proof, previous=a["id"], event=made[0]["id"])
    return out


def _tiles(image, x, y, w, *, fine=False):
    # Predetermine disjoint areas. A moving ball may cover a corner, but
    # cannot supply the fixed texture for a different tile on another frame.
    side, inset, height, cols, rows = ((w//2, round(.5*w), 2*w, 4, 6) if fine else
                                       (int(.78*w), round(.54*w), round(1.86*w), 2, 3))
    for sign in (-1, 1):
        for col in range(cols):
            left = x+sign*(inset+col*side) - (side if sign < 0 else 0)
            for row in range(rows):
                top = y-height+row*side
                part = image[top:top+side, left:left+side]
                if (part.shape == (side, side) and part.std() >= 16 and
                        all(np.abs(cv2.Sobel(part, cv2.CV_32F, dx, 1-dx)).mean() >= 8 for dx in (0, 1))):
                    yield (sign, left, top, side), part.copy()


def _fixed_tiles(stream, x, y, w, start, first, stop, base, check, *, fine=False):
    reference = {}
    stamps = []
    previous = None
    for frame in stream:
        if len(stamps) % 16 == 0:
            check()
        if (len(stamps) >= 160 or previous is None and frame.pts != start
                or previous is not None and not 0 < (frame.pts-previous)*base <= .043):
            return None
        image = cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY)
        if previous is None:
            reference = {k: (part, 1., 0.) for k, part in _tiles(image, x, y, w, fine=fine)}
        else:
            for key, (ref, low, high) in list(reference.items()):
                _, left, top, size = key
                patch = image[top:top+size, left:left+size]
                value = float(cv2.matchTemplate(patch, ref, cv2.TM_CCOEFF_NORMED)[0, 0])
                delta = float((cv2.absdiff(patch, ref) > 18).mean())
                if value >= .965 and delta <= .08:
                    reference[key] = (ref, min(low, value), max(high, delta))
                else:
                    del reference[key]
        if len(reference) < 4 or len({key[0] for key in reference}) != 2:
            return None
        previous = frame.pts
        stamps.append(previous)
    if len(stamps) < 8 or previous != stop or first not in stamps or np.ptp(np.diff(stamps)) > 1:
        return None
    if fine:
        # A ball can mask a large part of one side. At the finer scale
        # require four fixed, non-collinear patches on EACH side, all
        # present from the first frame through the reacquisition.
        for sign in (-1, 1):
            region = [(x, y) for s, x, y, _ in reference if s == sign]
            if (len(region) < 4 or np.linalg.matrix_rank(
                    np.column_stack([region, np.ones(len(region))])) < 3):
                return None
    return dict(start=start, first=first, end=stop, frames=len(stamps), step=int(np.min(np.diff(stamps))),
                tiles=[[*k, round(low, 5), round(high, 5)] for k, (_, low, high) in reference.items()])


def at_gap(first, maps, context, video, tools, check, *, fine=False):
    """Validate only local optics through one lock loss. Never reassign a role."""
    if not _measured(first) or context.get("motion_intervals") is None:
        return None
    others = [h for h in maps.values() if h["id"] != first["id"] and h["epoch"] == first["epoch"]
              and h["verified"] >= first["observations"][-7][0]
              and h["start"] <= first["last"]+video.ticks(1100)]
    if len(others) != 1 or not _measured(others[0]):
        return None
    second, = others
    if not first["last"] < second["start"]:
        return None
    # Only the first seven new observations describe this particular join.
    head = second["observations"][:7]
    sample = dict(second, last=head[-1][0], observations=head)
    location = _position(first, sample, video.base)
    stop = _span(first, sample, context, video.base)
    if (not location or stop is None or any(
            h["id"] not in (first["id"], second["id"]) and h["epoch"] == first["epoch"]
            and h["start"] <= stop and h["verified"] >= first["last"] for h in maps.values())):
        return None
    x, y, w = location
    left, top = (x-round(2.5*w))//2*2, (y-2*w)//2*2
    width, height = 5*w+2, 3*w
    if min(left, top) < 0 or left+width > video.width or top+height > video.height:
        return None
    crop = left, top, width, height
    stream = frames(tools, video, first["last"], stop+1, width=width, crop=crop)
    try:
        proof = _fixed_tiles(stream, x-left, y-top, w, first["last"], second["start"],
                             stop, video.base, check, fine=fine)
    finally:
        stream.close()
    if proof:
        return dict(proof, crop=list(crop), next_hoop=second["id"])
    return None
