"""Recheck overlapping proposals without deleting or silently changing a hoop.

A ball in the first reference image can create a false downward motion signal
as it moves *up*. Preserve these alternatives, and their mutual exclusion.
"""
from __future__ import annotations

from math import hypot

import cv2
import numpy as np

from .board import Board, _paint
from .events import NetSignal
from .media import Frame, frames
from .rim_structure import _confirm
from .vision import Box


def _exposed(image, ref, side):
    """The outside shoulder must be visible and free of a second rim edge."""
    h, w = image.shape[:2]
    x, y, d = side.rim(w, h)
    if x < ref.x:
        a, b = x-.43*d, min(ref.x-.54*ref.w, x+.44*d)
    else:
        a, b = max(ref.x+.54*ref.w, x-.44*d), x+.43*d
    l, r = round(a), round(b)
    t, bot = round(y-.21*d), round(y+.20*d)
    if l < 0 or r > w or t < 1 or bot >= h or r-l < max(7, .31*d) or bot-t < 6:
        return False
    patch = image[t-1:bot+1, l:r]
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.int16)
    edge = np.abs(gray[2:]-gray[:-2]) > 18
    return _paint(patch).mean(1).max() < .20 and edge.mean(1).max() < .30


def _echo(series, rim, background, expected, base):
    signal = NetSignal()
    for j, (t, image) in enumerate(series):
        signal.observe(image if j else background, t, rim, base)
    seeds = signal.seeds(base)
    if expected is None:
        return not seeds and max(p[3] for p in signal.history) < .11
    return len(seeds) == 1 and seeds[0].pts == expected


def _sweep(observed, ref, side, hit, start, base, shape, anchors):
    """Require an actual ascent past the extra box, then a separate descent at the main rim."""
    x, y, d = side.rim(*shape)
    u, v, w = ref.rim(*shape)
    times = sorted(observed)
    if (len(times) < 10 or times[-1] != hit or start not in observed or
            observed[times[0]].y-y < .18*d or abs(observed[start].y-y) > .16*d or
            any((b-a)*base > .049 for a, b in zip(times, times[1:]))):
        return False
    path = [observed[t] for t in times]
    low = min(range(len(path)), key=lambda j: path[j].y)
    if (times[low] <= start or path[low].y > y-.48*d or
            abs(path[-1].x-u) > .19*w or abs(path[-1].y-v) > .17*w):
        return False
    for j, (a, b) in enumerate(zip(path, path[1:])):
        if (not .73 < a.w/b.w < 1.37 or a.distance(b) > .74*max(a.w, b.w)
                or (b.y-a.y)*(1 if j < low else -1) > .09*d):
            return False
    band = [p for p in path[low:] if abs(p.y-y) < .35*d]
    if (len(band) < 2 or not any(p.y < y for p in band) or not any(p.y >= y for p in band)
            or any(abs(p.x-x) <= .67*d or
                   (p.y >= y and abs(p.x-x) <= .5*(p.w+d)) for p in band)):
        return False
    for t, a, b, width, confidence in anchors:
        p = observed.get(t)
        if (p is None or confidence < .45 or not .79 < d*width/p.w < 1.24
                or hypot(x+d*a-p.x, y+d*b-p.y) > .20*p.w):
            return False
    return True


def _inspect(model, tools, video, h, extra, event, second, motion):
    start = extra["start"]
    hit = event["pts"]
    prior = [(t, Box(*b)) for t, *b in h["observations"]
             if .23 < (start-t)*video.base < .78 and b[-1] >= .60]
    later = [(t, Box(*b)) for t, *b in h["observations"]
             if .30 < (t-hit)*video.base < .82 and b[-1] >= .60]
    if not prior or not later:
        return None
    a, raw = prior[-1]
    b, end = later[0]
    other = Box(*extra["box"])
    if raw.iou(end) < .81 or not .4 < other.w/raw.w < .76:
        return None
    l, top, r, bot = raw.focus(video.width, video.height)
    crop = l, top, r-l, bot-top
    if min(crop[2:]) < 112 or max(crop[2:]) > 1024:
        return None
    ref, side = raw.shift(-l, -top), other.shift(-l, -top)
    clean, measured, series = {}, {}, []
    last = start-video.ticks(56)
    for f in frames(tools, video, a, b+1, crop=crop, width=4096):
        t = f.pts
        if t in (a, b):
            clean[t] = f.image
        if t < start-video.ticks(76) or t > hit:
            continue
        balls, hoops = model.objects(f.image, size=512)
        near = [p for p in balls if p.conf >= .14 and p.distance(side) <= 2.1*ref.w]
        if (len(near) != 1 or not .32*ref.w < near[0].w < .72*ref.w or
                not .67 < near[0].w/near[0].h < 1.48 or
                any(o.conf >= .24 and o.iou(ref) < .55 for o in hoops)):
            return None
        measured[t] = near[0]
        if t >= start and t-last >= video.ticks(56):
            series.append((t, f.image))
            last = t
    if (len(clean) != 2 or not series or series[0][0] != start or
            not _sweep(measured, ref, side, hit, start, video.base, crop[2:], second["seeds"][0]["evidence"])):
        return None
    # Require the primary route, the alternate seeds and the fresh crop
    # to coincide in source pixels on the exact same presentation frames.
    route = {p[0]: p for p in event["path"]}
    for n in [hit, *(p[0] for p in second["seeds"][0]["evidence"])]:
        box = next((Box(*b) for t, *b in reversed(h["roi_updates"]) if t <= n), None)
        if n not in route or box is None:
            return None
        x, y, w = box.rim(video.width, video.height)
        _, dx, dy, d, confidence = route[n]
        p = measured[n]
        if (confidence < .23 or not .77 < w*d/p.w < 1.29 or
                hypot(x+w*dx-l-p.x, y+w*dy-top-p.y) > .22*p.w):
            return None
    occupied = series[0][1]
    check = _confirm(Frame(start, occupied), ref, side, model)
    if not check:
        return None
    rim = side.rim(*crop[2:])
    if not _echo(series, rim, occupied, motion["pts"], video.base):
        return None
    structures = []
    for t, n in ((a, b), (b, a)):
        image = clean[t]
        balls, boxes = model.objects(image, size=512)
        strong = [o for o in boxes if o.conf >= .22]
        board = Board.capture(image, ref, t)
        if (not board or len(strong) != 1 or strong[0].iou(ref) < .72 or strong[0].conf < .60 or
                any(p.conf >= .14 and p.distance(side) <= 1.65*ref.w for p in balls) or
                not _exposed(image, ref, side) or not board.cleared(clean[n], side, ref) or
                not _echo(series, rim, image, None, video.base)):
            return None
        stable = board.support(clean[n], ref, n)
        one = board.one_rim(occupied, ref, side, measured[start])
        if not stable or not one:
            return None
        structures.append(dict(steady=stable, exposed=one))
    return dict(crop=list(crop), occupied=start, backgrounds=[a, b], echo=motion["pts"],
                structures=structures, scales=[dict(hoop=q.rounded(), ball=p.rounded()) for q, p in check],
                trace=[[t, *p.shift(l, top).rounded(), round(p.conf, 4)] for t, p in measured.items()])


def resolve(events, maps, video, tools, model, moving, initial):
    """Only an already measured descent with an independent net response can be restored."""
    if not video.square:
        return
    by_id = {e["id"]: e for e in events}
    for e in events:
        if (e["epoch"] in moving or e["id"] not in initial or e["reason"] != "competing_hoop"
                or len(e["conflicts"]) != 1 or not e.get("passage") or
                not any(p["direction"] == "center" for p in e["pixels"])):
            continue
        other = by_id[e["conflicts"][0]]
        h, side = maps[e["hoop"]], maps[other["hoop"]]
        nearby = [r for r in events if r["hoop"] == other["hoop"] and r is not other]
        if (len(nearby) != 1 or not h["competition_ready"] or h["samples"] < 7 or
                side["samples"] != 1 or side["competition_ready"] or side["median_conf"] >= .45 or
                any(o["manual"] or o["conflicts"] for o in (h, side)) or
                any(o is not h and o is not side and o["epoch"] == h["epoch"]
                    and o["start"] <= e["pts"] and o["verified"] >= side["start"]
                    and Box(*o["box"]).distance(Box(*h["box"])) < 1.8*h["source_pixels"]
                    for o in maps.values()) or
                not .24 < (e["pts"]-side["start"])*video.base < .70 or
                other["conflicts"] != [e["id"]] or other["path"] or other["channels"] != ["ball"] or
                len(other["seeds"]) != 1 or len(other["seeds"][0]["evidence"]) != 2):
            continue
        motion, = nearby
        if (motion["reason"] != "motion_only" or motion["conflicts"] or len(motion["seeds"]) != 1 or
                not side["start"] < motion["pts"] < other["pts"] < e["pts"] or
                any(p["direction"] != "unknown" for o in (motion, other) for p in o["pixels"])):
            continue
        proof = _inspect(model, tools, video, h, side, e, other, motion)
        if not proof:
            continue
        # Keep all three records addressable and mutually exclusive. A shooter
        # position may be displayed, but this may not establish a group identity.
        records = [e, other, motion]
        for r in records:
            r["conflicts"] = [s["id"] for s in records if s is not r]
        e.update(projection=proof, result="likely", reason="measured_primary")
        for r in (other, motion):
            r["reason"] = "possible_projection"
