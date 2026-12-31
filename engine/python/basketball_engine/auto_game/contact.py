"""Re-inspect a missing launch in a small source crop, never reassign a disputed ball."""

from __future__ import annotations

from math import hypot, sqrt
from statistics import median

import cv2
import numpy as np

from .events import Ball
from .flight import Arc, _arrival, arcs, localize
from .media import frames
from .tracks import Scene


def _pixels(ball: Ball, rim):
    x, y, w = rim
    return ball.x*w+x, ball.y*w+y, ball.d*w


def _islands(image, diameter):
    """Compact warm patches only. A patch is neither a detection nor a release."""
    if diameter < 14:
        return []
    d = max(5, round(diameter*.65))
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    mask = (((h < 19) | (h > 175)) & (s >= 80) & (v >= 60) & (v < 225)).astype(np.float32)
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d)).astype(np.float32)
    core = cv2.filter2D(mask, -1, disk / disk.sum(), borderType=cv2.BORDER_CONSTANT)
    span = round(diameter * 1.6)
    outer = cv2.boxFilter(mask, -1, (span, span), borderType=cv2.BORDER_CONSTANT)
    peaks = []
    for _ in range(12):
        _, mass, _, (x, y) = cv2.minMaxLoc(core)
        if mass < .52:
            break
        edge = min(x, y, image.shape[1]-x, image.shape[0]-y)
        if edge > .55*diameter and mass - outer[y, x] > .24:
            peaks.append((x, y, round(mass, 3)))
        cv2.circle(core, (x, y), round(.65*diameter), 0., -1)
    return peaks


def _lift(arc, scenes, measurements, base):
    """Read backward from a unique rising ball, stopping on missing/competing motion."""
    first = arc.points[0]
    origin = first.pts
    index = {s.pts: s for s in scenes}
    x, y, d = _pixels(first, index[origin].rim)
    anchors = [p for p in arc.points[:5] if p.pts in measurements and p.conf > .3]
    matches = []
    for p in anchors:
        u, v, size = _pixels(p, index[p.pts].rim)
        if any(hypot(a-u, b-v) < .31*size and score > .64 for a, b, score in measurements[p.pts]):
            matches.append(p)
    if len(matches) < 3 or matches[0] is not first or first.y-matches[-1].y < .8*first.d:
        return []
    found, last = [], origin
    for t in sorted((t for t in measurements if t < origin), reverse=True):
        age = float((last - t)*base)
        if age > .091 or (origin-t)*base > .31:
            break
        rows = [(a, b) for a, b, _ in measurements[t] if abs(a-x) < d*(.40+age*7)
                and -.32*d < b-y < d*(.28+age*25)]
        if len(rows) > 1:
            break
        if not rows:
            continue
        x, y = rows[0]
        if any(p.conf >= .16 and .42*d < hypot(p.x-x, p.y-y) < 1.6*d for p in index[t].balls):
            return []
        u, v, w = index[t].rim
        found.append(Ball(t, (x-u)/w, (y-v)/w, d/w, 0.))
        last = t
    if len(found) < 4 or (origin-last)*base < .15 or max(p.y-first.y for p in found) < 1.52*first.d:
        return []
    # Require the earlier lift to include an actual slowing or turning point.
    if min(abs(a.y-b.y) for a, b in zip(found[1:], found[2:])) > .38*first.d:
        return []
    return found[::-1]


def _origin(flights, pts, base, route):
    arrivals = [f for f in flights if _arrival(f, pts, base, route) is not None]
    if len(arrivals) != 1 or not route:
        return None
    arc, = arrivals
    first = arc.points[0]
    if (len(arc.points) < 8 or arc.contests or not .33 <= (pts-first.pts)*base <= 2.
            or any((b-a)*base > .19 for a, b in arc.breaks)):
        return None
    early = [p for p in arc.points[:12] if (p.pts-first.pts)*base < .4]
    if len(early) < 3 or first.y < -.3 or first.y-min(p.y for p in early) < .6:
        return None
    return arc


def _agrees(initial, updated, base):
    """Both resolutions must trace the same flight beyond the local patch."""
    first = initial.points[0]
    after = {p.pts: p for p in updated.points}
    agreed = [p for p in initial.points if p.pts in after and
              hypot(p.x-after[p.pts].x, p.y-after[p.pts].y) < .34*p.d]
    return (len(agreed) >= 5 and (agreed[0].pts-first.pts)*base <= .09 and
            (agreed[-1].pts-first.pts)*base > .26)


def _compatible(old, new, base):
    if new.selected is None or new.selected.score < .64:
        return False
    return all(p.key == new.selected.key and abs(p.pts-new.selected.pts)*base <= .18 for p in old.choices)


def challenge(model, tools, video, scenes, tracks, pts, route, flights, original):
    """Return the tested localization and its supporting arcs, without mutating the baseline."""
    base = video.base
    if original.reason not in ("weak_departure", "no_departure"):
        return original, flights, None
    if any(original.diagnostics.get(k) for k in ("competing_ball", "disputed_hold")):
        return original, flights, None
    initial = _origin(flights, pts, base, route)
    if initial is None:
        return original, flights, None
    first = initial.points[0]
    subset = [s for s in scenes if -.47 <= (s.pts-first.pts)*base <= .225]
    by_time = {s.pts: s for s in subset}
    rim = by_time[first.pts].rim
    u, v, _ = _pixels(first, rim)
    size = median(p.d for p in initial.points[:4])*rim[2]
    side = min(video.width, video.height, 1536, round(12*size))
    if side < max(112, size*6) or min(by_time) == first.pts:
        return original, flights, None
    x = max(0, min(video.width-side, round(u-.50*side)))
    y = max(0, min(video.height-side, round(v-.37*side)))
    crop = (x, y, side, side)
    extra, patches = {}, {}
    for frame in frames(tools, video, min(by_time), max(by_time)+1, width=4096, crop=crop):
        t = frame.pts
        if t not in by_time:
            continue
        extra[t] = [Ball(t, p.x+x, p.y+y, sqrt(p.w*p.h), p.conf)
                    for p in model.objects(frame.image, size=512)[0]
                    if .48 <= p.w/p.h <= 2.1 and min(p.l, p.t, side-p.r, side-p.b) > 1.]
        if original.reason == "weak_departure":
            patches[t] = [(x+a, y+b, m) for a, b, m in _islands(frame.image, size)]
    report = dict(stage="rejected", crop=list(crop), frames=len(extra), start=first.pts,
                  baseline=original.reason, patch_pts=[])
    if extra.keys() != by_time.keys():
        return original, flights, report
    observed = [Scene(s.pts, s.people, extra[s.pts]+s.balls, s.rim) if s.pts in extra else s for s in scenes]
    refined = arcs(observed, base)
    arrivals = [f for f in refined if _arrival(f, pts, base, route) is not None]
    if len(arrivals) != 1 or arrivals[0].contests or not _agrees(initial, arrivals[0], base):
        return original, flights, report
    result = localize(observed, tracks, pts, base, route=route, flights=refined)
    if _compatible(original, result, base):
        report["stage"] = "local_detection"
        return result, refined, report
    # Hue is only a challenge to timing for an already localized weak candidate.
    # No colour patch can start a flight, introduce a person, or resolve a tie.
    if not (patches and result.reason == "weak_departure" and
            len(original.choices) == len(result.choices) == 1 and
            original.choices[0].key == result.choices[0].key and arrivals[0].points[0].y > .45):
        return original, flights, report
    arrival, = arrivals
    prefix = _lift(arrival, observed, patches, base)
    if not prefix:
        return original, flights, report
    # Keep detector confidence zero for image measurements. They cannot be
    # a release/arrival or a departure. Conservation of the original route is mandatory.
    checked = [Arc(prefix+f.points, f.contests, f.breaks) if f is arrival else f for f in refined]
    candidate = localize(observed, tracks, pts, base, route=route, flights=checked)
    if (_compatible(original, candidate, base) and _compatible(result, candidate, base)
            and candidate.selected.score >= .86
            and any(p.pts in candidate.selected.held and p.conf > .3 for p in arrival.points)
            and len(set(candidate.selected.held).intersection(p.pts for p in prefix)) >= 3):
        report.update(stage="measured_lift", patch_pts=[p.pts for p in prefix])
        return candidate, checked, report
    return original, flights, report
