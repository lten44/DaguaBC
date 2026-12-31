"""Recover a short lift whose ball first becomes visible above overlapping people.

Verify the flight in the scene, hand it to the native hoop observation, and
then check the missing onset at two local scales. Never extrapolate a hold
through a screen. A verified release time need not identify a person.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot
from statistics import median

import cv2
import numpy as np

from . import arm_edge, arm_lift, flight, reach, rim_gap, uncover
from .events import Ball


@dataclass(frozen=True)
class Window:
    stamps: list[int]
    crop: tuple[int, int, int, int]
    size: int
    start: int
    route: dict[int, Ball]
    overlap: list[int]


def eligible(event, z):
    return bool((event.get("reason") == "observed_descent" or rim_gap.entrance(event))
                and arm_lift.eligible(event, z)
                and not any(v for k, v in z.diagnostics.items() if k not in ("arrivals", "missing_hold")))


def _handoff(event, obs, arc, repeats, base):
    """Only accept a weak merged rim box after the *same* ball reached the iron."""
    gap = rim_gap.entrance(event)
    end = gap[0] if gap else event["pts"]
    proof = event.get("passage", {})
    native = {p[0]: Ball(*p) for p in event["path"]}
    if (not proof or proof.get("contact") != end
            or (not gap and proof.get("previous") != "observed_descent")
            or not proof.get("exit") or not proof.get("mesh") or not proof.get("approach")
            or proof.get("alternate") or proof.get("dwell") or end not in obs
            or len(native) != len(event["path"]) or end not in native
            or any(native.get(p[0]) != Ball(*p) for p in proof["approach"])):
        return None
    wide = {p.pts: p for p in arc.points}
    together = [t for t in obs if t in native and t <= end and t in wide
                and min(wide[t].conf, native[t].conf) >= .32]
    if (len(together) < 6 or len(wide) != len(arc.points)
            or (together[-1]-together[0])*base < .19 or not 0 <= (end-together[-1])*base <= .085
            or any(t not in together for t in obs if together[0] <= t <= together[-1])
            or any(abs(native[t].x-wide[t].x) + abs(native[t].y-wide[t].y) > .19*wide[t].d
                   or not .83*wide[t].d < native[t].d < 1.18*wide[t].d for t in together)):
        return None
    last = together[-1]
    if native[last].y-min(native[t].y for t in together) < .35:
        return None
    tail = [native[t] for t in native if last <= t <= end and t not in repeats]
    centers = set()
    if gap:
        x, y = gap[1]
        if hypot(native[end].x-x, native[end].y-y) > .22*native[end].d:
            return None
        centers.add(end)
    for row in event.get("pixels", ()):
        if row["direction"] not in ("unknown", "center"):
            return None
        for t, x, y, _ in row.get("evidence", {}).get("center", ()):
            if t in native and together[0] <= t <= end:
                p = native[t]
                if hypot(p.x-x, p.y-y) > .22*p.d:
                    return None
                centers.add(t)
    if (not tail or tail[-1].pts != end or (not gap and not -.20 < tail[-1].y < .20)
            or (gap and not -.35 < tail[-1].y < -.14)
            or [p.pts for p in tail] != [t for t in obs if last <= t <= end]):
        return None
    for a, b in zip(tail, tail[1:]):
        if (not 0 < (b.pts-a.pts)*base < .08 or not .07 < b.y-a.y < .39
                or abs(b.x-a.x) > .16 or abs(b.x) > .42 or not .8 < b.d/a.d < 1.2
                or (b.pts != end and b.conf < .45) or b.pts not in centers):
            return None
        x, y, w = obs[b.pts].rim
        near = [p for p in obs[b.pts].balls if p.conf >= .10 and
                hypot(p.x-x-w*b.x, p.y-y-w*b.y) < 4*w*b.d]
        # The wide detector may merge the rim with the ball. Such a box
        # cannot be counted as a track point, nor can it hide another ball.
        if (len(near) > 1 or any(p.conf > .20 or not 1.6*w*b.d < p.d < 2.25*w*b.d
                                or hypot(p.x-x-w*b.x, p.y-y-w*b.y) > .49*p.d for p in near)):
            return None
    return together


def request(scenes, arcs, event, repeated, changes, base):
    obs = {s.pts: s for s in scenes}
    gap = rim_gap.entrance(event)
    end = gap[0] if gap else event["pts"]
    native = [Ball(*p) for p in event["path"]]
    options = [a for a in arcs if flight._arrival(a, end, base, native) is not None]
    if (len(options) != 1 or len(obs) != len(scenes) or not native
            or any(q.d <= 0 or b.pts <= q.pts for q, b in zip(native, native[1:]))):
        return None
    arc, = options
    if arc.breaks or arc.contests or arc.exit_pts or len(arc.points) < 13:
        return None
    seed = arc.points[0]
    if (not .8 < abs(seed.x) < 2.3 or not .74 < seed.y < 2.55
            or not .5 < (end-seed.pts)*base < 1.15):
        return None
    stamps = [t for t in obs if -.37 < (t-seed.pts)*base < .42]
    if (not 16 <= len(stamps) <= 29 or seed.pts not in stamps or stamps.index(seed.pts) < 7
            or any(a <= end and b >= stamps[0] for a, b, _ in changes)):
        return None
    times = [t for t in obs if stamps[0] <= t <= end]
    repeats = {t for t in repeated if stamps[0] <= t <= end}
    if (repeats.intersection(times) or any(not .021 < (b-a)*base < .081 or
            (b-a)*base > .049 and not any(a < r < b for r in repeats) for a, b in zip(times, times[1:]))):
        return None
    common = _handoff(event, obs, arc, repeats, base)
    if not common:
        return None
    path = [p for p in arc.points if p.pts <= common[-1]]
    if [p.pts for p in path] != [t for t in times if seed.pts <= t <= common[-1]]:
        return None
    raw = {p.pts: arm_lift._one(obs[p.pts], p) for p in path}
    if len(raw) < 12 or any(not p or p.conf < .30 for p in raw.values()):
        return None
    d = round(median(q.d for q in list(raw.values())[:6]))
    if (not 22 <= d <= 46 or any(not .8*d < p.d < 1.2*d for p in raw.values())
            or np.ptp([obs[t].rim for t in times], axis=0).max() > .095*d):
        return None
    xy = np.array([(p.x, p.y) for p in raw.values()])/d
    dx, dy = np.diff(xy, axis=0).T
    peak = int(np.argmin(xy[:, 1]))
    if (peak < 6 or len(xy)-peak < 5 or np.ptp(xy[:, 1]) < 3.
            or max(dy[:5]) > -.22 or max(dy[:peak]) > .08 or min(dy[peak:]) < -.08
            or max(abs(dx)) > .52 or max(abs(dy)) > 1.12
            or np.max(abs(np.diff(dx))) > .27 or np.max(abs(np.diff(dy))) > .25
            or max(dx*np.sign(seed.x)) > .08):
        return None
    start = raw[seed.pts]
    x = 2*round((start.x-(5+np.sign(seed.x))*d)/2)
    y = 2*round((start.y-4.5*d)/2)
    return Window(stamps, (x, y, 10*d, 15*d), d, seed.pts, raw, common)

def _background(images, ref, size):
    """Two textured controls clear of the rising ball must stay registered."""
    result = []
    w = ref.shape[1]
    for l, r in [(4, round(.35*w)), (round(.76*w), w-4)]:
        region = np.s_[5:round(5.08*size), l:r]
        patch = cv2.cvtColor(ref[region], cv2.COLOR_BGR2GRAY)
        if patch.std() < 9 or cv2.cornerMinEigenVal(patch, 5).max() < .0003:
            return None
        worst = 1.
        for im in images.values():
            search = cv2.cvtColor(im[2:round(5.08*size)+3, l-3:r+3], cv2.COLOR_BGR2GRAY)
            scores = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
            if np.argmax(scores) != 24 or scores[3, 3] < .97:
                return None
            worst = min(worst, float(scores[3, 3]))
        result.append(round(worst, 4))
    return result


def _measure(model, w, images, obs, ref, check):
    i = w.stamps.index(w.start)
    stamps = w.stamps[i-1:i+5]
    x, y, _, _ = w.crop
    d = w.size
    series = []
    for t in stamps:
        check()
        views = []
        for size in (512, 640):
            balls, _ = model.objects(images[t], size=size)
            near = [b for b in balls if b.conf >= .13 and .4*d < b.w < 1.8*d and .4*d < b.h < 1.8*d]
            if (len(near) != 1 or near[0].conf < .48 or not .77 < near[0].h/near[0].w < 1.32
                    or not .78*d < (near[0].h+near[0].w)/2 < 1.2*d):
                return []
            views.append(near[0])
        a, b = views
        if a.distance(b) > .12*d or abs(a.w-b.w)+abs(a.h-b.h) > .29*d:
            return []
        p = Ball(t, a.x, a.y, (a.w+a.h)/2, min(a.conf, b.conf))
        if not reach._disk(images[t], ref, p):
            return []
        if t == stamps[0]:
            # The early ball must actually be observed in the native crop.
            # A nearby second ball in the original scene precludes this rescue.
            if any(q.conf >= .10 and hypot(q.x-p.x-x, q.y-p.y-y) < 5*d for q in obs[t].balls):
                return []
        else:
            q = w.route.get(t)
            if not q or hypot(q.x-p.x-x, q.y-p.y-y) > .15*d or abs(p.d-q.d) > .18*d:
                return []
        series.append(p)
    if len(series) != 6:
        return []
    dx, dy = np.diff([(p.x/d, p.y/d) for p in series], axis=0).T
    if (np.max(abs(dx)) > .38 or np.max(abs(np.diff(dx))) > .21
            or min(dy) < -1.1 or max(dy) > -.27 or np.max(abs(np.diff(dy))) > .19):
        return []
    return series


def _clear(im, ref, p, held):
    """Check the full outside of the ball except the measured supporting palm."""
    r = round(1.08*p.d)
    x, y = round(p.x), round(p.y)
    if min(x, y, im.shape[1]-x-1, im.shape[0]-y-1) < r:
        return False
    region = np.s_[y-r:y+r+1, x-r:x+r+1]
    diff = im[region].astype(np.int16)-ref[region]
    fg = (np.abs(diff).max(axis=2) > 22) | (np.abs(diff[:, :, 2, None]-diff[:, :, :2]).max(axis=2) > 8)
    yy, xx = np.mgrid[-r:r+1, -r:r+1]
    radius = np.hypot(xx, yy)/p.d
    ring = (radius > .65) & (radius < .94)
    if held:
        ring &= np.abs(np.arctan2(xx, yy)) > .73
    else:
        # A faint finger could disappear beneath both forearm thresholds.
        # Require a raw clear row and no persistent low-contrast bridge.
        gap = diff[round(r+.67*p.d):round(r+p.d), round(r-.37*p.d):round(r+.37*p.d)]
        faint = np.abs(gap).max(axis=2) > 5
        if faint.mean() > .16 or faint.sum(axis=1).min() > 0 or faint.mean(axis=0).max() > .60:
            return False
    # A whole finger cannot disappear into a low *average* over the ring.
    _, _, stats, _ = cv2.connectedComponentsWithStats((ring & fg).astype(np.uint8))
    return bool(fg[ring].mean() < .05 and
                all(min(row[2], row[3]) < .13*p.d and max(row[2], row[3]) < .27*p.d for row in stats[1:]))


def _continuous(im, arm, size):
    # Closing in the silhouette must not bridge an actual colour break,
    # another arm, or a strip of differently coloured wall under the ball.
    x, y = arm.wrist
    u, v = arm.junction
    rows = np.arange(round(y), round(v+.12*size))
    half = round(.095*size)
    if (len(rows) < 3 or rows[0] < 0 or rows[-1] >= len(im) or min(x, u) <= half
            or max(x, u)+half >= im.shape[1]-1):
        return False
    centers = np.linspace(x, u, len(rows)).round().astype(int)
    strip = im[rows[:, None], centers[:, None]+np.arange(-half, half+1)]
    colors = np.median(strip, axis=1)
    steps = np.diff(colors, axis=0)
    return bool(np.linalg.norm(steps, axis=1).max() < 82 and max(abs(steps[:, 0]-steps[:, 2])) <= 18)


def _gesture(images, ref, balls, size, base):
    if (len(balls) != 6 or not .055 <= (balls[2].pts-balls[0].pts)*base <= .15
            or not .075 <= (balls[5].pts-balls[2].pts)*base <= .16):
        return None
    arms = {}
    for i, p in enumerate(balls[1:]):
        im = images[p.pts]
        if not _clear(im, ref, p, i < 2):
            return None
        a, b = (uncover._arm(im, ref, p, size, th) for th in (9, 10))
        if (not a or not b or max(abs(a.gap-b.gap), abs(a.width-b.width)) > .16
                or not .22 < a.width < .75 or not (.42 if i == 0 else .9) < a.extent < 2.62
                or hypot(*np.subtract(a.junction, b.junction)) > .21*size
                or hypot(*np.subtract(a.wrist, b.wrist)) > .20*size
                or abs(a.junction[0]-a.wrist[0]) > .77*size or not _continuous(im, a, size)):
            return None
        if i < 2:
            if max(a.gap, b.gap) > .63 or abs(a.wrist[0]-p.x) > .35*size:
                return None
        elif min(a.gap, b.gap) < .90:
            return None
        arms[p.pts] = a
    seq = list(arms.values())
    if (seq[1].extent-seq[0].extent < .42 or seq[0].wrist[1]-seq[1].wrist[1] < .38*size
            or any(b.gap-a.gap < .22 for a, b in zip(seq[1:], seq[2:]))
            or any(hypot(*np.subtract(b.junction, a.junction)) > .60*size for a, b in zip(seq, seq[1:]))
            or seq[-1].gap < 1.85):
        return None
    return arms


def verify(model, tools, video, scenes, arcs, event, tracking, repeated, changes, check):
    w = request(scenes, arcs, event, repeated, changes, video.base)
    if not w or not video.square:
        return None
    x, y, width, height = w.crop
    if (min(x, y) < 0 or x+width > video.width or y+height > video.height
            or width*height*len(w.stamps)*3 > 24 << 20):
        return None
    images = reach._sample(tools, video, w.stamps, w.crop, check)
    if not images:
        return None
    ref = reach._reference(list(images.values()))
    board = _background(images, ref, w.size)
    if not board:
        return None
    obs = {s.pts: s for s in scenes}
    balls = _measure(model, w, images, obs, ref, check)
    arms = _gesture(images, ref, balls, w.size, video.base)
    if not arms:
        return None
    tick = balls[2].pts
    result = arm_edge.locate(w, images, obs, tracking, balls, arms)
    if not result:
        return tick, None
    body, evidence = result
    # The first local ball is evidence of ascent, not a third measured hand.
    release = dict(pts=tick, method="layup_arm", box=body.rounded(),
                   coupled=[balls[1].pts, tick], departed=[p.pts for p in balls[3:]])
    proof = dict(crop=list(w.crop), size=w.size, overlap=w.overlap, background=board,
                 bracket=[tick, balls[3].pts], gaps=[round(a.gap, 3) for a in arms.values()],
                 source_balls=[Ball(p.pts, p.x+x, p.y+y, p.d, p.conf).compact() for p in balls], **evidence)
    return tick, (release, proof)
