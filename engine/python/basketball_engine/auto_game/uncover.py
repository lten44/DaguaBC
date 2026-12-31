"""A supporting hand can precede a distinct body detection on a contested layup.

The weak full-body proposal only supplies a *time*. Require a newly separated
trajectory and independent local pixel evidence tied to the last contact.
Never promote it to identity evidence or revise a physical outcome here.
"""
from __future__ import annotations

from math import hypot
from statistics import median

import cv2
import numpy as np

from . import reach
from .appearance import obstruction
from .events import Ball
from .vision import Box


def eligible(e, z):
    return bool(e["result"] == "likely" and not e["conflicts"] and
                not any(e.get(k) for k in ("projection", "shot_anchor", "launch_probe")) and
                z.reason == "weak_departure" and not z.selected and len(z.choices) == 1 and
                z.diagnostics.get("arrivals") == 1 and
                not any(v for k, v in z.diagnostics.items() if k not in ("arrivals", "missing_hold")) and
                len(z.choices[0].held) >= 2 and len(z.choices[0].depart) >= 3)


def _route(obs, z, event, start, base):
    """Every observation up to the hoop, allowing one native-only rim contact."""
    seed = z.choices[0]
    points = {b.pts: b for b in z.path}
    times = [t for t in obs if start <= t <= seed.arrival]
    if (len(times) < 14 or len(points) != len(z.path) or times[-1] != seed.arrival
            or not .36 <= (times[-1]-start)*base <= 1.05
            or any(not 0 < (b-a)*base <= .081 for a, b in zip(times, times[1:]))):
        return None
    if abs(times[-1]-event["pts"])*base > .075:
        return None
    native = {t: (x, y, d, c) for t, x, y, d, c in event["path"]}
    route, matches, missing = {}, 0, 0
    for t in times:
        row = obs[t]
        x, y, w = row.rim
        if w <= 0:
            return None
        if t not in points:
            missing += 1
            if (missing > 1 or t not in native or not 0 < (seed.arrival-t)*base < .075
                    or abs(native[t][0]) > .58 or abs(native[t][1]) > .5 or native[t][3] < .10):
                return None
            u, v, d, c = native[t]
        else:
            b = points[t]
            u, v, d, c = b.x, b.y, b.d, b.conf
            if c < .23:
                return None
            if t in native and native[t][3] >= .23:
                if hypot(u-native[t][0], v-native[t][1]) > .38*d:
                    return None
                matches += 1
        ball = Ball(t, x+u*w, y+v*w, d*w, c)
        near = [p for p in row.balls if p.conf >= .11 and .4*ball.d < p.d < 1.9*ball.d
                and hypot(p.x-ball.x, p.y-ball.y) <= 5*ball.d]
        if t in points:
            if (len(near) != 1 or abs(near[0].conf-c) > .001 or hypot(near[0].x-ball.x, near[0].y-ball.y) > .05
                    or abs(near[0].d-ball.d) > .05):
                return None
        elif near:
            return None
        route[t] = ball
    scale = round(median(b.d for b in route.values()))
    if matches < 5 or not 22 <= scale <= 46 or any(not .72*scale < b.d < 1.34*scale for b in route.values()):
        return None
    # The ball can briefly obscure the rim. Only at an independently
    # measured crossing can the fitted rim width differ from its approach.
    ref = np.array(obs[start].rim)
    for t, b in route.items():
        shift = np.abs(np.array(obs[t].rim)-ref)/scale
        if shift.max() > .09 and (shift.max() > .20 or max(shift[:2]) > .11 or
                t not in native or abs(native[t][1]) > .40 or abs(native[t][0]) > .5):
            return None
    xy = np.array([(b.x, b.y) for b in route.values()])/scale
    apex = int(np.argmin(xy[:, 1]))
    dx, dy = np.diff(xy, axis=0).T
    # An approach may bank against the board. Reject a second ascent or
    # sideways change of direction before reaching the rim.
    if (apex < 6 or len(xy)-apex < 5 or np.ptp(xy[:, 1]) < 3. or
            dy[:5].max() > -.18 or dy[:apex].max() > .10 or dy[apex:].min() < -.10 or
            np.abs(dx).max() > .53 or np.abs(dy).max() > 1.25 or
            np.abs(np.diff(dx[:apex])).max() > .31 or
            any(abs(p.x) > 1.3 or p.y < -2.3 for p in points.values() if p.pts > times[apex])):
        return None
    return route, scale


def _same(series, tracks, sign):
    common = None
    for t, p in series.items():
        found = [k for k, q in tracks.at.get(sign*t, {}).items() if p is q]
        if len(found) != 1 or common is not None and found[0] != common:
            return False
        common = found[0]
    return True


def _emerging(tracks, strict, reverse, stamps, seed, scale, obs):
    """The new candidate and old rival must separate and remain individually visible."""
    t, last = stamps[0], stamps[-1]
    front = tracks.traces[seed.key].points
    if not all(k in front for k in stamps):
        return None
    rival = {k: front[k] for k in stamps}
    if not _same(rival, strict, 1) or not _same(rival, reverse, -1):
        return None
    candidates = []
    for key, person in tracks.at[t].items():
        points = tracks.traces[key].points
        if (key == seed.key or t != min(points) or abs(person.box.x-seed.box.x) > 2.7*scale
                or person.box.iou(front[t].box) < .10 or not all(k in points for k in stamps)):
            continue
        side = 1 if person.box.x > front[t].box.x else -1
        emerging = {k: points[k] for k in stamps}
        boxes = [p.box for p in emerging.values()]
        gaps = np.array([side*(points[k].box.x-front[k].box.x) for k in stamps])/scale
        if (not _same(emerging, strict, 1) or not _same(emerging, reverse, -1)
                or any(q.conf < .4 or not (5.1*scale < q.h < 10*scale and 1.8*scale < q.w < 4*scale)
                       for q in boxes) or gaps.min() < .8 or gaps[-1] < 3.
                or not 1.6 < side*(boxes[-1].x-person.box.x)/scale < 4.
                or any(not .055 < side*(b.x-a.x)/scale < .85 or abs(b.t-a.t) > .47*scale
                       for a, b in zip(boxes, boxes[1:]))
                or any((k, j) in tracks.ambiguous for k in (t, last) for j in (key, seed.key))
                or min(boxes[-1].conf, front[last].box.conf) < .60
                or boxes[-1].iou(front[last].box) or emerging[last].occlusion > .15):
            continue
        # A second upper body inside a full-height box still counts. Only
        # allow enclosed lower fragments or weak partials without a new top.
        for k in stamps:
            new, old = emerging[k].box, rival[k].box
            local = []
            for p in obs[k].people:
                q = p.box
                if p is emerging[k] or p is rival[k]:
                    continue
                if abs(q.x-new.x) > 2.5*scale and q.iou(new) == 0:
                    continue
                shoulder = q.t < new.t+.75*scale and q.b > new.t+.35*scale
                if (q.h > .65*new.h or shoulder and (q.conf >= .20 or q.t < min(old.t, new.t)-.3*scale)
                        or not any(
                        q.l > b.l-.4*scale and q.r < b.r+.4*scale and
                        q.t > b.t-.4*scale and q.b < b.b+.4*scale for b in (new, old))):
                    return None
                local.append(q)
            if emerging[k].occlusion > obstruction(new, [old, *local])+.12:
                return None
        candidates.append(emerging)
    return (candidates[0], rival) if len(candidates) == 1 else None


def _arm(image, ref, ball, scale, threshold):
    """Find one continuous hand and forearm even in front of a similar-tone wall."""
    x, y, d = ball.x, ball.y, ball.d
    top, bottom = round(y+.55*d), round(y+5*scale)
    left, right = round(x-2*scale), round(x+2*scale)
    if min(top, left) < 0 or right > image.shape[1] or bottom > image.shape[0]:
        return None
    low = round(y+.34*d)
    region = np.s_[low:bottom, left:right]
    delta = image[region].astype(np.int16)-ref[region]
    chroma = np.abs(delta[:, :, 2, None]-delta[:, :, :2]).max(axis=2)
    moving = (np.abs(delta).max(axis=2) > 3*threshold) | (chroma > threshold)
    # Separate raw support from a gap that morphological closing could fill.
    radius = round(.25*scale)
    col = round(x)-left
    bridge = moving[:round(y+.65*d)-low, col-radius:col+radius]
    clear = moving[round(y+.62*d)-low:round(y+.82*d)-low, col-radius:col+radius]
    touching = bridge.sum(axis=1).min() >= .12*scale
    detached = clear.mean() < .12 and clear.sum(axis=1).min() == 0
    moving = moving[top-low:]
    kernel = np.ones((2*round(.06*scale)+1,)*2, np.uint8)
    fg = cv2.morphologyEx(moving.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(fg)
    keep = (stats[:, 1]+stats[:, 3] > 2.9*scale) & (stats[:, 4] > scale**2)
    keep[0] = False
    edges = np.diff(np.pad(keep[labels].astype(np.int8), ((0, 0), (1, 1))), axis=1)
    width, center = [], []
    core = round(.24*scale)
    first = None
    for j, row in enumerate(edges, top):
        if j < y+.575*d:
            continue
        cuts = np.flatnonzero(row)+left
        parts = [(int(a), int(b)) for a, b in zip(cuts[::2], cuts[1::2]) if b-a >= .08*scale]
        if first is None:
            runs = [(a, b) for a, b in parts if abs((a+b)/2-x) < .70*scale]
            if not runs:
                continue
            first = j
        else:
            runs = [(a, b) for a, b in parts if a < r and b > l]
        if len(runs) != 1:
            return None
        l, r = runs[0]
        if r-l > 1.06*scale:
            if not width or not (touching if (first-y)/d <= .63 else detached):
                return None
            if detached and threshold == 7:
                # Require an intact taper at the tip in the inclusive mask.
                # A truncated palm can otherwise fake a growing separation.
                i, mid = first-top, round(center[0])-left
                half = round(.4*scale)
                palm = moving[i:i+round(.31*scale), mid-half:mid+half].sum(axis=1)
                if (len(palm) < .25*scale or
                        np.median(palm[round(.15*scale):]) < palm[:round(.06*scale)].mean()+.08*scale):
                    return None
            return reach.Arm((first-y)/d, len(width)/scale, median(width)/scale,
                             (center[0], first), (center[-1], j))
        # Closing may join noisy edges, never invent a section of arm.
        mid = round((l+r)/2)-left
        if moving[j-top, mid-core:mid+core].sum() < (2 if threshold == 7 else 1):
            return None
        if center and abs((l+r)/2-center[-1]) > .28*scale:
            return None
        center.append((l+r)/2)
        width.append(r-l)
    return None


def _contact(images, ref, balls, scale):
    arms = {}
    if len(balls) != 6:
        return None
    for i, (t, b) in enumerate(balls.items()):
        im = images[t]
        if b.conf < .28 or not reach._disk(im, ref, b):
            return None
        a, q = (_arm(im, ref, b, scale, th) for th in (7, 9))
        if (not a or not q or abs(a.gap-q.gap) > .14 or abs(a.width-q.width) > .18
                or np.linalg.norm(np.subtract(a.junction, q.junction)) > .25*scale
                or np.linalg.norm(np.subtract(a.wrist, q.wrist)) > .23*scale):
            return None
        # Contact may be foreshortened by the second hand. At and after
        # release the entire supporting arm up to the sleeve has to be clear.
        minimum = (.15, .75, 1.25)[min(i, 2)]
        if (not minimum < a.extent < 2.6
                or not .18 < a.width < (.98 if i == 0 else .65)
                or abs(a.junction[0]-a.wrist[0]) > .82*scale):
            return None
        if i < 3:
            if max(a.gap, q.gap) > .63 or abs(a.wrist[0]-b.x) > .32*scale:
                return None
        elif min(a.gap, q.gap) < .85:
            return None
        arms[t] = a
    chain = list(arms.values())
    if (any(bottom.gap-top.gap < .30 for top, bottom in zip(chain[2:], chain[3:]))
            or any(np.linalg.norm(np.subtract(a.junction, b.junction)) > .86*scale
                   for a, b in zip(chain, chain[1:]))
            or chain[0].wrist[1]-chain[2].wrist[1] < scale or chain[-1].gap < 1.9):
        return None
    return arms


def _sleeve(images, ref, boxes, arms, scale):
    """The arm must meet moving fabric consistent with the later torso."""
    colors = []
    r = round(.25*scale)
    for t, box in boxes.items():
        x, y = round(box.x), round(box.t+.30*box.h)
        colors.append(np.median(images[t][y-r:y+r, x-r:x+r], axis=(0, 1)))
    shirt = np.median(colors, axis=0)
    if np.sum(np.linalg.norm(colors-shirt, axis=1) < 32) < 4:
        return False
    for i, (t, box) in enumerate(list(boxes.items())[:4]):
        x, y = map(round, arms[t].junction)
        if (abs(x-box.x) > .85*scale or abs(y-box.t) > .55*scale or
                min(x, y) < scale or max(x+scale-images[t].shape[1], y+scale-images[t].shape[0]) > 0):
            return False
        patch = np.s_[y:y+round(.75*scale), x-round(.32*scale):x+round(.32*scale)+1]
        material = np.linalg.norm(images[t][patch]-shirt, axis=2) < 38
        active = cv2.absdiff(images[t][patch], ref[patch]).max(axis=2) > 24
        cloth = material & active
        if cloth.mean() < .10 or i < 3 and (cloth.mean() < .18 or not cloth[:r, r-2:r+6].any()):
            return False
        if active[:r].sum(axis=1).min() < .2*scale:
            return False
    return True


def _track(grays, boxes, rivals, arms, scale, *, upper):
    """Follow the same textured points back to the supporting shoulder or hips.

    Do not re-seed across an occlusion or allow a single contour to carry a
    body. The foreground player's motion must disagree with both patches.
    """
    times = list(boxes)[:4 if upper else 6][::-1]
    start, end = times[0], times[-1]
    first, last = boxes[start], boxes[end]
    if upper:
        x, y = arms[start].junction
        box = (round(x-.64*scale), round(y-.28*scale), round(x+.85*scale), round(y+1.25*scale))
    else:
        box = tuple(map(round, (first.l+.05*first.w, first.t+.39*first.h,
                           first.r-.05*first.w, first.t+.67*first.h)))
    l, t, r, b = box
    if min(l, t) < 0 or r > grays[start].shape[1] or b > grays[start].shape[0]:
        return None
    mask = np.zeros_like(grays[start])
    mask[t:b, l:r] = 255
    pts = cv2.goodFeaturesToTrack(grays[start], 80, .003, max(3, .08*scale), mask=mask)
    if pts is None:
        return None
    points = origin = pts.reshape(-1, 2)
    win = 2*round(.2*scale)+1
    def step(src, dest, xy):
        q, ok, err = cv2.calcOpticalFlowPyrLK(grays[src], grays[dest], xy, None,
                                            winSize=(win, win), maxLevel=2)
        return q, (ok.ravel() > 0) & (err.ravel() < 20)
    for u, v in zip(times, times[1:]):
        new, keep = step(u, v, points)
        back, ok = step(v, u, new)
        keep &= ok & (np.linalg.norm(points-back, axis=1) < .04*scale)
        keep &= np.abs(new[:, 0]-points[:, 0]-(boxes[v].x-boxes[u].x)) < .45*scale
        keep &= np.abs(new[:, 1]-points[:, 1]) < .65*scale
        if upper:
            keep &= np.linalg.norm(new-arms[v].junction, axis=1) < 1.1*scale
        else:
            keep &= (np.abs(new[:, 0]-boxes[v].x) < .56*boxes[v].w)
            keep &= (np.abs(new[:, 1]-boxes[v].t-.5*boxes[v].h) < .28*boxes[v].h)
        if keep.sum() < 4:
            return None
        points, origin = new[keep], origin[keep]
    shift = (points-origin)/scale
    motion = np.median(shift, axis=0)
    valid = np.linalg.norm(shift-motion, axis=1) < .28
    if (valid.sum() < 4 or valid.mean() < .58 or
            abs(motion[0]-(last.x-first.x)/scale) > .45
            or abs(motion[0]-(rivals[end].x-rivals[start].x)/scale) < .77):
        return None
    for cloud, stamp in ((origin[valid], start), (points[valid], end)):
        if (np.ptp(cloud, axis=0).min() < .14*scale or
                cv2.contourArea(cv2.convexHull(cloud)) < .055*scale**2):
            return None
        if upper and np.sum(np.linalg.norm(cloud-arms[stamp].junction, axis=1) < .5*scale) < 2:
            return None
    return dict(start=start, end=end, points=int(valid.sum()), dx=round(float(motion[0]), 3))


def _confirm(images, prior, times, bodies, route, scale, origin, seed):
    left, top = origin
    emerging, front = bodies
    boxes, rivals = ({t: p.box.shift(-left, -top) for t, p in trace.items()} for trace in bodies)
    h, w = next(iter(images.values())).shape[:2]
    if any(min(b.l, b.t, w-b.r, h-b.b) < 0 for b in boxes.values()):
        return None
    balls = {t: Ball(t, b.x-left, b.y-top, b.d, b.conf)
             for t, b in route.items() if t in times[:6]}
    end = times[2]
    b = balls[end]
    ref = reach._reference([images[t] for t in prior])
    quality = reach._stationary(images, ref, (b.x, b.y+scale), scale)
    if not quality:
        return None
    arms = _contact(images, ref, balls, scale)
    if not arms or not _sleeve(images, ref, boxes, arms, scale):
        return None
    grays = {t: cv2.cvtColor(images[t], cv2.COLOR_BGR2GRAY) for t in boxes}
    upper, lower = (_track(grays, boxes, rivals, arms, scale, upper=which) for which in (True, False))
    if not upper or not lower or upper["dx"]*lower["dx"] <= 0:
        return None
    # Return only the visible upper body. Never recycle the weak candidate's
    # full frame, its track ID, or its clothing for an anonymous identity.
    x, y = arms[end].junction
    box = boxes[end]
    l, r = max(box.l, x-.96*scale), min(box.r, x+.96*scale)
    if r-l < 1.4*scale:
        return None
    visible = Box(l, box.t, r, min(box.b, y+2.05*scale))
    release = dict(pts=end, box=visible.shift(left, top).rounded(), ball=seed.ball,
                   coupled=times[:3], departed=times[3:6], arrival=seed.arrival, method="separating_arm")
    proof = dict(scale=scale, seed=seed.pts, stability=quality, shoulder=upper, lower=lower,
                 gaps=[[t, round(a.gap, 3)] for t, a in arms.items()],
                 bodies=[dict(pts=t, emerging=emerging[t].box.rounded(), rival=front[t].box.rounded())
                         for t in boxes])
    return release, proof


def verify(tools, video, scenes, tracks, strict, reverse, event, z, guard, check):
    if not eligible(event, z) or not eligible(event, guard):
        return None
    seed, peer = z.choices[0], guard.choices[0]
    if ((seed.pts, seed.box, seed.arrival, seed.ball) != (peer.pts, peer.box, peer.arrival, peer.ball)
            or z.path != guard.path):
        return None
    base = video.base
    obs = {q.pts: q for q in scenes}
    ordered = list(obs)
    if seed.pts not in obs:
        return None
    i = ordered.index(seed.pts)
    if i < 1 or i+6 >= len(ordered):
        return None
    times = ordered[i-1:i+7]
    end = times[2]
    if not (.05 <= (end-times[0])*base <= .16 and .14 <= (times[-1]-end)*base <= .32):
        return None
    found = _route(obs, z, event, times[0], base)
    if not found:
        return None
    route, scale = found
    if any(t not in route for t in times):
        return None
    bodies = _emerging(tracks, strict, reverse, times[2:], seed, scale, obs)
    if not bodies:
        return None
    prior = [t for t in ordered if -.50 <= (t-end)*base <= .48]
    stamps = sorted(set(prior).union(route))
    # Check visual stability on both sides through arrival, even if the
    # ball covers the rim during the final local width estimate.
    if (not 19 <= len(prior) <= len(stamps) <= 46 or any((b-a)*base > .081 for a, b in zip(stamps, stamps[1:]))
            or np.max(np.ptp([obs[t].rim for t in prior], axis=0)) > .09*scale):
        return None
    center = route[end]
    left, top = (2*round((x-6*scale)/2) for x in (center.x, center.y))
    w, h = 12*scale, 18*scale
    if (min(left, top) < 0 or left+w > video.width or top+h > video.height
            or len(stamps)*w*h*3 > 45*1024**2):
        return None
    images = reach._sample(tools, video, stamps, (left, top, w, h), check)
    if images:
        return _confirm(images, prior, times, bodies, route, scale, (left, top), seed)
    return None
