"""An independent check of a high, one-handed finish above a crossing defender.

An earlier full-body track can include two people. It only nominates a small
window here. The supporting arm, the opening gap, both separated upper bodies
and their trajectories must be observable without assigning that track ID.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil, hypot
from statistics import median

import cv2
import numpy as np

from .depth import _heat
from .events import Ball
from .media import frames
from .vision import Box, is_repeat


@dataclass(frozen=True)
class Arm:
    gap: float
    extent: float
    width: float
    wrist: tuple[float, float]
    junction: tuple[float, float]
    uncertainty: float = 0.


def _trace(mask, ball, scale):
    """Follow the only narrow moving column from the lower cap to the upper body."""
    x, y, d = ball.x, ball.y, ball.d
    first, last = round(y+.45*d), round(y+3.7*scale)
    left, right = round(x-2*scale), round(x+2*scale)
    if not (0 <= left < right <= mask.shape[1] and 0 <= first < last <= mask.shape[0]):
        return None
    small = max(2, ceil(.07*scale))
    region = mask[first:last, left:right]
    # Fragments of a separated ball or backboard highlights are not an arm.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(region, 8)
    ok = (stats[:, 1]+stats[:, 3] >= 2.45*scale) & (stats[:, 4] > .35*scale**2)
    ok[0] = False
    region = ok[labels]
    edges = np.diff(np.pad(region.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    prev, sections = None, []
    for j, row in enumerate(edges, first):
        cuts = np.flatnonzero(row) + left
        parts = [(int(a), int(b)) for a, b in zip(cuts[::2], cuts[1::2]) if b-a >= small]
        if prev is None:
            options = [(u, v) for u, v in parts if abs((u+v)/2-x) < .55*scale]
            if not options:
                continue
            if len(options) != 1 or j > y+1.85*scale:
                return None
        else:
            u, v = prev
            options = [(a, b) for a, b in parts if min(v, b) > max(u, a)]
            if not options:
                break
        u, v = prev = max(options, key=lambda z: z[1]-z[0])
        sections.append((j, u, v))
    wide = next((i for i, (_, a, b) in enumerate(sections) if b-a > .71*scale), None)
    if wide is None or not .88*scale <= wide <= 2.35*scale or len(sections)-wide < .48*scale:
        return None
    if sections[0][0]-y <= .5*d and len(sections)-wide < scale:
        return None
    rows = sections[:wide]
    mids = [(a+b)/2 for _, a, b in rows]
    width = median(b-a for _, a, b in rows)/scale
    if not .15 <= width <= .52 or max(mids)-min(mids) > .78*scale:
        return None
    junction = (median(mids[-small:]), float(sections[wide][0]))
    if sections[0][0]-y <= .5*d:
        ax, ay = map(round, junction)
        half = round(.8*scale)
        bridge = mask[ay:ay+scale, ax-half:ax+half]
        if bridge.shape[0] != scale or bridge.sum(axis=1).min() < .35*scale:
            return None
    wrist = (mids[round(.16*scale)], float(sections[0][0]))
    return Arm((sections[0][0]-y)/d, wide/scale, width, wrist, junction)


def _support(image, background, ball, scale):
    # Two photometric cutoffs must tell the same story. A static rail or
    # hoop edge cannot furnish the missing part of the arm.
    delta = cv2.absdiff(image, background).max(axis=2)
    size = max(1, round(.035*scale))*2+1
    kernel = np.ones((size, size), np.uint8)
    traces = []
    for threshold in (24, 36):
        mask = cv2.morphologyEx((delta > threshold).astype(np.uint8), cv2.MORPH_CLOSE, kernel)
        arm = _trace(mask, ball, scale)
        if arm is None:
            return None
        traces.append(arm)
    a, b = traces
    uncertainty = hypot(a.junction[0]-b.junction[0], a.junction[1]-b.junction[1])/scale
    if (abs(a.gap-b.gap) > .15 or uncertainty > .60
            or np.linalg.norm(np.subtract(a.wrist, b.wrist)) > .23*scale):
        return None
    return Arm((a.gap+b.gap)/2, a.extent, a.width, a.wrist, a.junction, uncertainty)


def _disk(image, background, ball):
    x, y, d = round(ball.x), round(ball.y), ball.d
    r = round(.9*d)
    if min(x, y, image.shape[1]-1-x, image.shape[0]-1-y) < r:
        return False
    view = np.s_[y-r:y+r+1, x-r:x+r+1]
    heat = _heat(image[view], background[view])
    yy, xx = np.indices(heat.shape)
    rho = np.hypot(yy-r, xx-r)/d
    return (heat[rho < .33].mean() >= .74 and heat[(rho >= .33) & (rho < .52)].mean() >= .38
            and heat[(rho > .65) & (rho < .85) & (yy < r+.28*d)].mean() < .14)


def _stationary(images, ref, center, scale):
    """Stable, textured background on both sides; one board edge is insufficient."""
    x, y = center
    h, w = ref.shape[:2]
    baseline = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    worst = 1.
    for side in (-1, 1):
        a, b = sorted(round(x+side*scale*k) for k in (2.6, 5.))
        top, bottom = round(y-3.5*scale), round(y+1.15*scale)
        if min(top, a) < 4 or b+4 > w or bottom+4 > h:
            return None
        patch = baseline[top:bottom, a:b]
        if patch.std() < 10 or cv2.cornerMinEigenVal(patch, 5).max() < .0003:
            return None
        for im in images.values():
            search = cv2.cvtColor(im[top-3:bottom+3, a-3:b+3], cv2.COLOR_BGR2GRAY)
            corr = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
            if np.argmax(corr) != 24 or corr[3, 3] < .95:
                return None
            worst = min(worst, float(corr[3, 3]))
    return round(worst, 4)


@dataclass(frozen=True)
class Contact:
    held: tuple[int, ...]
    gap: tuple[int, ...]
    arms: dict[int, Arm]
    stability: float


def _lift(images, ref, balls, seed, base, scale):
    # Account for every exposure, including those with a missing detection.
    # One fractional contact between an attached and a detached hand is allowed.
    stamps = [t for t in images if -.24 <= (t-seed)*base <= .46]
    arms = {}
    for t in stamps:
        b = balls.get(t)
        if (b and b.conf >= .28 and .75*scale <= b.d <= 1.27*scale
                and _disk(images[t], ref, b)):
            a = _support(images[t], ref, b, scale)
            if a:
                arms[t] = a
    options = []
    for j, t in enumerate(stamps):
        if not .09 <= (t-seed)*base <= .33 or t not in arms or arms[t].gap > .5:
            continue
        i = j
        while i and stamps[i-1] in arms and arms[stamps[i-1]].gap <= .50:
            i -= 1
        held, after = stamps[i:j+1], stamps[j+1:j+5]
        if (len(held) < 10 or t == held[0] or seed not in held or (t-held[0])*base < .30
                or len(after) < 3 or any(k not in arms for k in after[:3])):
            continue
        if arms[after[0]].gap < .68:
            if len(after) != 4 or after[-1] not in arms or arms[after[0]].gap <= .5:
                continue
            gap = after[1:]
        else:
            gap = after[:3]
            after = gap
        chain = held+after
        if any((b-a)*base > .081 for a, b in zip(chain, chain[1:])):
            continue
        if (arms[gap[0]].gap < .68 or arms[gap[-1]].gap < 1.18 or
                any(arms[b].gap-arms[a].gap < .14 for a, b in zip(gap, gap[1:]))):
            continue
        if (any(arms[k].uncertainty > .23 for k in held[-4:]+after) or
                max(arms[k].width for k in chain)-min(arms[k].width for k in chain) > .20):
            continue
        def offset(a, b):
            return hypot(a[0]-b[0], a[1]-b[1])/scale
        if (any(offset(arms[a].junction, arms[b].junction) > .90 or
                offset(arms[a].wrist, arms[b].wrist) > .71
                for a, b in zip(chain, chain[1:])) or
                any(balls[b].y >= balls[a].y or
                    abs(balls[b].x-balls[a].x) > .52*scale for a, b in zip(held, held[1:]))):
            continue
        if (balls[held[0]].y-balls[t].y < 2.55*scale or
                arms[held[0]].junction[1]-arms[t].junction[1] < 2*scale or
                balls[t].y-balls[gap[-1]].y < .48*scale or
                arms[gap[-1]].wrist[1] <= arms[t].wrist[1]+.20*scale):
            continue
        quality = _stationary(images, ref, (balls[t].x, balls[seed].y), scale)
        if quality:
            options.append(Contact(tuple(held), tuple(gap), {k: arms[k] for k in chain}, quality))
    return options[0] if len(options) == 1 else None


def _distinct(model, image, box, junction, scale, narrow=False):
    # Limit this separate detection to the visible upper bodies. An arm is
    # not enough if the upper body is only seen inside the original merged box.
    x, y = junction
    left, top, right, bottom = box
    if min(left, top) < 0 or right > image.shape[1] or bottom > image.shape[0]:
        return None
    boxes = [q for q in model.persons(image, box) if q.conf >= .37 and abs(q.x-x) < 2.6*scale]
    elevated = [q for q in boxes if q.conf >= .55 and q.l < x < q.r and
                q.t-.38*scale <= y <= q.t+.24*q.h and 1.15*scale < q.w < 5.6*scale]
    if len(elevated) != 1 or len(boxes) > 2:
        return None
    top = elevated[0]
    if any(q is not top and q.t < y+1.05*scale for q in boxes):
        return None
    if narrow:
        return top
    rivals = [q for q in boxes if q is not top and q.conf >= .48 and
              1.24*scale < q.t-top.t < 3.5*scale and q.h > 1.35*scale]
    if len(rivals) != 1:
        return None
    return top, rivals[0]



def _connected(image, ref, junction, upper, lower, scale):
    """Intersect the arm with measured shoulder pixels above the lower player."""
    x, y = map(round, junction)
    step = max(2, round(.1*scale))
    left = round(max(x-1.1*scale, upper.l))
    right = round(min(x+1.1*scale, upper.r))
    bottom = round(min(lower.t-.12*scale, upper.b))
    top = max(upper.t, y-.25*scale)
    if (not 0 <= left < x < right <= image.shape[1] or
            not 0 <= y-step < bottom <= image.shape[0] or
            right-left < 1.2*scale or bottom-max(top, y) < scale):
        return None
    region = np.s_[y-step:bottom, left:right]
    delta = cv2.absdiff(image[region], ref[region]).max(axis=2)
    kernel = np.ones((3, 3), np.uint8)
    for threshold in (24, 36):
        fg = cv2.morphologyEx((delta > threshold).astype(np.uint8), cv2.MORPH_CLOSE, kernel)
        _, labels = cv2.connectedComponents(fg)
        label = labels[step-1, x-left]
        patch = labels[step:] == label
        if (not label or patch.sum(axis=1).min() < .4*scale or
                patch.mean() < .38 or patch[-2*step:].mean() < .45):
            return None
    return Box(left, top, right, bottom)


def _raised(model, images, ref, contact, balls, scale):
    t = contact.held[-1]
    x, y = balls[t].x, balls[t].y
    def crop(w, up, down):
        return (round(x-w*scale), round(y-up*scale), round(x+w*scale), round(y+down*scale))

    upper, lower, visible = {}, {}, {}
    stamps = [k for k in contact.arms if k >= contact.held[-3]]
    for k in stamps:
        join = contact.arms[k].junction
        pair = _distinct(model, images[k], crop(5.5, 2., 6.5), join, scale)
        if pair is None:
            return None
        a, b = pair
        second = _distinct(model, images[k], crop(4., 1.75, 5.5), join, scale, True)
        if (second is None or a.iou(second) < .40 or abs(a.t-second.t) > .49*scale
                or abs(a.x-second.x) > .7*scale or b.t-join[1] < 1.21*scale):
            return None
        visible[k] = _connected(images[k], ref, join, a, b, scale)
        if not visible[k] or (k <= t and abs(a.t-join[1]) > .47*scale):
            return None
        upper[k], lower[k] = a, b
    if (lower[t].t-y < 3.45*scale or
            any(a[i].iou(a[j]) < .33 for a in (upper, lower) for i, j in zip(stamps, stamps[1:]))):
        return None
    return upper, lower, visible


def _torso(image, box):
    if min(box.l, box.t) < 0 or box.r > image.shape[1] or box.b > image.shape[0]:
        return None
    patch = image[round(box.t+.225*box.h):round(box.t+.395*box.h),
                  round(box.x-.22*box.w):round(box.x+.22*box.w)]
    # A broad light panel survives the opening. Numbers, trim and isolated
    # highlights can shift a single median but do not form such a panel.
    if min(patch.shape[:2]) < 14:
        return None
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)
    def inset(mask):
        binary = np.pad(mask.astype(np.uint8), 1)
        return cv2.distanceTransform(binary, cv2.DIST_L2, 5).max()/min(patch.shape[:2])
    neutral = np.max(np.abs(lab[:, :, 1:].astype(int)-128), axis=2) < 14
    light = inset((lab[:, :, 0] >= 145) & neutral)
    dark = inset(lab[:, :, 0] < 80)
    if light >= .17:
        panel = 1
    elif light < .10 and dark >= .17:
        panel = -1
    else:
        return None
    return float(np.median(lab[:, :, 0])), panel


def _flanks(images, people, balls, held, end, joint_x, scale, base):
    """Demand the reverse association as well. A crossing must not be an ID swap."""
    before, after = [], []
    for t, image in images.items():
        early = -.21 <= (t-held[0])*base < 0
        late = .23 <= (t-end)*base <= .41
        if not (early or late):
            continue
        bodies = [b for b in people[t] if b.conf >= .53 and 5.2*scale <= b.h <= 11*scale
                  and abs(b.x-joint_x) <= 2.70*scale]
        if len(bodies) != 2:
            continue
        person, rival = sorted(bodies, key=lambda b: abs(b.x-joint_x))
        if (abs(person.x-joint_x) > .69*scale or abs(rival.x-joint_x) < 1.12*scale or
                abs(rival.b-person.b) > 1.60*scale or person.iou(rival) > .27):
            continue
        if early:
            near = [p for p in balls[t] if p.conf >= .2 and abs(p.x-person.x) <= .8*person.w
                    and -.18 <= (p.y-person.t)/person.h <= .48 and .72*scale <= p.d <= 1.38*scale]
            if (len(near) != 1 or abs(near[0].x-rival.x) < rival.w or
                    abs(near[0].x-person.x) > 1.82*scale):
                continue
        a, b = _torso(image, person), _torso(image, rival)
        if a is None or b is None:
            continue
        (before if early else after).append((t, person, rival, a, b))
    order = list(images)
    for side in (before, after):
        if len(side) < 3 or (side[-1][0]-side[0][0])*base < .08:
            return None
        if order.index(side[-1][0])-order.index(side[0][0])+1 != len(side):
            return None
        if any((b[0]-a[0])*base > .105 or min(a[1].iou(b[1]), a[2].iou(b[2])) < .45
               for a, b in zip(side, side[1:])):
            return None
    for t in order[order.index(before[0][0]):order.index(after[-1][0])+1]:
        if sum(b.conf >= .5 and b.h > 4*scale and abs(b.x-joint_x) < 2.7*scale
               for b in people[t]) > 2:
            return None
    if (held[0]-before[-1][0])*base > .085:
        return None
    # Clothing colour is a veto, never sufficient for establishing a match.
    sign = before[0][3][1]
    if any(p != sign or r != -sign or (u-v)*sign < 24
           for _, _, _, (u, p), (v, r) in before+after):
        return None
    a, b, c, d = [median(row[i][0] for row in rows) for rows in (before, after) for i in (3, 4)]
    if (max(abs(a-c), abs(b-d)) > 60 or min(abs(a-b), abs(c-d)) < 48):
        return None
    dx = before[0][2].x-joint_x
    if any((q.x-joint_x)*dx <= 0 for _, _, q, *_ in before) or any(
            (q.x-joint_x)*dx >= 0 for _, _, q, *_ in after):
        return None
    return before, after


def _one_ball(scenes, z, base):
    """Use only raw, unique measurements. Reject a competing local ball or a dropped frame."""
    seed = z.selected
    route = {}
    for b in z.path:
        if b.pts in route or b.pts not in scenes:
            return None
        scene = scenes[b.pts]
        x, y, size = scene.rim
        expected = (x+b.x*size, y+b.y*size)
        near = [p for p in scene.balls if hypot(p.x-expected[0], p.y-expected[1]) <= .05
                and abs(p.d-b.d*size) <= .05]
        if len(near) != 1 or near[0].conf < .23:
            return None
        route[b.pts] = near[0]
    if (len(route) < 14 or seed.pts not in route or seed.arrival not in route or
            list(route) != [k for k in scenes if seed.held[0] <= k <= seed.arrival]):
        return None
    scale = round(median(p.d for t, p in route.items() if abs(t-seed.pts)*base <= .27))
    if not 21 <= scale <= 48:
        return None
    for t, b in route.items():
        if not .7*scale <= b.d <= 1.32*scale or any(
                p is not b and p.conf >= .12 and .4*scale < p.d < 1.9*scale and
                hypot(p.x-b.x, p.y-b.y) < 5*scale for p in scenes[t].balls):
            return None
    return route, scale


def _flight(route, path, event, start, base, scale):
    """Check the whole new flight to the same physical entrance."""
    points = [p for t, p in route.items() if t >= start]
    if len(points) < 8 or not .27 <= (points[-1].pts-start)*base <= .72:
        return False
    ts = np.array([float((p.pts-start)*base) for p in points])
    xy = np.array([(p.x, p.y) for p in points])/scale
    vx, x = np.polyfit(ts, xy[:, 0], 1)
    a, vy, y = np.polyfit(ts, xy[:, 1], 2)
    errors = np.hypot(x+vx*ts-xy[:, 0], y+vy*ts+a*ts**2-xy[:, 1])
    if not (6 < a < 35 and vy < -3 and vy+2*a*ts[-1] > 2 and errors.max() < .25):
        return False
    # The independent near-rim pass has its own detections.
    primary = {b.pts: b for b in path if b.pts >= start}
    overlaps = [hypot(x-primary[t].x, y-primary[t].y)/primary[t].d
                for t, x, y, _, c in event["path"] if t in primary and c >= .25]
    return len(overlaps) >= 4 and max(overlaps) < .43


def _crossing(flanks, raised, scale, base):
    before, after = flanks
    _, lower, visible = raised
    start, finish = before[-1], after[0]
    lead, end = min(visible), max(visible)
    # The rival travels across and below. Neither of the two bodies can
    # switch heights or jump sideways to fill a break in the other.
    sign = 1 if start[2].x > start[1].x else -1
    line = [start[2], *lower.values(), finish[2]]
    if (max(q.t for q in line)-min(q.t for q in line) > .85*scale or
            any((q.x-p.x)*sign > .25*scale for p, q in zip(line, line[1:])) or
            sign*(lower[lead].x-lower[end].x) < scale):
        return False
    return (0 < (lead-start[0])*base <= .45 and 0 < (finish[0]-end)*base <= .22
            and all(abs(visible[t].x-row[1].x) <= .95*scale and
                    .9*scale < row[1].t-visible[t].t < 4*scale
                    for t, row in ((lead, start), (end, finish))))


def _flow(grays, anchors, scale):
    """Follow local texture over four exposures, with a round trip at each step."""
    win = 2*round(.2*scale)+1
    mask = np.zeros_like(grays[0])
    x, y = anchors[0]
    mask[round(y-.06*scale):round(y+1.62*scale), round(x-.94*scale):round(x+.94*scale)] = 255
    points = cv2.goodFeaturesToTrack(grays[0], 60, .003, max(3, .08*scale), mask=mask)
    if points is None:
        return None
    points = points.reshape(-1, 2)
    origin = points
    for prev, curr, (x, y) in zip(grays, grays[1:], anchors[1:]):
        def step(a, b, p):
            q, ok, error = cv2.calcOpticalFlowPyrLK(a, b, p, None, winSize=(win, win), maxLevel=2)
            return q, (ok.ravel() != 0) & (error.ravel() < 20)
        moved, ok = step(prev, curr, points)
        back, reverse = step(curr, prev, moved)
        ok &= reverse & (np.linalg.norm(points-back, axis=1) <= .035*scale)
        ok &= (np.abs(moved[:, 0]-x) < .9*scale) & (np.abs(moved[:, 1]-y-.46*scale) < .98*scale)
        if ok.sum() < 4:
            return None
        origin, points = origin[ok], moved[ok]
    shift = (points-origin)/scale
    motion = np.median(shift, axis=0)
    stable = np.linalg.norm(shift-motion, axis=1) <= .25
    if stable.sum() < 4 or stable.mean() < .73:
        return None
    # A single straight boundary can carry many tracked corners with no
    # independent texture on the upper body. Require spread in both axes.
    for pts in (origin[stable], points[stable]):
        extent = np.ptp(pts, axis=0)
        if (extent.min() < .15*scale or np.linalg.norm(extent) < .38*scale
                or cv2.contourArea(cv2.convexHull(pts)) < .06*scale**2):
            return None
    return motion


def _shoulder(images, contact, scale):
    """Reject a lifted arm moving independently of a stationary or crossing shoulder."""
    gray, anchors, colours = [], [], []
    for k, arm in contact.arms.items():
        gray.append(cv2.cvtColor(images[k], cv2.COLOR_BGR2GRAY))
        anchors.append(arm.junction)
        line = np.linspace(arm.wrist, arm.junction, 9)[1:-1].round().astype(int)
        strip = np.array([images[k][y-1:y+2, x-1:x+2] for x, y in line]).reshape(7, 9, 3)
        colours.append(np.median(cv2.cvtColor(strip, cv2.COLOR_BGR2LAB), axis=(0, 1)))
    if np.linalg.norm(np.diff(colours, axis=0), axis=1).max() >= 28:
        return False
    for i in range(len(anchors)-3):
        frames4, positions = gray[i:i+4], anchors[i:i+4]
        forward = _flow(frames4, positions, scale)
        reverse = _flow(frames4[::-1], positions[::-1], scale)
        target = np.subtract(positions[-1], positions[0])/scale
        if (forward is None or reverse is None or np.linalg.norm(forward+reverse) > .18 or
                np.linalg.norm(target-forward) > .85 or abs(forward[0]) > .42 or
                (i+3 < len(contact.held)-2 and forward[1] >= -.38)):
            return False
    return True


def _sample(tools, video, stamps, crop, check):
    """Every decoded non-copy must have a matching observation."""
    images, previous = {}, None
    for f in frames(tools, video, stamps[0], stamps[-1]+1, crop=crop):
        check()
        if previous is not None and is_repeat(previous, f.image):
            continue
        if f.pts not in stamps:
            return None
        previous = images[f.pts] = f.image
    return images if list(images) == stamps else None


def _reference(images):
    # Bound the median's working set separately from the decoded frames.
    output = np.empty_like(images[0])
    for y in range(0, len(output), 32):
        band = np.stack([p[y:y+32] for p in images])
        output[y:y+32] = np.median(band, axis=0, overwrite_input=True)
    return output


def _merged(people, contact, seed, scale):
    # A stable single full-height detection may hide two people. A second
    # independent claimant at this point invalidates that specific hypothesis.
    for k, arm in contact.arms.items():
        near = [b for b in people[k] if b.conf >= .42 and b.h >= 5.2*scale
                and abs(b.x-arm.junction[0]) < 2.8*scale]
        if len(near) != 1:
            if k >= seed or len(near) != 2:
                return False
            outer, inner = sorted(near, key=lambda b: -b.conf)
            if (outer.conf-inner.conf < .15 or inner.t < outer.t or inner.b > outer.b
                    or inner.l < outer.l-.2*scale or inner.r > outer.r+.2*scale):
                return False
    return True


def _confirm(model, images, obs, route, scale, z, event, base, origin):
    left, top = origin
    seed = z.selected.pts
    def local(b):
        return Ball(b.pts, b.x-left, b.y-top, b.d, b.conf)
    balls = {t: local(b) for t, b in route.items()}
    ref = _reference([im for t, im in images.items() if (t-seed)*base <= .65])
    contact = _lift(images, ref, balls, seed, base, scale)
    if not contact:
        return None
    end = contact.held[-1]
    if not _flight(route, z.path, event, end, base, scale):
        return None
    people = {t: [p.box.shift(-left, -top) for p in s.people] for t, s in obs.items()}
    if not _merged(people, contact, seed, scale):
        return None
    others = {t: [local(b) for b in s.balls] for t, s in obs.items()}
    flanks = _flanks(images, people, others, contact.held, end,
                     contact.arms[end].junction[0], scale, base)
    if not flanks or not _shoulder(images, contact, scale):
        return None
    raised = _raised(model, images, ref, contact, balls, scale)
    if not raised or not _crossing(flanks, raised, scale, base):
        return None
    upper, lower, visible = raised
    release = dict(pts=end, box=visible[end].shift(left, top).rounded(), ball=z.selected.ball,
                   coupled=list(contact.held), departed=list(contact.gap),
                   arrival=z.selected.arrival, method="elevated_arm")
    proof = dict(seed=seed, scale=scale, stability=contact.stability,
                 separated=[[r[0] for r in rows] for rows in flanks],
                 before=[dict(pts=t, box=person.shift(left, top).rounded(),
                              rival=rival.shift(left, top).rounded()) for t, person, rival, *_ in flanks[0]],
                 first_wrist=[round(float(v+off), 3) for v, off in
                              zip(contact.arms[contact.held[0]].wrist, (left, top))],
                 gaps=[[t, round(a.gap, 3)] for t, a in contact.arms.items()],
                 bodies=[dict(pts=t, high=b.shift(left, top).rounded(),
                              low=lower[t].shift(left, top).rounded()) for t, b in upper.items()])
    return release, proof


def eligible(event, z, guard, ownership):
    """Only challenge a single shared position that failed the split-body audit."""
    a, b = z.selected, guard.selected if guard else None
    return bool(a and b and event["result"] == "likely" and not event["conflicts"]
                and not any(event.get(k) for k in ("projection", "launch_probe", "shot_anchor"))
                and ownership.get("split") and not ownership.get("missing") and not ownership.get("hidden_owner")
                and len(z.choices) == len(guard.choices) == 1 and a.pts == b.pts and a.box == b.box
                and a.arrival == b.arrival and a.ball == b.ball
                and len(a.held) >= 3 and len(a.depart) >= 3 and a.score >= .65
                and all(q.diagnostics.get("arrivals") == 1 and not q.diagnostics.get("competing_ball")
                        for q in (z, guard)))


def verify(model, tools, video, scenes, z, event, check):
    base, seed = video.base, z.selected.pts
    obs = {s.pts: s for s in scenes if (s.pts-seed)*base >= -.5 and
           ((s.pts-seed)*base <= .65 or s.pts <= z.selected.arrival)}
    stamps = list(obs)
    if (not 20 <= len(obs) <= 50 or (z.selected.arrival-seed)*base > .95 or
            any(not 0 < (b-a)*base <= .081 for a, b in zip(stamps, stamps[1:]))):
        return None
    found = _one_ball(obs, z, base)
    if not found:
        return None
    route, scale = found
    # Check the entire local interval even in a long, nominally static epoch.
    if np.max(np.ptp([s.rim for s in obs.values()], axis=0)) > .09*scale:
        return None
    mid = min(route, key=lambda t: abs((t-seed)*base-.2))
    x, y = route[mid].x, route[seed].y
    left, top = 2*round((x-6*scale)/2), 2*round((y-4.6*scale)/2)
    w, h = 12*scale, 2*round(7.8*scale)
    if (min(left, top) < 0 or left+w > video.width or top+h > video.height
            or len(obs)*w*h*3 > 48*1024**2):
        return None
    images = _sample(tools, video, stamps, (left, top, w, h), check)
    if images:
        return _confirm(model, images, obs, route, scale, z, event, base, (left, top))
    return None


def apply(events, suggestions, base):
    """Keep every established release, conflict and group ahead of new suggestions."""
    if not suggestions:
        return
    previous = [(e["id"], r["pts"]) for e in events
                for r in [e["shooter"].get("release"), *e["shooter"].get("alternatives", [])] if r]
    for event in events:
        key = event["id"]
        if key not in suggestions or event["identity"].get("group") is not None:
            continue
        release, proof = suggestions[key]
        t = release["pts"]
        if (any(k != key and abs(t-u)*base <= .23 for k, u in previous) or
                any(k != key and abs(t-r["pts"])*base <= .23 for k, (r, _) in suggestions.items())):
            continue
        action = event["shooter"]
        required = {"separating_arm": "weak_departure",
                    "distant_sleeve": "missing_route", "guided_lift": "no_departure",
                    "arm_lift": "no_departure", "palm_lift": "no_departure",
                    "jump_sleeve": "no_departure", "wrist_sleeve": "no_departure",
                    "layup_arm": "no_departure"}.get(
                        release.get("method"), "competing_people")
        if action.get("release") or action.get("reason") != required:
            continue
        action.pop("review_pts", None)
        action.update(reason="suggested", release=release, reach=proof, appearance=[], references=[],
                      consistent_frames=0, has_consensus=False)
        event["identity"]["reason"] = "unclear_kit"
