"""Local source-pixel tests for the depth of an otherwise ambiguous basket.

These tests only supplement an independently measured transit and mesh response.
A missing edge, an ambiguous foreground or a truncated background is a refusal.
"""
from __future__ import annotations

from math import hypot
from statistics import median

import cv2
import numpy as np

from .occlusion import _color, _edge, _ridge, descent, projection


def rim_layers(image, reference, center, rim, ball):
    """A front lip preserved across a moving disk that hides the recessed rail."""
    x, y = center
    cx, cy, d = x+ball.x*rim, y+ball.y*rim, ball.d*rim
    b, g, r = _color(image)
    plane = projection(reference, center, rim)
    if plane is None:
        return None
    b0, g0, r0, yy, xx, dx, step, lip, _ = plane
    mid = abs(xx[0]-cx) < .15*rim
    if (not mid.any() or
            hypot(.15*rim, lip-cy) > .49*d or
            np.mean(_edge(g, r-b, step)[lip, mid] > 16) < .73):
        return None
    reach = round(.08*rim)
    diff = cv2.absdiff(image, reference).max(axis=2)
    above = diff[lip-reach:lip-2, mid]
    below = diff[lip+step+1:lip+2*reach, mid]
    flank = (abs(xx-cx) > .31*rim) & (abs(dx) < .47) & (yy >= lip-1) & (yy <= lip+.21*rim)
    if (min(above.size, below.size) == 0 or above.mean() < 35 or below.mean() < 30 or
            not flank.any() or np.mean(diff[flank] > 22) > .25):
        return None
    k = round(.055*rim)
    shadow = _ridge(-g0, k, 0)
    back = ((yy-lip >= .08*rim) & (yy-lip < .19*rim) & (abs(dx) < .29) &
            (r0-b0 > 38) & (r0-g0 > 31) & (shadow > 10) & (abs(xx-cx) < .16*rim) &
            ((xx-cx)**2+(yy-cy)**2 < (.49*d)**2))
    if back.sum() < .005*rim*rim or back.any(axis=0).sum() < .16*rim:
        return None
    hidden = (_ridge(-g, k, 0) < .43*shadow) & (r-b < .65*(r0-b0))
    if np.mean(hidden[back]) < .76 or np.median(diff[back]) < 25:
        return None
    return dict(front=lip, rear=int(back.sum()), hidden=int(np.sum(back & hidden)),
                flank=round(float(np.mean(diff[flank] > 22)), 4))


def threads(series, reference, center, rim, transit, base):
    """Require strands across a changing foreground, then lifting and settling below."""
    x, y = center
    t = transit.contact
    yy, xx = np.indices(reference.shape[:2])
    dx, dy = (xx-x)/rim, (yy-y)/rim
    near = (abs(dx-t.x) < .25) & (dy >= -.035) & (dy < .41)
    lower = (abs(dx) < .72) & (dy > .35) & (dy < 1.23)
    step = round(.062*rim)
    baseline = _ridge(reference[:, :, 1].astype(np.float32), step, 1) >= 14

    def edge(image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        b, g, r = _color(image)
        net = ((gray >= 91) & (.72*(r-b)+.28*(r-g) < 7) & (abs(g-r) < 23) & lower &
               (gray-cv2.GaussianBlur(gray, (0, 0), rim*.034) > 4))
        if net.sum() < .019*rim*rim:
            return None
        return float(np.percentile(dy[net], 94))

    height = edge(reference)
    if height is None or not .50 <= height < 1.12:
        return None
    strands, raised, settled = [], [], []
    for pts, frame in series.items():
        if not -.025 <= (pts-t.pts)*base or (pts-transit.exit[-1].pts)*base > .29:
            continue
        if (pts-t.pts)*base <= .080:
            diff = cv2.absdiff(frame, reference).max(axis=2)
            moving = (diff > 13) & (np.roll(diff, step, 1) > 13) & (np.roll(diff, -step, 1) > 13)
            ridges = _ridge(frame[:, :, 1].astype(np.float32), step, 1)
            kept = near & baseline & moving & (ridges >= 8)
            if (kept.sum() >= .003*rim*rim and kept.any(axis=1).sum() >= rim*.10
                    and np.ptp(np.nonzero(kept)[1]) >= rim*.18
                    and kept.sum() > np.sum(near & baseline & moving & (ridges <= 2))):
                strands.append([pts, int(kept.sum())])
        now = edge(frame)
        if now is None:
            continue
        if t.pts < pts <= transit.exit[1].pts and now < height-.068:
            raised.append([pts, round(now, 4)])
        if pts > transit.exit[1].pts and abs(height-now) < .044:
            settled.append([pts, round(now, 4)])
    if (len(strands) < 2 or len(raised) < 2 or len(settled) < 2 or
            not any(0 < (b[0]-a[0])*base <= .044 for a, b in zip(strands, strands[1:])) or
            strands[0][0] >= raised[-1][0] or settled[0][0] <= raised[-1][0]):
        return None
    return dict(strands=strands, height=round(height, 4), rise=raised, settled=settled[:2])


def _heat(image, reference):
    def tone(pic):
        b, g, r = _color(pic)
        return .72*(r-b)+.28*(r-g)
    field = tone(image)
    change = cv2.absdiff(image, reference).max(axis=2).astype(np.float32)
    return np.clip(np.minimum(field-1., field-tone(reference)-3.)/20, 0, 1)*np.clip((change-3)/16, 0, 1)


def disk(image, reference, center, rim, diameter):
    """Blind search of the entire outlet region. Never consult the predicted exit centre."""
    x, y = center
    heat = _heat(image, reference)
    rr, cc = np.indices(heat.shape)
    reach = round(diameter*.9)
    u, v = np.indices((2*reach+1,)*2)
    radii = np.hypot(u-reach, v-reach)/diameter

    def overlap(mask):
        kernel = mask.astype(np.float32)
        return cv2.filter2D(heat, -1, kernel/kernel.sum(), borderType=cv2.BORDER_CONSTANT)

    shell = overlap((radii > .57) & (radii < .79))
    response = overlap(radii < .42)-1.15*shell
    response[(abs(cc-x) > 1.37*rim) | (rr-y < .44*rim) | (rr-y > 2.32*rim)] = -1
    _, best, _, (j, i) = cv2.minMaxLoc(response)
    if best < .27:
        return None
    radial = np.hypot(rr-i, cc-j)/diameter
    peaks = (response >= cv2.dilate(response, np.ones((7, 7), np.uint8))) & (radial > .47)
    _, runner, _, other = cv2.minMaxLoc(response, mask=peaks.astype(np.uint8))
    weights = (radial < .60)*heat
    spread = float(np.sqrt(np.sum(weights*radial**2)/(weights.sum()+1e-6)))
    veto = runner >= min(.19, best*.45) or not .22 <= spread <= .38 or shell[i, j] > .14
    return dict(x=j, y=i, best=round(best, 4), runner=[*other, round(runner, 4)],
                spread=round(spread, 4), veto=bool(veto))


def _through(trajectory, alternate, disks, center, rim, diameter, base, cadence):
    """Require one run of source frames to meet all distance and duration bounds."""
    x, y = center
    primary = {p.pts: p for p in trajectory}
    secondary = {p.pts: p for p in alternate}
    if (not primary or not secondary or not disks or not set(primary).issubset(disks)
            or any(a.pts >= b.pts for seq in (trajectory, alternate) for a, b in zip(seq, seq[1:]))):
        return None
    runs, gaps = [[]], []
    previous = None
    for stamp, measured in disks.items():
        if previous is not None and (not 0 < (stamp-previous)*base*1000 <= 46
                                     or (stamp-previous)*2 > cadence*3):
            return None
        previous = stamp
        p, q = primary.get(stamp), secondary.get(stamp)
        agreement = True
        for obs in (p, q):
            if obs is None or obs.conf < .14:
                agreement = False
                continue
            if obs.d <= 0:
                return None
            error = max(hypot(k["x"]-x-rim*obs.x, k["y"]-y-rim*obs.y) for k in measured)
            # A different disk centre outside the detected ball is a veto even
            # if a later segment is good. A poor fit is never a supporting point.
            if error > .5*obs.d*rim:
                return None
            if error > .20*obs.d*rim or not .70 <= diameter/(obs.d*rim) <= 1.40:
                agreement = False
        if (p and q and min(p.conf, q.conf) >= .14 and
                (not .70 <= q.d/p.d <= 1.40 or hypot(q.x-p.x, q.y-p.y) > .20*min(p.d, q.d))):
            return None
        if not agreement:
            if runs[-1]:
                runs.append([])
            gaps.append(stamp)
            continue
        runs[-1].append(p)
    complete = [part for part in runs if len(part) >= 3 and
                part[0].y <= 1.05 and part[-1].y >= 1.22 and
                part[-1].y-part[0].y >= .26 and (part[-1].pts-part[0].pts)*base*1000 >= 55]
    if len(complete) != 1:
        return None
    return [point.pts for point in complete[0]], gaps


def pixels(series, center, rim, tr, other, base, *, clipped=None):
    """Independently measure both layers, the strands and the leaving disk."""
    t = tr.contact
    x, y = center
    before = [(pts, im) for pts, im in series.items() if -.385 <= (pts-t.pts)*base <= -.185]
    after = [(pts, im) for pts, im in series.items() if .10 < (pts-tr.exit[-1].pts)*base <= .30]
    if min(len(before), len(after)) < 3 or t.pts not in series:
        return None
    refs = [np.median([im for _, im in segment], axis=0).astype(np.uint8) for segment in (before, after)]
    if cv2.absdiff(*refs).mean() > 8:
        return None
    course = None
    if clipped is None:
        layers = [rim_layers(series[t.pts], ref, center, rim, t) for ref in refs]
        if not all(layers) or abs(layers[0]["front"]-layers[1]["front"]) > 1:
            return None
    else:
        course = descent(series, refs, center, rim, tr, base, clipped)
        if not course:
            return None
        layers = course["layers"][0][1:]
    pull = threads(series, refs[0], center, rim, tr, base)
    if not pull:
        return None
    diameter = round(rim*median(p.d for p in tr.approach))
    if not .38 <= diameter/rim <= .69 or diameter < 23:
        return None
    # Measure every position before consulting any exit coordinates. Require
    # one continuous, unbranched path from the net into free space.
    detections = {}
    for pts, im in series.items():
        if not tr.exit[0].pts <= pts <= tr.exit[-1].pts:
            continue
        pair = [disk(im, ref, center, rim, diameter) for ref in refs]
        if not all(pair) or any(o["veto"] for o in pair):
            return None
        a, b = pair
        if hypot(a["x"]-b["x"], a["y"]-b["y"]) > .13*diameter:
            return None
        if detections:
            prev, left = next(reversed(detections.items()))
            if (not 0 < (pts-prev)*base*1000 <= 46 or
                    any(abs(q["x"]-p["x"]) > .19*rim or not 0 < q["y"]-p["y"] < .43*rim
                        for p, q in zip(left, pair))):
                return None
        detections[pts] = pair
    cadence = median(b-a for a, b in zip(series, list(series)[1:]))
    check = _through(tr.exit, other.exit, detections, center, rim, diameter, base, cadence)
    if not check:
        return None
    matches, gaps = check
    proof = dict(rim=list(center)+[rim], refs=[[s[0][0], s[-1][0]] for s in (before, after)],
                 layers=layers, net=pull, diameter=diameter, matches=matches, gaps=gaps,
                 disks=[[stamp, *pair] for stamp, pair in detections.items()])
    if course:
        proof["occlusion"] = course
    return proof
