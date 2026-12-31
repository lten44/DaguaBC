"""Conservative through-net evidence when a detector loses the ball behind the mesh.

This module reasons only in registered source pixels. It never calibrates a missing
sample aspect ratio, invents ball locations during an occlusion or identifies a player.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from fractions import Fraction
from math import hypot
from statistics import median

import cv2
import numpy as np

from .disk import staggered
from .events import Ball, paths
from .silhouette import patch


@dataclass(frozen=True)
class Transit:
    approach: tuple[Ball, ...]
    exit: tuple[Ball, ...]
    lateral: bool
    dwell: tuple[Ball, ...] = ()
    corroboration: tuple[Ball, ...] = ()
    lead_in: Ball | None = None

    @property
    def contact(self) -> Ball:
        return self.approach[-1]


def _approach(points: list[Ball], base: Fraction):
    for last in reversed(points):
        if abs(last.x) > .32 or not -.49 <= last.y <= .15:
            continue
        before = [p for p in points if 0 <= (last.pts-p.pts)*base <= .24]
        strong = [p for p in before if p.conf >= .23]
        if (len(strong) < 3 or min(p.y for p in strong) > -.35 or
                (last.pts-strong[-1].pts)*base > .065 or
                max(p.conf for p in strong) < .45 or
                max(p.y for p in before) > last.y+.12):
            continue
        low = min(before, key=lambda p: p.y)
        if last.y-low.y < .19 or (last.pts-low.pts)*base < .036:
            continue
        if any(q.y-p.y < -.09 for p, q in zip(before, before[1:]) if p.pts >= low.pts):
            continue
        if last.y < -.30 and abs(last.x) > .23:
            continue
        return tuple(before)
    return ()


def _exit(points: list[Ball], base: Fraction):
    for start in points:
        if not .56 <= start.y <= 1.19 or abs(start.x) > 1.20 or start.conf < .10:
            continue
        seen = [p for p in points if 0 <= (p.pts-start.pts)*base <= .24 and p.y <= 2.25]
        if (len(seen) < 3 or sum(p.conf >= .21 for p in seen) < 2 or
                max(p.conf for p in seen) < .36 or seen[-1].y < .93 or
                seen[-1].y-start.y < .18 or (seen[-1].pts-start.pts)*base < .035):
            continue
        if any(q.y-p.y < -.07 or (q.pts-p.pts)*base > .09 for p, q in zip(seen, seen[1:])):
            continue
        return tuple(seen)
    return ()


def _slowed(a, z, base, points=()):
    """Side-pull requires a measured central contact and sharp loss of speed."""
    u, v = a[-1], z[0]
    if abs(u.x) > .22 or abs(v.x) > 1.03 or (v.pts-u.pts)*base > .25:
        return False
    if abs(u.y) > .17:
        # A blurred rim must be bracketed by a short observed crossing through
        # its central opening. A diagonal extrapolated from distant points fails.
        if not -.25 <= u.y < -.17 or not any(
                0 < (p.pts-u.pts)*base <= .085 and p.pts < v.pts and
                .06 < p.y < .45 and p.conf >= .36 and abs(p.x) <= .49 and
                abs(u.x - u.y*(p.x-u.x)/(p.y-u.y)) <= .19 for p in points):
            return False
    before = [p for p in a if .05 <= (u.pts-p.pts)*base <= .15]
    after = [p for p in z if .05 <= (p.pts-v.pts)*base <= .15]
    if not before or not after:
        return False
    def speed(p, q):
        return hypot(q.x-p.x, q.y-p.y)/float((q.pts-p.pts)*base)
    return (speed(v, after[-1]) < .77*speed(before[0], u) and
            (u.x-before[0].x)*(v.x-u.x) > 0 and
            abs(v.x-u.x) <= .15+6.5*float((v.pts-u.pts)*base))


def _dwell(p: Ball, z, points, base: Fraction) -> tuple[Ball, ...]:
    """Measured near-horizontal stretch below the rim followed by renewed descent."""
    q = z[0]
    if abs(p.x) > .22 or not -.24 <= p.y <= .13 or not .20 <= (q.pts-p.pts)*base <= .46:
        return ()
    middle = [u for u in points if p.pts < u.pts < q.pts and u.conf >= .36]
    if len(middle) < 4:
        return ()
    a, b = middle[0], middle[-1]
    if (abs(a.x) > .52 or (a.pts-p.pts)*base > .12 or (b.pts-a.pts)*base < .12 or
            abs(q.x)-abs(a.x) < .23 or q.y-b.y > .22):
        return ()
    sign = 1 if q.x > 0 else -1
    if any(not .06 <= u.x*sign <= abs(q.x)+.05 or not .06 <= u.y < .59 for u in middle):
        return ()
    if any(v.y < u.y-.065 or (v.x-u.x)*sign < -.06 or (v.pts-u.pts)*base > .08
           for u, v in zip(middle, middle[1:]+[q])):
        return ()
    slow = (b.y-a.y)/float((b.pts-a.pts)*base)
    fall = (z[-1].y-q.y)/float((z[-1].pts-q.pts)*base)
    if slow > 2.3 or fall < max(2.8, 1.85*slow):
        return ()
    return tuple(middle)


def transits(rows: list[tuple[int, list[Ball]]], base: Fraction) -> list[Transit]:
    """Prefer abstention to pairing an entry with a different exiting ball."""
    reliable = [(t, [p for p in ps if .24 <= p.d <= .79 and abs(p.x) <= 2.6]) for t, ps in rows]
    tracks = paths(reliable, base, gap=.097)
    incoming = [(s, a) for s in tracks if (a := _approach(s.points, base))]
    outgoing = [(s, z) for s in tracks if (z := _exit(s.points, base))]
    pairs = []
    for left, a in incoming:
        p = a[-1]
        for right, z in outgoing:
            q = z[0]
            dt = float((q.pts-p.pts)*base)
            if not .018 < dt < .64 or not .6 < median(x.d for x in z)/median(x.d for x in a) < 1.53:
                continue
            if abs(q.x-p.x) > .19+7.0*dt or q.y-p.y > .28+16*dt:
                continue
            lateral = abs(q.x) > .51
            dwell = _dwell(p, z, right.points, base) if lateral else ()
            if lateral and not dwell and not _slowed(a, z, base, right.points):
                continue
            if any(a[0].pts <= t <= z[-1].pts for t in left.conflicts + right.conflicts):
                continue
            # Reject observed rebounds, rival balls and a second passage in the unobserved gap.
            middle = [b for t, balls in reliable if p.pts < t < q.pts for b in balls
                      if b.conf > .24 and abs(b.x) < 1.12]
            if any(b.y < p.y-.16 or b.y > q.y+.19 or
                   (abs(b.x) > max(.54, abs(q.x)+.15)) for b in middle):
                continue
            if any(len([b for b in balls if abs(b.x) < 1.3 and -.9 < b.y < 1.5 and b.conf >= .25]) > 1
                   for t, balls in reliable if a[0].pts <= t <= z[-1].pts):
                continue
            if any(other is not left and other is not right and
                   sum(p.pts <= b.pts <= q.pts and abs(b.x) <= .86 and b.conf >= .38
                       for b in other.points) >= 2 for other in tracks):
                continue
            pairs.append(Transit(a, z, lateral, dwell))
    return [p for p in pairs if all(p is other or
            (p.approach != other.approach and p.exit != other.exit) for other in pairs)]


def paired_transits(rows, alternate, base: Fraction, *, handover=None) -> list[Transit]:
    """Recover a rolling ball that broke a velocity predictor at the rim.

    Scales share a model and pixels. Agreement can certify continuity, never a
    goal by itself. A second ball on either scale vetoes the entire stretch.
    """
    def near(points):
        return [p for p in points if .20 <= p.d <= .86 and abs(p.x) <= 1.65
                and -2.12 <= p.y <= 2.15 and p.conf >= .14]

    primary = dict(rows)
    second = dict(alternate)
    preceding = {}
    unmatched = None
    chunks = []
    current = []
    ticks = sorted(primary.keys() | second.keys())
    for t in ticks:
        left, right = near(primary.get(t, ())), near(second.get(t, ()))
        if handover and not left and right == [handover.single]:
            # This remains one measured point. It is never counted again as
            # scale agreement and the source observation tables are untouched.
            left, right = right, []
        if not left and not right:
            continue
        conflict = (len(left) > 1 or len(right) > 1 or
                    (left and right and hypot(left[0].x-right[0].x, left[0].y-right[0].y) > .15))
        if conflict or (current and (t-current[-1][0].pts)*base > .078):
            chunks.append(current)
            current = []
        if not left and right:
            # A second-scale-only observation inside a gap must not silently
            # connect two unrelated runs of primary detections.
            chunks.append(current)
            current = []
            unmatched = right[0] if len(right) == 1 else None
        if conflict or not left:
            if left:
                unmatched = None
            continue
        p = left[0]
        if unmatched:
            preceding[t] = unmatched
            unmatched = None
        if current:
            q = current[-1][0]
            dt = float((t-q.pts)*base)
            if (p.y < q.y-.065 or hypot(p.x-q.x, p.y-q.y) > .095+13.3*dt
                    or not .71 < p.d/q.d < 1.42):
                chunks.append(current)
                current = []
        current.append((p, right[0] if right else None))
    chunks.append(current)
    result = []
    for chunk in chunks:
        points = [p for p, _ in chunk]
        center = [p for p in points if abs(p.x) <= .22 and -.13 <= p.y <= .11 and p.conf >= .30]
        if len(center) < 2:
            continue
        p = min(center, key=lambda b: (abs(b.y), abs(b.x)))
        a = [u for u in points if 0 <= (p.pts-u.pts)*base <= .36]
        z = _exit([u for u in points if u.pts > p.pts], base)
        if len(a) < 5 or min(u.y for u in a) > -.39 or len(z) < 4:
            continue
        if not .70 < median(u.d for u in z)/median(u.d for u in a) < 1.42:
            continue
        q = z[0]
        middle = [u for u in points if p.pts < u.pts < q.pts]
        if (len(middle) < 3 or abs(q.x) > .73 or q.y > .76 or
                not .105 <= (q.pts-p.pts)*base <= .38 or
                any(abs(u.x) > .68 or u.y < p.y-.065 for u in middle) or
                not any(.08 < u.y < .38 and abs(u.x) < .46 for u in middle)):
            continue
        fall = (z[-1].y-q.y)/float((z[-1].pts-q.pts)*base)
        through = (q.y-p.y)/float((q.pts-p.pts)*base)
        if fall < max(3., 1.30*through):
            continue
        verified = tuple(v for u, v in chunk if v and a[0].pts <= u.pts <= z[-1].pts
                         and v.conf >= .18 and u.conf >= .23 and .70 < v.d/u.d < 1.42)
        times = {v.pts for v in verified}
        # Erasing a disputed observation must not turn an adjacent single-
        # scale sample and an empty tick into stronger evidence.
        seen = {b.pts for b in points}
        if any(p.pts <= t < u <= q.pts and (t not in seen or u not in seen)
               and t not in times and u not in times for t, u in zip(ticks, ticks[1:])):
            continue
        if (len(times) < .70*(len(a)+len(middle)+len(z)) or
                not any(u.pts in times for u in center) or
                any(sum(u.pts in times for u in part) < 3 for part in (a, middle, z))):
            continue
        lead = preceding.get(a[0].pts)
        if lead and not _approach_extension(lead, a, times, base):
            lead = None
        result.append(Transit(tuple(a), z, abs(q.x) > .51, tuple(middle), verified, lead))
    return result


def _approach_extension(earlier, entry, confirmed, base):
    """Only an immediately preceding, observed point above the rim can support a seed."""
    a, b = entry[0], entry[2]
    if (earlier.conf < .5 or not earlier.y < a.y < -.75 or
            not 0 < (a.pts-earlier.pts)*base <= .052 or
            any(p.pts not in confirmed for p in entry[:3]) or not .8 < earlier.d/a.d < 1.25):
        return False
    k = (a.pts-earlier.pts)/(b.pts-a.pts)
    return hypot(earlier.x-a.x+k*(b.x-a.x), earlier.y-a.y+k*(b.y-a.y)) < .13


def _register(gray: np.ndarray, ref: np.ndarray):
    """Measure rim-local translation outside the net and ball aperture, at most 6/48 rim widths."""
    if gray.shape != (152, 144) or ref.shape != gray.shape:
        return None
    shifts = []
    for x in (9, 104):
        cut = ref[28:112, x:x+31]
        if cut.std() < 5:
            continue
        score = cv2.matchTemplate(gray[22:118, x-6:x+37], cut, cv2.TM_CCOEFF_NORMED)
        _, quality, _, (u, v) = cv2.minMaxLoc(score)
        if quality > .83:
            shifts.append((quality, u-6, v-6))
    if not shifts:
        return None
    if len(shifts) > 1 and hypot(shifts[0][1]-shifts[1][1], shifts[0][2]-shifts[1][2]) > 2.3:
        return None
    _, dx, dy = max(shifts)
    return gray[10+dy:142+dy, 7+dx:137+dx].astype(np.float32)


def _renewed_motion(past, exposed, base):
    """A pre-swinging net must exhibit new motion after the ball clears it."""
    def changes(rows):
        for (t, u), (s, v) in zip(rows, rows[1:]):
            dt = float((s-t)*base)
            if not .013 <= dt <= .06:
                continue
            residual = v-u
            value = float(np.mean(np.abs(residual-np.median(residual))))
            yield t, s, value, dt

    before = list(changes(past))
    if len(before) < 5:
        return None
    cadence = median(row[3] for row in before)
    baseline = median(row[2] for row in before)
    if baseline < 2.:
        return None
    threshold = max(7., 1.55*baseline, max(row[2] for row in before))
    run = []
    for t, s, strength, dt in changes(exposed):
        if run and t != run[-1][1]:
            run.clear()
        if strength > threshold and abs(dt-cadence) <= .15*cadence:
            run.append([t, s, round(strength, 2)])
            if len(run) >= 3 and (s-run[0][0])*base >= .075:
                return dict(previous=round(baseline, 2), after=run)
        else:
            run.clear()
    return None


def _novel_states(past, exposed):
    """Reject a mesh that merely revisits its pre-contact oscillation."""
    def distance(a, b):
        delta = a-b
        return float(np.mean(np.abs(delta-np.median(delta))))
    old = [im[67:92, 51:79] for im in past]
    before = [min(distance(a, b) for b in old if b is not a) for a in old]
    limit = max(3.5, 1.25*float(np.percentile(before, 75)))
    after = [(t, min(distance(a, b) for b in old)) for t, a in exposed]
    novel = [[t, round(d, 2)] for t, d in after if d > limit]
    if len(novel) < 2:
        return None
    return dict(limit=round(limit, 2), observed=novel)


def response(series, transit: Transit, base: Fraction, observed=None) -> dict | None:
    """A disturbed mesh must outlast the imaged ball. Never promote motion alone."""
    arrival = transit.contact.pts
    exit_start, exit_end = transit.exit[0].pts, transit.exit[-1].pts
    lead = [(t, data) for t, data in series if -.52 <= (t-arrival)*base <= -.155]
    if len(lead) < 3 or (lead[-1][0]-lead[0][0])*base < .08:
        return None
    reference = lead[len(lead)//2][1]
    if transit.corroboration:
        # A ball can hide one shoulder of the board on the middle reference
        # frame. With a continuous route, try a robust temporal reference.
        reference = np.median([data for _, data in lead], axis=0).astype(np.uint8)
    aligned = [(t, crop) for t, gray in series
               if -.52 <= (t-arrival)*base and (t-exit_end)*base <= .18
               and (crop := _register(gray, reference)) is not None]
    past = [image for t, image in aligned if (t-arrival)*base <= -.155]
    if len(past) < 3:
        return None
    background = np.median(past, axis=0)
    mesh = background[67:92, 51:79]
    if mesh.std() < 5:
        return None

    def measure(data, balls=()):
        diff = data-background
        d = np.abs(diff - np.median(diff))
        # Controls have the exact same shape and vertical position as the net region.
        n = float(np.mean(d[67:92, 51:79]))
        controls = []
        for k in (10, 92):
            side = d[67:92, k:k+28]
            # A measured ball can cover a side control during a lateral exit.
            # Remove only that footprint, requiring most of the control to remain.
            if balls:
                yy, xx = np.ogrid[77:102, k+7:k+35]
                valid = np.ones(side.shape, dtype=bool)
                for p in balls:
                    if p.conf >= .22 and .24 <= p.d <= .79:
                        valid &= ((xx-72-48*p.x)**2 + (yy-64-48*p.y)**2 > (32*p.d+1)**2)
                if valid.mean() < .55:
                    return n, 255.
                side = side[valid]
            controls.append(float(side.mean()))
        control = max(controls)
        return n, control
    noise = median(measure(data)[0] for data in past)
    changed, free, exposed, pulse, clear_pulse = [], [], [], [], []
    for t, data in aligned:
        if (t-arrival)*base < -.06 or (t-exit_end)*base > .15:
            continue
        balls = observed.get(t, ()) if observed else ()
        delta, sides = measure(data, balls)
        clear = [p for p in transit.exit if p.pts <= t and (t-p.pts)*base <= .145 and
                 (p.y-.56*p.d > .82 or abs(p.x)-.56*p.d > .36)]
        if transit.corroboration and any(p.conf >= .14 and abs(p.x)-.56*p.d <= .36 and
                                        -.05 <= p.y <= .82+.56*p.d for p in balls):
            clear = []
        if clear and sides < max(6., 1.6*noise):
            exposed.append((t, data[67:92, 51:79]))
        if transit.corroboration and delta >= max(7., 1.65*noise, sides*1.8+1.8):
            pulse.append([t, round(delta, 2), round(sides, 2)])
            if clear:
                clear_pulse.append(pulse[-1])
        if delta < max(5.5, 2.4*noise, sides*1.6+1.8):
            continue
        observation = [t, round(delta, 2), round(sides, 2)]
        changed.append(observation)
        # A ball well below or to the side, observed moving away, must precede
        # at least two independent images with the net still displaced.
        if clear:
            free.append(observation)
    renewed = None
    if (transit.corroboration and transit.lateral and len(free) < 2 and
            len(clear_pulse) >= 2 and len(pulse) >= 4):
        earlier = [(t, data[67:92, 51:79]) for t, data in aligned if (t-arrival)*base <= -.155]
        renewed = _renewed_motion(earlier, exposed, base)
        if renewed:
            changed, free = pulse, clear_pulse
    if (len(changed) < 3 or len(free) < 2 or (free[-1][0]-free[0][0])*base < .019 or
            (changed[-1][0]-changed[0][0])*base < .065 or
            not any(-.06 <= (t-arrival)*base <= .25 and (t-exit_start)*base <= .08
                    for t, _, _ in changed)):
        return None
    if not transit.lateral and max(n for _, n, _ in changed) < 12:
        return None
    # A static obstruction has persistent contrast to the pre-impact image
    # but no subsequent deformation or relaxation of the uncovered mesh.
    if len(exposed) < 2 or (exposed[-1][0]-exposed[0][0])*base < .03:
        return None
    novelty = None
    if transit.corroboration:
        # A second undetected ball sweeping past the front of the net can
        # briefly mask it even after the measured ball has cleared the side.
        # Demand both a late displacement and subsequent motion of the mesh.
        if (free[-1][0]-free[0][0])*base < .11:
            return None
        exposed = [(t, im) for t, im in exposed if (t-free[0][0])*base >= .09]
        if len(exposed) < 2 or (exposed[-1][0]-exposed[0][0])*base < .03:
            return None
        novelty = _novel_states(past, exposed)
        if not novelty:
            return None
    t0, template = exposed[0]
    motion = max((float(np.mean(np.abs(frame-template))), t)
                 for t, frame in exposed if (t-t0)*base >= .03)
    if motion[0] < max(1.6, noise*1.25):
        return None
    return dict(background_pts=[lead[0][0], lead[-1][0]], baseline=round(noise, 2),
                peak=max(changed, key=lambda p: p[1]), after=[free[0], free[-1]],
                relaxation=[t0, motion[1], round(motion[0], 2)],
                samples=len(changed), lateral=transit.lateral,
                **({"new_states": novelty} if novelty else {}),
                **({"renewed_motion": renewed} if renewed else {}))


@dataclass(frozen=True)
class Witness:
    transit: Transit
    mesh: dict
    alternate: bool = False

    def evidence(self) -> dict:
        t = self.transit
        return dict(contact=t.contact.pts, approach=[p.compact() for p in t.approach],
                    dwell=[p.compact() for p in t.dwell], alternate=self.alternate,
                    exit=[p.compact() for p in t.exit], mesh=self.mesh,
                    corroboration=[p.compact() for p in t.corroboration],
                    lead_in=t.lead_in.compact() if t.lead_in else None)


def check_delayed(primary: list[Witness], alternate: list[Witness], group, base) -> list[Witness]:
    """Two scales must actually see both separated anchors and the same transition."""
    out = list(primary)
    for request in (s for s in group if s.channel == "delayed" or s.hold):
        hold = request.hold
        points = hold["points"] if hold else request.evidence
        start, end = points[0], points[-1]
        onset = hold["onset"] if hold else request.pts
        if hold and any(start[0] <= s.pts <= end[0] and s is not request for s in group):
            continue
        def match(raw, points):
            t, x, y, d, _ = raw
            return any(p.pts == t and p.conf >= .17 and .66 <= p.d/d <= 1.48
                       and hypot(p.x-x, p.y-y) <= .23 for p in points)
        def intermediate(raw, seq):
            # A weak intermediate sample can only check continuity between
            # two strong observations. Both anchors still need full evidence.
            if match(raw, seq):
                return True
            return any(p.pts == raw[0] and p.conf >= .10 and .78 < p.d/raw[3] < 1.28
                       and hypot(p.x-raw[1], p.y-raw[2]) < .11 and min(a.conf, z.conf) >= .35
                       and 0 < (p.pts-a.pts)*base <= .042 and 0 < (z.pts-p.pts)*base <= .042
                       and a.y < p.y < z.y and max(abs(p.x-a.x), abs(z.x-p.x)) < .1
                       for a, p, z in zip(seq, seq[1:], seq[2:]))
        def linked(seq, wide):
            choices = [(j, w.transit) for j, w in enumerate(seq)
                       if start[0] <= w.transit.contact.pts < end[0] or
                       start[0] < w.transit.exit[0].pts <= end[0]]
            if len(choices) == 1:
                j, tr = choices[0]
                if (abs(tr.contact.pts-onset)*base <= .18 and
                        (match(start, tr.approach) or (hold and not wide)) and
                        match(end, tr.exit) and all(intermediate(p, tr.exit) for p in points[1:-1])):
                    return j, tr
            return None
        left, right = linked(primary, False), linked(alternate, True)
        if not left or not right:
            continue
        j, a = left
        _, b = right
        if (abs(a.contact.pts-b.contact.pts)*base > .06 or
                abs(a.exit[0].pts-b.exit[0].pts)*base > .09 or
                any(sum(match(p.compact(), other) for p in part if p.conf >= .17) < 3
                    for part, other in ((a.approach, b.approach), (a.exit, b.exit)))):
            continue
        proof = dict(anchors=[start[0], end[0]], contact=b.contact.pts, exit=b.exit[0].pts)
        if hold:
            # The tight crop may clip the very first incoming observation.
            # Require the wide crop to see it, then follow consecutive real
            # frames to the same upper pulse on *both* scales. Never fit a
            # position through the interruption or borrow the next exit.
            common = [p.pts for p in b.approach if p.pts in hold["upper"] and p.conf >= .35
                      and p.y < -.24 and match(p.compact(), a.approach)]
            if not common or not any(p.pts in hold["tail"] for p in a.exit):
                continue
            if not match(start, a.approach):
                trace = [p for p in b.approach if start[0] <= p.pts <= min(common)]
                if (len(trace) < 2 or trace[0].pts != start[0] or (trace[-1].pts-start[0])*base > .10
                        or any(p.conf < .35 for p in trace)
                        or any(not 0 < (q.pts-p.pts)*base <= .042 or not .03 <= q.y-p.y <= .52
                               or abs(q.x-p.x) > .14 for p, q in zip(trace, trace[1:]))
                        or not all(match(p.compact(), a.approach) for p in trace[1:])):
                    continue
                proof["wide_entry"] = [p.compact() for p in trace]
            proof.update(trigger=request.pts, upper=common, onset=onset)
        out[j] = replace(primary[j], mesh=dict(primary[j].mesh, delayed=proof))
    return out


def supplement(primary: list[Witness], alternate: list[Witness], rows, base: Fraction) -> list[Witness]:
    """Add a different-scale witness only if the primary pass corroborates both ends."""
    combined = list(primary)
    observations = dict(rows)
    for witness in alternate:
        tr = witness.transit
        if any(abs(p.transit.contact.pts-tr.contact.pts)*base < .42 for p in combined):
            continue
        def matches(seq):
            return sum(any(hypot(p.x-q.x, p.y-q.y) < .23 and q.conf >= .18
                           for q in observations.get(p.pts, [])) for p in seq)
        if min(matches(tr.approach), matches(tr.exit)) < 2:
            continue
        contested = False
        for t, points in rows:
            if not tr.approach[0].pts <= t <= tr.exit[-1].pts:
                continue
            near = [p for p in points if abs(p.x) <= 1.35 and -.92 <= p.y <= 1.45
                    and .24 <= p.d <= .79 and p.conf >= .25]
            if len(near) > 1 or (tr.contact.pts < t < tr.exit[0].pts and
                    any(p.y < tr.contact.y-.16 or p.y > tr.exit[0].y+.19 or
                        abs(p.x) > max(.54, abs(tr.exit[0].x)+.15) for p in near)):
                contested = True
                break
        if not contested:
            combined.append(Witness(tr, witness.mesh, True))
    return combined


class NetWindow:
    """Bounded native-scale rescan on a fixed image grid, independent of detector jitter."""

    def __init__(self, base: Fraction, primary=None, *, measure=None):
        self.base = base
        self.primary = primary
        self.measure = measure
        self.grid = None
        self.data = deque()
        self.found: list[Witness] = []

    def observe(self, image, rim, pts, balls):
        if self.data and (pts-self.data[-1][0])*self.base < .013:
            return
        if self.grid is not None:
            x, y, w = self.grid
            if (hypot(rim[0]-x, rim[1]-y) > .22*w or abs(rim[2]-w) > .19*w or
                    (self.data and (pts-self.data[-1][0])*self.base > .10)):
                self._flush()
                self.grid = None
                self.data.clear()
        if self.grid is None:
            self.grid = rim
        gray = patch(image, self.grid)
        if gray is None:
            return
        self.data.append((pts, gray, balls))
        if (pts-self.data[0][0])*self.base >= 2.1:
            self._flush()
            while self.data and (pts-self.data[0][0])*self.base > 1.48:
                self.data.popleft()

    def _flush(self):
        if len(self.data) < 10:
            return
        observed = {t: ps for t, _, ps in self.data}
        series = [(t, image) for t, image, _ in self.data]
        routes = transits(list(observed.items()), self.base)
        if self.primary:
            first = {t: self.primary.get(t, ()) for t in observed}
            routes.extend(paired_transits(first, observed, self.base))
        for tr in routes:
            if any(len(set(tr.approach) & set(p.transit.approach)) >= 2 and
                   len(set(tr.exit) & set(p.transit.exit)) >= 2 for p in self.found):
                continue
            active = observed
            if tr.corroboration:
                active = {t: first[t] or rows for t, rows in observed.items()}
            proof = response(series, tr, self.base, active)
            if proof:
                self.found.append(Witness(tr, proof))
        if self.primary and self.measure:
            self._handover(first, observed, series)

    def _handover(self, first, observed, series):
        for step in staggered(first, observed, self.base):
            if any(abs(w.transit.contact.pts-step.single.pts)*self.base < .42 for w in self.found):
                continue
            for tr in paired_transits(first, observed, self.base, handover=step):
                if (not tr.lateral or tr.contact != step.points[1] or
                        tr.dwell[:4] != step.points[2:]):
                    continue
                active = {t: first[t] or rows for t, rows in observed.items()}
                active[step.single.pts] = observed[step.single.pts]
                proof = response(series, tr, self.base, active)
                if proof and (evidence := self.measure(step)):
                    self.found.append(Witness(tr, {**proof, "disk": evidence}))
                    break

    def finish(self):
        self._flush()
        self.data.clear()
        return self.found


def _shares(event: dict, witness: Witness, base: Fraction) -> bool:
    t = witness.transit
    if abs(event["pts"]-t.contact.pts)*base > .32:
        return False
    if event["channels"] == ["delayed"]:
        anchors = witness.mesh.get("delayed", {}).get("anchors")
        return any(anchors == [p[0] for p in s["evidence"]] for s in event["seeds"])
    route = t.approach + t.dwell + t.exit
    if len(event["seeds"]) == 1 and event["seeds"][0].get("hold"):
        seed = event["seeds"][0]
        proof = witness.mesh.get("delayed", {})
        points = seed["hold"]["points"]
        if (proof.get("trigger") != seed["pts"] or
                proof.get("anchors") != [points[0][0], points[-1][0]]):
            return False
        if not event["path"]:
            return True
    if event["path"]:
        return sum(any(p.pts == q[0] and hypot(p.x-q[1], p.y-q[2]) < .24 for p in route)
                   for q in event["path"]) >= 2
    for seed in event["seeds"]:
        if seed["channel"] == "motion":
            # Associate only a motion seed at the onset of this measured pulse.
            peak = witness.mesh["peak"][0]
            seen_exit = any(q[0] in {p.pts for p in t.exit} and q[3] > 0 and
                            abs(q[0]-peak)*base <= .1 for q in seed["evidence"])
            if (abs(seed["pts"]-t.contact.pts)*base <= .20 and
                    (abs(seed["pts"]-peak)*base <= .26 or seen_exit)):
                return True
        elif any(abs(p.pts-q[0])*base <= .038 and hypot(p.x-q[1], p.y-q[2]) < .34
                 for p in route for q in seed["evidence"]):
            return True
    return False


def _shared_roll(related, transit):
    """Coarse track breaks may be collapsed only on four exact frame correspondences."""
    if not transit.corroboration or any(e["path"] for e in related):
        return False
    seeds = [s for e in related for s in e["seeds"]]
    anchors = [s for s in seeds if s["channel"] == "ball"]
    if (len(anchors) != 2 or sum(s["channel"] == "motion" for s in seeds) > 1 or
            any(s["channel"] not in ("ball", "motion") for s in seeds)):
        return False
    evidence = [q for s in anchors for q in s["evidence"]]
    if len(evidence) != 4 or len({q[0] for q in evidence}) != 4:
        return False
    paired = {p.pts: p for p in transit.corroboration}
    if transit.lead_in:
        p = transit.lead_in
        if any(t == p.pts and conf >= .5 for t, _, _, _, conf in evidence):
            paired[p.pts] = p
    return all(t in paired and d > 0 and hypot(paired[t].x-x, paired[t].y-y) < .18 and
               .65 < paired[t].d/d < 1.55 for t, x, y, d, _ in evidence)


def reconcile(events, witnesses, video, hoop, coverage, *, unlinked=None):
    """Attach evidence to a unique release/exit pair, never use age alone to suppress an event."""
    for e in events:
        protected = len(e["seeds"]) == 1 and e["seeds"][0].get("hold")
        if (e["channels"] == ["delayed"] or protected) and e["result"] == "likely":
            # Even with square pixels, the two widely spaced observations
            # alone cannot identify the ball that exited after a long delay.
            e.update(result="review", reason="weak_observation")
    if not witnesses or not hoop["competition_ready"]:
        return events
    matches = [[w for w in witnesses if _shares(e, w, video.base)] for e in events]
    removed = set()
    for w in witnesses:
        if any(len(m) > 1 and w in m for m in matches):
            continue
        related = [e for e, m in zip(events, matches) if w in m]
        if not related:
            # A single measured scale can still document this request. Keep
            # the raw evidence without cloning a second review or promoting it.
            if not w.mesh.get("delayed"):
                tr = w.transit
                same = [e for e in events if e["channels"] == ["delayed"] and any(
                    len(s["evidence"]) == 2 and all(
                        any(p.pts == raw[0] and hypot(p.x-raw[1], p.y-raw[2]) < .23 for p in side)
                        for raw, side in zip(s["evidence"], (tr.approach, tr.exit))) for s in e["seeds"])]
                if len(same) == 1:
                    same[0].setdefault("unverified_passages", []).append(w.evidence())
                    continue
            if unlinked is not None:
                unlinked.append(w)
            continue
        if len([e for e in related if e["path"]]) > 1:
            continue
        depth = w.mesh.get("depth")
        if depth:
            seen = [[s["pts"], s["channel"]] for e in related for s in e["seeds"]]
            if (len(related) != len(events) or sorted(seen) != sorted(depth["triggers"]) or
                    len({tuple(p) for p in seen}) != len(seen)):
                continue
        if any(e["result"] == "outside" or e["reason"] in
               {"competing_ball", "scale_conflict", "pixel_conflict", "unverified_interval"}
               or any(p["direction"] == "multiple" for p in e["pixels"]) for e in related):
            continue
        t = w.transit
        sides = [p.get("evidence", {}).get("side", []) for e in related
                 for p in e["pixels"] if p["direction"] == "side"]
        if any(not t.lateral or not path or path[-1][1]*t.exit[0].x <= 0 for path in sides):
            continue
        if any(not any(row["state"] == "sampled" and hoop["id"] in row["hoops"] and
                       row["start"] <= pts < row["end"] for row in coverage)
               for pts in [t.contact.pts, t.exit[0].pts, *[e["pts"] for e in related]]):
            continue
        if any(row["start"] < t.exit[-1].pts and row["end"] > t.contact.pts and
               (row["state"] != "sampled" or hoop["id"] not in row["hoops"]) for row in coverage):
            continue
        same_roll = _shared_roll(related, t)
        best = min(related, key=lambda e: (not e["path"], abs(e["pts"]-t.contact.pts),
                                          e["channels"] == ["motion"], e["id"]))
        best["passage"] = w.evidence()
        best["passage"]["previous"] = best["reason"]
        if depth or (w.mesh.get("delayed") and best["channels"] in (["motion"], ["ball"], ["delayed"])):
            best["shot_anchor"] = t.contact.pts
        if best["result"] != "likely":
            best["result"] = "likely"
            best["reason"] = ("raw_net_passage" if not video.square else
                              "lateral_passage" if t.lateral else "net_passage")
        if not best["path"]:
            best["path"] = best["passage"]["approach"] + best["passage"]["dwell"] + best["passage"]["exit"]
        if same_roll or (depth and len(related) > 1):
            records = []
            for other in related:
                if other is best:
                    continue
                records.append(dict(id=other["id"], pts=other["pts"], reason=other["reason"]))
                best["channels"] = sorted(set(best["channels"] + other["channels"]))
                best["pixels"].extend(other["pixels"])
                best["seeds"].extend(other["seeds"])
                removed.add(other["id"])
            best["passage"]["supporting_records"] = records
        # Otherwise only a single motion onset can duplicate one measured ball.
        elif (len(related) == 2 and sum(e["channels"] == ["motion"] for e in related) == 1
                and any(set(e["channels"]) & {"ball", "gap"} for e in related)):
            other = next(e for e in related if e is not best)
            if not other["path"]:
                best["passage"]["supporting_record"] = dict(id=other["id"], pts=other["pts"],
                                                            reason=other["reason"])
                best["channels"] = sorted(set(best["channels"] + other["channels"]))
                best["pixels"].extend(other["pixels"])
                best["seeds"].extend(other["seeds"])
                removed.add(other["id"])
    return [e for e in events if e["id"] not in removed]
