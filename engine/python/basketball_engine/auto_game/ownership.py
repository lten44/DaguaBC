"""Challenge a common failure of forward and reverse tracking: a shared body box."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from statistics import median

import numpy as np

from .appearance import panels
from .media import frames
from .vision import Box


@dataclass(eq=False)
class Ownership:
    evidence: dict
    hold: np.ndarray | None
    away: np.ndarray | None

    @property
    def ambiguous(self):
        return bool(self.evidence["split"] or self.evidence["missing"] or self.evidence.get("hidden_owner"))

    def contradicts(self, other: Ownership) -> bool:
        """Only veto. A good colour match here never establishes a link."""
        bad = np.ones(4, dtype=bool)
        for a, b in ((self.hold, other.hold), (self.away, other.away)):
            if a is None or b is None:
                return True
            delta = np.linalg.norm(a[:, None, :, :]-b[None, :, :, :], axis=3)
            # Require the same part to disagree during possession AND separation.
            bad &= np.median(delta, axis=(0, 1)) > .58
        return bool(bad.any())


def screen_weak_contact(event, base):
    """Keep an uncertain release time without centering the nearest bystander.

    Apply identically to fresh detections and archived reports. A veto never
    edits the source report, removes an alternative, or assigns a player.
    """
    shot, identity = event.get("shooter", {}), event.get("identity", {})
    release = shot.get("release")
    if (identity.get("reason") != "weak_contact" or identity.get("group") or not release
            or release.get("method") or shot.get("reason") != "suggested"):
        return event
    audit = shot.get("ownership") or {}
    tick = release["pts"]

    def repeated(side, observations, direction):
        # Two disjoint pairs, each spanning the source audit's 50 ms minimum.
        # The anchor itself cannot also serve as evidence of separation.
        direct = set(observations)
        times = sorted({p for p in side if p in direct and (p-tick)*direction > 0})
        return (len(times) >= 4 and (times[-2]-times[0])*base*1000 >= 50
                and (times[-1]-times[1])*base*1000 >= 50)

    if (not any(audit.get(key) for key in ("split", "hidden_owner", "missing"))
            and repeated(audit.get("hold", ()), release.get("coupled", ()), -1)
            and repeated(audit.get("away", ()), release.get("departed", ()), 1)):
        return event
    # Keep the full rejected measurement for diagnostics. Consumers must
    # share the same visible release, including the portrait export path.
    screened = dict(shot, reason="weak_departure", review_pts=tick, release=None,
                    withheld_position=release, appearance=[], references=[], has_consensus=False)
    return dict(event, shooter=screened)


def split(box: Box, people: list[Box]):
    """Two independently localized bodies both explain the original detection."""
    options = [b for b in people if b.conf >= .32 and .53 <= b.h/box.h <= 1.55
               and b.iou(box) >= .42]
    for a, b in combinations(options, 2):
        left, right = sorted((a, b), key=lambda c: c.x)
        if (.16*min(a.w, b.w) <= right.x-left.x and .16 <= a.iou(b) <= .67
                and abs(a.iou(box)-b.iou(box)) <= .18):
            return dict(boxes=[p.rounded() for p in (left, right)],
                        iou=[round(p.iou(box), 3) for p in (left, right)])
    return None


def hidden_owner(scenes, tracks, release, route, base):
    """Veto a head-high reacquisition in a box shared by two bodies across an occlusion.

    No rival track ID or colour can identify the player who was behind the
    foreground body. Only suppress the position and preserve a frame for review.
    """
    held = set(release.held)
    if len(held) < 2 or (max(held)-min(held))*base > .18:
        return None
    points = tracks.traces[release.key].points
    head = []
    rivals = {-1: ([], []), 1: ([], [])}
    balls = {b.pts: b for b in route if b.pts in held}
    for s in scenes:
        t = s.pts
        if t not in points:
            continue
        b = points[t].box
        if t in balls:
            if s.rim[1]+s.rim[2]*balls[t].y > b.t+.08*b.h:
                return None
            head.append(t)
        # Disconnected earlier rebounds are not possession evidence. A recent
        # chest-height gather, even just before the selected arc, is different.
        if 0 < (min(held)-t)*base <= .18 and any(
                p.conf >= .16 and abs(p.x-b.x) <= .55*b.w and b.t+.08*b.h < p.y <= b.t+.74*b.h
                and .055 <= p.d/b.h <= .26 for p in s.balls):
            return None
        dt = (t-release.pts)*base
        if not (-1.32 <= dt <= -.18 or .16 <= dt <= .88):
            continue
        for other in s.people:
            q = other.box
            dx = (q.x-b.x)/b.w
            if (.31 <= abs(dx) <= .8 and .14 <= b.iou(q) <= .54 and
                    .68 <= q.h/b.h <= 1.3 and abs(q.b-b.b) <= .2*b.h and q.conf >= .12):
                rivals[1 if dx > 0 else -1][int(dt > 0)].append((t, q))
    if len(head) < 2 or set(head) != held:
        return None
    for before, after in rivals.values():
        def sustained(side):
            return next(([a, b] for (a, x), (b, y) in combinations(side, 2)
                         if .05 <= (b-a)*base <= .16 and x.iou(y) > .42
                         and max(x.conf, y.conf) >= .22), None)
        pre, post = sustained(before), sustained(after)
        if pre and post:
            return dict(prior=pre, overhead=head, later=post)
    return None


def foreground_conflict(scenes, tracks, strict, reverse, release, arc, trusted, base, width, height):
    """Veto a large bystander when the ball rises at a different player's depth.

    A projected ball inside a box does not establish contact. Require a separate
    chest-height gather, a smaller full body on the same side throughout the
    lift, and a persistent size discrepancy. No identity follows from scale.
    """
    t, front = release.pts, release.box
    if not arc or t not in trusted:
        return None
    at = {s.pts: s for s in scenes}
    candidates = [p for p in arc.points if -.49 <= (p.pts-t)*base <= .091]
    rise = [p for p in candidates if (p.pts-t)*base >= -.115 and p.conf >= .24]
    if (len(rise) < 4 or not any(p.pts == t for p in rise) or not rise[0].pts < t < rise[-1].pts
            or (rise[-1].pts-rise[0].pts)*base < .095
            or any(p.pts not in trusted or p.pts not in at for p in rise)):
        return None

    def source(p):
        x, y, w = at[p.pts].rim
        return x+w*p.x, y+w*p.y, w*p.d

    scale = median(source(p)[2] for p in rise)
    if (not 0 < scale < .09*front.h or source(rise[0])[1]-source(rise[-1])[1] < 1.6*scale
            or any((b.pts-a.pts)*base > .09 or b.y >= a.y for a, b in zip(rise, rise[1:]))):
        return None
    early = [p for p in candidates if p.conf >= .23 and p.pts in trusted and
             .17 <= (t-p.pts)*base and p.pts in at]
    if len(early) < 2:
        return None
    side = 1 if source(rise[0])[0] > front.x else -1
    if any(source(b)[1] >= source(a)[1] for a, b in zip(rise, rise[1:])):
        return None
    front_trace = tracks.traces[release.key].points
    if any(p.pts not in front_trace for p in early+rise):
        return None
    witnesses = []
    for key, body in tracks.at.get(t, {}).items():
        back = body.box
        if key == release.key or back.h > .72*front.h or side*(back.x-front.x) <= 0:
            continue
        # Keep the association local. A track number before a tracking break
        # cannot identify someone at the time of this lift.
        other = tracks.traces[key].points
        forward = next((i for i, p in strict.at.get(t, {}).items() if p is body), None)
        backward = next((i for i, p in reverse.at.get(-t, {}).items() if p is body), None)
        if forward is None or backward is None:
            continue
        gather = []
        for p in early:
            if p.pts not in other:
                continue
            f, q = front_trace[p.pts].box, other[p.pts].box
            x, y, d = source(p)
            if (.32 <= (y-q.t)/q.h <= .68 and abs(x-q.x) <= .43*q.w
                    and side*(x-f.x) > .5*f.w+.32*d and .65*scale < d < 1.32*scale):
                gather.append(p.pts)
        if len(gather) < 2 or (gather[-1]-gather[0])*base < .03:
            continue
        lo, hi = gather[0], rise[-1].pts
        if (any(lo <= k <= hi for k in arc.contests)
                or any(lo <= a < hi for a, _ in arc.breaks)):
            continue
        # Do not infer what happened inside a gap. Check the actual samples
        # on each side and reject swaps, a returning pass or a size jump.
        part = [p for p in candidates if lo <= p.pts <= hi]
        if any((b.pts-a.pts)*base > .15 or b.y-a.y > .25*a.d
               or not .76 < b.d/a.d < 1.28 for a, b in zip(part, part[1:])):
            continue
        ticks = [s.pts for s in scenes if lo <= s.pts <= hi]
        u, v, w = at[t].rim
        if (not ticks or any((b-a)*base > .10 for a, b in zip(ticks, ticks[1:])) or
                any(k not in trusted or k not in other or (k, key) in tracks.ambiguous
                    or strict.at.get(k, {}).get(forward) is not other[k]
                    or reverse.at.get(-k, {}).get(backward) is not other[k]
                    or (k, forward) in strict.ambiguous or (-k, backward) in reverse.ambiguous
                    for k in ticks)):
            continue

        def stable(k):
            f, q = front_trace[k].box, other[k].box
            a, b, size = at[k].rim
            return not (min(q.conf, f.conf) < .42 or min(q.l, f.l, q.t, f.t) < 2
                        or max(q.r, f.r) > width-2 or max(q.b, f.b) > height-2
                        or max(abs(u-a), abs(v-b), abs(w-size)) > .12*w
                        or not .40*f.h <= q.h <= .72*f.h or f.b-q.b < .19*f.h
                        or side*(q.x-f.x) <= .16*f.h or abs(f.b-front.b) > .09*front.h
                        or f.iou(front) < .48 or q.iou(back) < .4)

        def aligned(p):
            f, q = front_trace[p.pts].box, other[p.pts].box
            x, y, d = source(p)
            return (.24 <= side*(x-f.x)/f.w <= .7 and .05 <= side*(q.x-x)/q.h <= .41
                    and -.24 <= (y-q.t)/q.h <= .46 and .10 <= d/q.h <= .195
                    and .046 <= d/f.h <= .095)

        if all(map(stable, ticks)) and all(map(aligned, rise)):
            witnesses.append(dict(gather=gather, box=back.rounded()))
    if witnesses:
        return dict(rise=[p.pts for p in rise], ratio=round(scale/front.h, 4), others=witnesses)
    return None


def contested_lift(scenes, tracks, strict, reverse, release, guard, route, base):
    """A new box can follow an outstretched arm over a different person's torso.

    Require a real break *during this ball's lift*, not an aggregate dispute
    elsewhere in the search. The nearby player is a veto, never a replacement.
    """
    if guard is None or release.pts != guard.pts or release.ball != guard.ball:
        return None
    t = release.pts
    held = sorted(set(release.held) & set(guard.held))
    if len(held) < 3 or held[-1] >= t or (t-held[0])*base > .3:
        return None
    points = tracks.traces[release.key].points
    same = strict.traces[guard.key].points
    if any(u not in points or same.get(u) is not points[u] for u in [t, *held]):
        return None
    back = next((reverse.traces[k].points for k, body in reverse.at.get(-t, {}).items()
                 if body is points[t]), None)
    if back is None:
        return None
    broken = [u for u in held if back.get(-u) is not points[u]]
    if len(held)-len(broken) > 1 or broken != held[:len(broken)]:
        return None

    rims = {s.pts: s.rim for s in scenes}
    balls = {p.pts: p for p in route if p.pts in held}
    if not all(u in balls and u in rims for u in held):
        return None
    # Check a distinct, persistent body reaching towards the same side of the
    # chosen track. Coordinates are relative to that body at each exposure.
    for key, rival in tracks.at[t].items():
        if key == release.key:
            continue
        side = 1 if rival.box.x < points[t].box.x else -1
        samples = []
        for u in held:
            person = tracks.at.get(u, {}).get(key)
            if person is None:
                if u in (held[0], held[-1]):
                    break
                continue
            b, q = points[u].box, person.box
            x, y, w = rims[u]
            ball = balls[u]
            dx = side*(x+w*ball.x-q.x)/q.h
            dy = (y+w*ball.y-q.t)/q.h
            if not (q.conf >= .38 and q.iou(rival.box) >= .45 and b.iou(q) < .52
                    and .10 <= side*(b.x-q.x)/q.h <= .41 and abs(b.b-q.b) <= .28*q.h
                    and ball.conf >= .18 and .055 <= w*ball.d/q.h <= .23
                    and .10 <= dx <= .41 and -.22 <= dy <= .6):
                break
            samples.append((u, dy, q))
        if (len(samples) < max(3, len(held)-1) or samples[-1][0] != held[-1]
                or sum(u in broken for u, _, _ in samples) < 2):
            continue
        if (any((v-u)*base > .105 or y2-y1 > .055
                for (u, y1, _), (v, y2, _) in zip(samples, samples[1:]))
                or (held[-1]-held[0])*base < .065 or samples[0][1]-samples[-1][1] < .09):
            continue
        return dict(break_pts=broken, release=t, rival=[dict(pts=u, box=q.rounded()) for u, _, q in samples])
    return None


def _region(box, w, h):
    size = min(w, h, round(2*box.h))
    x = max(0, min(w-size, round(box.x-size/2)))
    y = max(0, min(h-size, round(box.y-size/2)))
    return x, y, x+size, y+size


def audit(model, tools, video, tracks, p, trusted, *, monitor=None):
    """Reread actual source PTS, with a different field of view from the tracker.

    Clothing is short-lived. Keep the competing boxes and source times only.
    There is no fresh association or replacement player in this pass.
    """
    trace = tracks.traces[p.key].points
    base = video.base
    held = {t for t in p.held if t < p.pts and (p.pts-t)*base*1000 <= 300}
    away = {t for t in p.depart if t > p.pts and (t-p.pts)*base*1000 <= 250}
    core = {t for t in tracks.at if -180 <= (t-p.pts)*base*1000 <= 220}
    stamps = (held | away | core | {p.pts}) & trace.keys()
    seen, conflicts, samples = set(), [], {}
    passage = monitor.passage if monitor else None
    requested = stamps | (monitor.times & trace.keys() if monitor else set())
    for frame in frames(tools, video, min(requested), max(requested)+1, width=1536):
        t = frame.pts
        if t not in requested:
            continue
        if t in stamps:
            seen.add(t)
        image = frame.image
        h, w = image.shape[:2]
        sx, sy = w/video.width, h/video.height
        body = trace[t]
        box = body.box.scale(sx, sy)
        found = None
        if t in core or passage and passage.start <= t <= passage.stop:
            found = model.persons(image, _region(p.box.scale(sx, sy), w, h))
        readable = ((t in trusted or passage and t in passage.common) and body.look is not None
                    and body.occlusion <= .155 and body.box.conf >= .4
                    and (t, p.key) not in tracks.ambiguous)
        if monitor:
            monitor.see(t, image, box, found, sx, sy, readable)
        if t in core:
            proof = split(body.box, [b.scale(1/sx, 1/sy) for b in found])
            if proof:
                conflicts.append(dict(pts=t, **proof))
        if t in stamps and readable:
            sample = panels(image, box)
            if sample is not None:
                samples[t] = sample
    evidence = dict(split=conflicts, checked=sorted(core & seen), missing=sorted(stamps-seen))

    if passage:
        proof = passage.verify(base) if not conflicts and seen == stamps else None
        if proof:
            evidence["after_release"] = proof
        else:
            samples = {t: value for t, value in samples.items() if t in trusted}

    def collect(points, key):
        times = sorted(samples.keys() & points)
        evidence[key] = times
        if len(times) < 2 or (times[-1]-times[0])*base*1000 < 50:
            return None
        return np.stack([samples[t] for t in times])

    # Do not reuse any held sample to substantiate the flight interval.
    return Ownership(evidence, collect(held, "hold"), collect(away | {p.pts}, "away"))
