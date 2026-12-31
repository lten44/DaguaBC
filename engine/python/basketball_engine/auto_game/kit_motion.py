"""Conservative re-acquisition between *different* confirmed lift tracks.

Tracked segments require agreement between local and joint assignment. Missing
persons are never generated. A short, bounded loss can only separate segments
when another, demonstrably different, moving garment covers the gap.
"""
from __future__ import annotations

from math import dist
from statistics import median

from . import tracks
from .kit_texture import View


def _near(a, b):
    h = min(a.h, b.h)
    return (max(a.h, b.h) <= 1.32*h and abs(a.x-b.x) <= .24*h and abs(a.b-b.b) <= .23*h)


def _walk(rows, base, start, reverse):
    sign = -1 if reverse else 1
    order = rows[::-1] if reverse else rows
    seq = [tracks.Scene(sign*s.pts, s.people, [], s.rim) for s, _ in order]

    def trace(joint):
        path = tracks.associate(seq, base, joint=joint)
        first = next((k for k, p in path.at[seq[0].pts].items() if p is start.person), None)
        if first is None:
            return {}, set()
        return path.traces[first].points, {t for t, k in path.ambiguous if k == first}

    (a, joint), (b, local) = trace(True), trace(False)
    uncertain = joint | local
    views = []
    for s, row in order:
        t = sign*s.pts
        v = next((q for q in row if q.person is a.get(t) is b.get(t)), None)
        if (not v or v.box.conf < .38 or v.occluder or
                views and not _near(v.box, views[-1].box)):
            break
        if t in uncertain:
            # Never propagate through ambiguous track assignments. An
            # independently observed mark can resolve one partial occlusion
            # only if the entire competing body has a different top.
            peers = [p for p in s.people if p is not v.person and p.box.iou(v.person.box) >= .12]
            distinct = {id(q.person) for q in row if q.occluder == "dark_top" and q.light < .15}
            if (not v.opponent or v.person.occlusion <= .58 or not peers
                    or not all(id(p) in distinct for p in peers)
                    or min(abs(s.pts-rows[0][0].pts), abs(s.pts-rows[-1][0].pts))*base >= .05):
                break
        views.append(v)
    return views


def _observable(q):
    return (q.light > .35 and q.dark > .56 and not q.occluder and
            q.box.conf >= .45 and q.trim > .13)


def _duplicate(q, other):
    if other.box.conf >= .30 or other.box.iou(q.box) < .35:
        return False
    small, large = other.box, q.box
    subset = (small.h <= .8*large.h and small.l >= large.l and small.r <= large.r
              and small.t >= large.t and small.b <= large.b+.02*large.h)
    if other.edge and (other.cuffs or (other.edge[0] >= 10 and 26 <= other.edge[1] <= 53)
                       or other.edge[2] >= 5):
        return False
    if not other.opponent:
        # A truncated low-confidence crop, almost entirely *inside* the
        # measured body, without another print. Not a second observation.
        return subset
    if (dist(q.center, other.center) > .07*min(large.h, small.h)
            or q.peak < .60 and not (subset and q.peak > .46 and q.ink > .14)):
        return False
    return all(box.l < x < box.r and box.t < y < box.b
               for box in (large, small) for x, y in (q.center, other.center))


def _contested(scene, row, q, stable):
    owned = q.person.box
    for p in scene.people:
        if p is q.person:
            continue
        competitor = next((v for v in row if v.person is p), None)
        h = owned.h
        near = (abs(owned.x-p.box.x) < .34*h and abs(owned.b-p.box.b) < .30*h
                and .65*h < p.box.h < 1.55*h)
        if not competitor:
            if near:
                return True
            continue
        plausible = (near and competitor.light > .30 and competitor.dark > .36 and not competitor.occluder)
        if (stable and competitor.peak < .16 and competitor.ink < .05 and p.box.conf < .25
                and abs(p.box.x-owned.x) > .24*h and p.box.iou(owned) < .16):
            # The uninterrupted print is measured on three successive
            # frames. A distinct, separated, blank crop cannot own it.
            continue
        if (competitor.opponent or plausible) and not _duplicate(q, competitor):
            return True
    return False


def _between(left, right, rows, selected, base):
    """Verify a visible crossing and exclude the other person's kit on both sides."""
    x, y = left.box, right.box
    size = min(x.h, y.h)
    step = y.x-x.x
    dt = (right.pts-left.pts)*base
    if (not .145 <= dt <= .55 or not .18*size <= abs(step) <= min(.61, 2.*dt)*size
            or abs(x.b-y.b) > .22*size or max(x.h, y.h) > 1.24*size
            or not _observable(left) or not _observable(right)):
        return None
    direction = 1 if step > 0 else -1
    before, inside, after = [], [], []
    visible = [left]
    for s, row in rows:
        t = s.pts
        if (left.pts-t)*base > .28 or (t-right.pts)*base > .28:
            continue
        if left.pts < t < right.pts:
            # This corridor only excludes alternative explanations. It
            # never provides a body, a portrait, or a synthetic measurement.
            fraction = (t-left.pts)/(right.pts-left.pts)
            center = x.x+fraction*step
            if any(abs(p.box.x-(left.person.box.x+fraction*(right.person.box.x-left.person.box.x)))
                   < .35*left.person.box.h and .65 < p.box.h/left.person.box.h < 1.6
                   and not any(v.person is p for v in row) for p in s.people):
                return None
            viable = [q for q in row if q.opponent or
                      (q.light > .32 and q.dark > .35 and not q.occluder and
                       abs(q.box.x-center) < .5*size and .65 < q.box.h/size < 1.5)]
            if len(viable) > 1 or viable and abs(viable[0].box.x-center) > .17*size:
                return None
            if viable:
                if .35 <= fraction <= .65 or viable[0].occluder:
                    return None
                visible.extend(viable)
            if .23 < fraction < .77:
                blockers = [v for v in row if v.occluder and v.box.conf > .45 and
                            abs(v.box.x-center) <= .22*size and v.box.l < center < v.box.r
                            and .85 < v.box.h/size < 1.8 and v.box.b >= min(x.b, y.b)-.08*size]
                if len(blockers) > 1 or not blockers and .35 <= fraction <= .65:
                    return None
                inside.extend(blockers)
            continue
        q = selected.get(t)
        if not q or not _observable(q):
            continue
        side = direction if t <= left.pts else -direction
        found = [v for v in row if v.occluder and v.box.conf > .45 and
                 .24 < (v.box.x-q.box.x)*side/q.box.h < .7 and .8 < v.box.h/q.box.h < 1.8
                 and -.15 < (v.box.b-q.box.b)/q.box.h < .62]
        if len(found) > 1:
            return None
        (before if t <= left.pts else after).extend(found)
    for old, new in zip(visible, visible[1:]+[right]):
        elapsed = (new.pts-old.pts)*base
        advance = direction*(new.box.x-old.box.x)/size
        if (not -.06 <= advance <= min(.55, .07+2.1*elapsed)
                or abs(new.box.b-old.box.b) > .21*size
                or not .77 < new.box.h/old.box.h < 1.3):
            return None
    if any(len(part) < 2 or (part[-1].pts-part[0].pts)*base < .05 for part in (before, inside, after)):
        return None
    witnesses = before+inside+after
    if (len({v.occluder for v in witnesses}) != 1 or
            (median(v.box.x for v in before)-median(v.box.x for v in after))*direction < .06*size or
            max(v.box.h for v in witnesses) > 1.40*min(v.box.h for v in witnesses)):
        return None
    if not 2*inside[0].pts <= left.pts+right.pts <= 2*inside[-1].pts:
        return None
    for a, b in zip(witnesses, witnesses[1:]):
        # Foot boxes can shorten as another person steps across. In that
        # case require tighter registration of the head and shoulder region.
        u, v = a.box, b.box
        h = min(u.h, v.h)
        stable_top = (abs(u.t-v.t) < .08*h and abs(u.x-v.x) < .12*h and max(u.h, v.h) < 1.32*h)
        if (b.pts-a.pts)*base > .31 or not (_near(u, v) or stable_top):
            return None
    return dict(start=left.pts, end=right.pts, difference=witnesses[0].occluder,
                visible=[[v.pts for v in part] for part in (before, inside, after)])


def verify(rows, views: list[View], base, check):
    if (len(views) < 2 or len(rows) < 2 or rows[0][0].pts != views[0].pts
            or rows[-1][0].pts != views[-1].pts or any(
                not 0 < (b.pts-a.pts)*base <= .113 for (a, _), (b, _) in zip(rows, rows[1:]))):
        return None
    at = {s.pts: i for i, (s, _) in enumerate(rows)}
    if views != [v for s, row in rows for v in row if v.printed]:
        return None
    if any(v.pts not in at or v.box.conf < .38 for v in views):
        return None
    selected = {v.pts: v for v in views}
    gaps, turns = [], []

    def segment(part):
        selected.update((v.pts, v) for v in part)
        if abs(part[-1].pts-part[0].pts)*base >= .55:
            turns.append(sorted(part, key=lambda v: v.pts))

    for left, right in zip(views, views[1:]):
        if left.pts >= right.pts:
            return None
        slab = rows[at[left.pts]:at[right.pts]+1]
        if (right.pts-left.pts)*base <= .113:
            if not _near(left.box, right.box):
                return None
            for _, row in slab[1:-1]:
                found = [v for v in row if (v.opponent or _observable(v))
                         and v.box.conf >= .38 and _near(v.box, left.box) and _near(v.box, right.box)]
                if len(found) != 1:
                    return None
                selected[found[0].pts] = found[0]
            continue
        check()
        fwd, rev = _walk(slab, base, left, False), _walk(slab, base, right, True)
        if len(fwd) == len(rev) == len(slab) and all(a is b for a, b in zip(fwd, reversed(rev))):
            segment(fwd)
            continue
        if (right.pts-left.pts)*base <= .55:
            gaps.append((left, right))
        else:
            # Long gaps in the print may include a turn. Both stubs must
            # be well observed up to an independently verified short loss.
            if min(len(fwd), len(rev)) < 3 or fwd[-1].pts >= rev[-1].pts:
                return None
            gaps.append((fwd[-1], rev[-1]))
            segment(fwd)
            segment(rev)
    if len(gaps) > 2:
        return None
    stable = {v.pts for a, v, b in zip(views, views[1:], views[2:])
              if (b.pts-a.pts)*base < .09 and _near(a.box, b.box)}
    for s, row in rows:
        v = selected.get(s.pts)
        if v and (v not in row or v.occluder or _contested(s, row, v, s.pts in stable)):
            return None
    blocks = []
    for a, b in gaps:
        witness = _between(a, b, rows, selected, base)
        if not witness:
            return None
        blocks.append(witness)
    return dict(observed=sorted(selected), occlusions=blocks), turns
