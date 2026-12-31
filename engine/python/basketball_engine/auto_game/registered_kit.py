"""Direct release-to-release kit comparisons after basket relocking or a verified turn.

This module can supply a pairwise cost only. It never sets goal state, merges
basket IDs, moves the shooter box or writes a name, a keep or a group.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations

import cv2
import numpy as np

from .appearance import Sample, clothes, panels
from .board import Board
from .groups import Appearance, _distinct_in_frame, _roster
from .imprint import compatible
from .release_body import propose
from .release_view import continuous, court, fixtures, register, support_frame


def patch(image, b):
    l, r = round(b.x-.37*b.w), round(b.x+.37*b.w)
    t, bot = round(b.t+.35*b.h), round(b.t+.97*b.h)
    if min(l, t) < 0 or r > image.shape[1] or bot > image.shape[0] or r-l < 8 or bot-t < 22:
        return None
    cut = image[t:bot, l:r]
    coarse = cv2.resize(cut, (7, 22), interpolation=cv2.INTER_AREA)
    fine = cv2.resize(cut, (21, 66), interpolation=cv2.INTER_AREA)
    return material(cv2.cvtColor(coarse, cv2.COLOR_BGR2LAB), cv2.cvtColor(fine, cv2.COLOR_BGR2LAB))


def material(cells, fine=None):
    levels = np.median(cells[:15, 1:-1, 0].astype(np.float32), axis=1)
    jump = np.diff((levels[1:]+levels[:-1])/2)
    scale = 3 if fine is not None else 1
    light, a, b = np.moveaxis((cells if fine is None else fine)[:15*scale].astype(np.float32), 2, 0)
    a -= 128
    b -= 128
    used = (light > 20) & (light < 205) & ((a < 0) | (b < .27*a))
    angle = np.rad2deg(np.arctan2(b, a))
    chroma = np.where(used, np.maximum(0, np.hypot(a, b)-14), 0)
    mask = abs((angle[:, :, None]-np.arange(-180, 180, 30)+180) % 360-180) < 24
    weight = chroma[:, :, None]*mask/(scale*scale)
    total = weight.sum(axis=(0, 1))
    middle = weight[:, 2*scale:5*scale].sum(axis=(0, 1))
    loc = (weight*np.arange(15*scale)[:, None, None]).sum(axis=(0, 1))/(np.maximum(1, total)*scale)
    value = (weight*light[:, :, None]).sum(axis=(0, 1))/np.maximum(1, total)
    return np.stack(np.broadcast_arrays(total, middle, loc, value, jump.argmax()+1, jump.max(), *levels), axis=1)


def structure(x, y):
    def contour(a):
        v = a[6:]
        # Compare the actual transition in dark-to-light fabric, with the
        # exposure range and half-cell quantization factored out.
        peak = int(round(a[4]))
        if not 3 <= peak <= 12:
            return None
        lo, hi = np.percentile(v, [15, 95])
        if hi-lo < 55:
            return None
        crosses = np.flatnonzero((v[:-1] <= (lo+hi)/2) & (v[1:] > (lo+hi)/2))
        if not len(crosses):
            return None
        p = min(crosses, key=lambda u: abs(u-peak))
        delta = ((lo+hi)/2-v[p])/(v[p+1]-v[p])
        coordinates = np.interp(np.arange(-3, 6)+p+delta, np.arange(len(v)), v)
        return (coordinates-lo)/(hi-lo)
    u, v = contour(x), contour(y)
    return (u is not None and v is not None and (x[2]-x[4])*(y[2]-y[4]) > 0
            and abs(x[4]-y[4]) <= 2 and np.mean(abs(u-v)) < .15)


def bands(rows, dates, base, minimum):
    """A colour must be supported on the same side of a strong brightness step."""
    found = {}
    for i, stripe in enumerate(np.stack(rows).transpose(1, 0, 2)):
        power, center, y, luma, seam, jump = stripe[:, :6].T
        good = ((power >= 20) & (jump >= 26) & (abs(y-seam) >= 2) &
                ((center >= .17*power) | (y < 6)))
        ticks = [u for u, valid in zip(dates, good) if valid]
        if (len(ticks) < max(minimum, len(dates)*.5)
                or (ticks[-1]-ticks[0])*base < (.10 if minimum >= 4 else .05)):
            continue
        avg = np.median(stripe[good], axis=0)
        if (abs(avg[2]-avg[4]) < 2 or np.median(abs(y[good]-avg[2])) > 2
                or np.any((y[good]-seam[good])*(avg[2]-avg[4]) <= 0)):
            continue
        found[i] = avg, ticks
    return found


def similar(x, y):
    return ((x[2]-x[4])*(y[2]-y[4]) > 0 and abs(x[2]-y[2]) <= 3
            and abs(x[4]-y[4]) <= 2 and abs(x[3]-y[3]) <= 26)


def supported(target, row):
    power, center, y, tone, seam, jump = row[:6]
    if power < 12 or jump < 15 or abs(tone-target[3]) > 32 or abs(y-target[2]) > 3:
        return False
    if abs(seam-target[4]) > 3:
        return False
    # The court wall often occupies the outer edge. A central trouser panel
    # needs corroboration through the middle as well, even at the lower veto bar.
    return bool(target[2] < target[4] or center >= .25*target[1])


def evidence(grid, trace, hold, away, base, *, cloth=None, checks=None):
    """Look for possible rivals among detections, including untracked bodies."""
    if len(hold) < 4 or len(away) < 2 or max(hold) >= min(away):
        return {}
    parts = []
    for times, n in ((hold, 4), (away, 2)):
        own = [grid.get((t, id(trace[t]))) for t in times]
        if any(sample is None for sample in own):
            return {}
        parts.append(bands(own, times, base, n))
    result = {}
    for k in sorted(parts[0].keys() & parts[1].keys()):
        a, b = (phase[k] for phase in parts)
        # The arm coming down changes the height of the detector. The
        # colour must stay on the same side of a visible transition.
        if ((a[0][2]-a[0][4])*(b[0][2]-b[0][4]) <= 0 or abs(a[0][3]-b[0][3]) > 26):
            continue
        # Count different original PTS, not a pair of duplicate detections.
        weak, rivals = set(), []
        for (t, person), features in grid.items():
            if (t not in hold and t not in away) or t not in trace or person == id(trace[t]):
                continue
            if features is None:
                return {}
            if any(supported(x[0], features[k]) for x in (a, b)):
                weak.add(t)
                rivals.append(cloth.get((t, person)) if cloth else None)
        clear = not rivals
        if rivals and checks is not None and all(v is not None for v in rivals):
            # Resolve a common court colour only using the independently
            # observed full outfit. Never assume an absent track looks different.
            checks[k] = (len(weak), np.stack(rivals))
            clear = True
        result[k] = a, b, clear
    return result


def roster(tracks, grid, fallback, p, hold, away, bands, sector):
    """Complement the existing cloth descriptor with an ordered, measured accent.

    Apply the same transform at the same exposures to every member. Require
    both the original and the augmented signature to be stable without any
    one frame. Excluding a close rival just because it has no label is unsafe.
    """
    before, after, distinct = bands
    if not distinct:
        return None
    def descriptor(row, look):
        # Keep both the location and the strength instead of a boolean label.
        mass, _, y, _, seam, contrast = row[sector, :6]
        score = min(1., mass/24)*min(1., contrast/26)
        level = np.clip((seam-y)/4, -1., 1.)
        vector = np.r_[look, .25*score*level].astype(np.float32)
        return vector/np.linalg.norm(vector)

    plain, extended, warnings = [], [], []
    for person in tracks.traces:
        base, joined = [], []
        partial = []
        for t in hold+away:
            actor = person.points.get(t)
            if not actor or actor.box.conf < .4:
                continue
            row = grid.get((t, id(actor)))
            if person.key != p.key and t in hold:
                raw = actor.look if actor.look is not None else fallback.get((t, id(actor)))
                if raw is None or row is None:
                    return None
                partial.append((raw, descriptor(row, raw)))
            if row is None or actor.look is None or actor.occlusion > .155 or t not in hold:
                continue
            base.append(Sample(t, actor.box, actor.look))
            joined.append(Sample(t, actor.box, descriptor(row, actor.look)))
        left, right = Appearance.make(base), Appearance.make(joined)
        if not left or not right:
            if person.key == p.key:
                return None
            # An occluded body cannot supply a positive roster match. Test
            # even a single measured crop against BOTH shooters as a veto.
            warnings.extend(partial)
            continue
        if person.key == p.key:
            plain.insert(0, left)
            extended.insert(0, right)
        else:
            plain.append(left)
            extended.append(right)
    if len(plain) < 3:
        return None
    return plain, extended, warnings


def launch_side(z, scenes):
    """The ball must cross the body toward the hoop, not just travel across the image."""
    p = z.selected
    shots = {a.pts: a.x for a in z.path}
    by_pts = {s.pts: s for s in scenes}
    def relative(t):
        x, _, w = by_pts[t].rim
        return (x+w*shots[t]-p.box.x)/p.box.w
    before = [relative(t) for t in sorted(p.held)[-4:] if t in shots and t in by_pts]
    after = [relative(t) for t in p.depart if t in shots and t in by_pts]
    if len(before) < 3 or len(after) < 2 or p.pts not in shots:
        return 0
    x = shots[p.pts]
    sign = 1 if x < 0 else -1
    if (abs(x) < 3 or min(sign*u for u in before) > -.10
            or min(sign*u for u in after) < .32):
        return 0
    return sign


@dataclass
class View:
    pts: int
    side: int
    court: tuple
    boards: tuple
    bands: dict
    teams: dict
    flow: dict | None
    support: Board | None = None
    controls: dict | None = None
    worn: np.ndarray | None = None
    separated: np.ndarray | None = None


class Check:
    """Bounded observer sharing frames that ownership already reads."""

    def __init__(self, z, scenes, landmark, history, passage, base):
        self.p = z.selected
        self.lookup = {s.pts: s for s in scenes}
        self.landmark = landmark
        self.side = launch_side(z, scenes)
        self.history = history
        self.passage = passage
        self.grid = {}
        self.fallback = {}
        self.support = None
        self.post = {}
        self.boards = {}
        self.times = {t for t in self.p.held if (self.p.pts-t)*base <= .30}
        away = {t for t in self.p.depart if 0 < (t-self.p.pts)*base <= .32}
        self.anchors = (min(self.times), self.p.pts, max(away)) if self.times and away else ()
        self.times.update(away | {self.p.pts})

    def see(self, t, image, box, found, sx, sy, readable):
        if self.passage:
            self.passage.add(t, image, box, found)
        if t in self.anchors:
            self.boards[t] = Board.capture(image, self.history(t).scale(sx, sy), t)
        if t == self.p.pts:
            self.support = support_frame(image, self.history(t).scale(sx, sy), t)
        if readable and t in self.p.depart:
            value = panels(image, box)
            if value is not None:
                self.post[t] = value
        if t in self.times and t in self.lookup:
            for actor in self.lookup[t].people:
                b = actor.box.scale(sx, sy)
                self.grid[t, id(actor)] = patch(image, b)
                self.fallback[t, id(actor)] = actor.look if actor.look is not None else clothes(image, b)

    def summarize(self, owner, tracks, base):
        if (owner.ambiguous or owner.hold is None or owner.away is None or len(self.boards) != 3
                or any(b is None for b in self.boards.values())):
            return None
        hold, away = owner.evidence["hold"], sorted(self.post)
        if (len(away) < 2 or (away[-1]-away[0])*base < .05 or min(away) <= self.p.pts
                or not hold or not self.support):
            return None
        trace = tracks.traces[self.p.key].points
        controls = {}
        labels = evidence(self.grid, trace, hold, away, base, cloth=self.fallback, checks=controls)
        if not labels:
            return None
        teams = {i: roster(tracks, self.grid, self.fallback, self.p, hold, away, value, i)
                 for i, value in labels.items() if self.side and value[2]}
        looks = [trace[t].look for t in hold+away]
        if any(q is None for q in looks):
            return None
        worn = np.mean(looks, axis=0)
        if np.linalg.norm(worn) < 1e-6:
            return None
        return View(self.p.pts, self.side, self.landmark, tuple(self.boards[t] for t in self.anchors),
                    labels, teams, owner.evidence.get("after_release"), self.support, controls,
                    worn/np.linalg.norm(worn), np.stack([self.post[t] for t in away]))


def prepare(game, h, e, z, guard, scenes, tracks, strict, reverse, initial, base, history, anchor):
    p = z.selected
    if (e["result"] != "likely" or e["conflicts"] or e.get("projection") or len(z.choices) != 1
            or z.diagnostics.get("arrivals") != 1 or z.diagnostics.get("competing_ball")
            or z.diagnostics.get("disputed_hold") or not p or p.score < .95 or len(p.held) < 5
            or len(p.depart) < 3 or not game.get("coverage")):
        return None
    landmark = court(game, h, p.pts, base)
    if not landmark or len(landmark[1]) < 2:
        return None
    passage = None
    if not anchor:
        reason = initial.get("directions", {}).get("forward", {}).get("reason")
        if (initial.get("status") != "insufficient_common" or reason != "joint_ambiguous"
                or not guard or len(guard.choices) != 1 or guard.diagnostics.get("disputed_hold")
                or guard.diagnostics.get("competing_ball")):
            return None
        passage = propose(tracks, strict, reverse, p, guard.selected, base)
        if not passage:
            return None
    return Check(z, scenes, landmark, history, passage, base)


def switched(a, b, ta, tb):
    """Compare both teams again with the observed colour at its physical height."""
    if not ta or not tb or not (a.ownership and b.ownership):
        return None
    owner = b.ownership
    mirrored = replace(owner, hold=owner.hold[:, [1, 0, 3, 2]], away=owner.away[:, [1, 0, 3, 2]])
    if a.ownership.contradicts(mirrored):
        return None
    for x, y in zip(ta[:2], tb[:2]):
        if not (x[0].stable(y[0], .34) and y[0].stable(x[0], .34)):
            return None
    # Subtract the accent entirely. A competitor winning on ordinary
    # clothing alone is a contradiction even with compelling accent evidence.
    x, y = ta[0], tb[0]
    d = x[0].dissimilarity(y[0])
    extended_cost = ta[1][0].dissimilarity(tb[1][0])
    if any(np.linalg.norm(team[0][0].vector-w) <= d or
           np.linalg.norm(team[1][0].vector-u) < extended_cost+.07
           for w, u in ta[2]+tb[2] for team in (ta, tb)):
        return None
    if min(u.dissimilarity(y[0]) for u in x[1:]) <= d or min(u.dissimilarity(x[0]) for u in y[1:]) <= d:
        return None
    return _roster(replace(a, style=ta[1][0], peers=ta[1][1:]),
                   replace(b, style=tb[1][0], peers=tb[1][1:]))


def compare(a, b, left, right, game):
    if (a.epoch != b.epoch or a.batch == b.batch or _distinct_in_frame(a, b)
            or any(z.direct_only or z.mark_conflict or z.early or z.after_entry or not z.peers
                   or not z.ownership or z.ownership.ambiguous or z.ownership.hold is None
                   or z.ownership.away is None for z in (a, b))
            or a.marking and b.marking and not compatible(a.marking, b.marking)
            or a.style.dissimilarity(b.style) > .34):
        return None
    switched_sides = left.side*right.side == -1
    if not switched_sides and (a.hoop == b.hoop or left.flow or right.flow):
        return None
    common = [i for i in sorted(left.bands.keys() & right.bands.keys())
              if similar(left.bands[i][0][0], right.bands[i][0][0])
              and all(structure(left.bands[i][phase][0], right.bands[i][phase][0]) for phase in (0, 1))]
    if not common:
        return None
    geometry = fixtures(left.court, right.court, min(left.pts, right.pts), max(left.pts, right.pts), game, a.epoch)
    boards = register(left.boards, right.boards) if geometry else None
    if not boards:
        return None
    # Fix the most consistently visible part before looking at roster costs.
    def support(i):
        return min(v.bands[i][phase][0][0] for v in (left, right) for phase in (0, 1))
    code = max(common, key=support)
    if (not all(v.bands[code][2] and v.separated is not None and len(v.separated) >= 2
                and all(t > v.pts for t in v.bands[code][1][1]) for v in (left, right))
            or left.worn is None or right.worn is None):
        return None
    tested = []
    for view in (left, right):
        if view.controls and code in view.controls:
            n, rivals = view.controls[code]
            margin = min(float(np.min(np.linalg.norm(rivals-peer.worn, axis=1))) for peer in (left, right))
            if not np.isfinite(margin) or margin < .34:
                return None
            tested.append(dict(pts=view.pts, frames=n, detections=len(rivals), nearest=round(margin, 4)))
    first = replace(a, ownership=replace(a.ownership, away=left.separated))
    second = replace(b, ownership=replace(b.ownership, away=right.separated))
    if switched_sides:
        cost = switched(first, second, left.teams.get(code), right.teams.get(code))
    else:
        # A change of lock is not a change of body. Run the unmodified direct
        # roster rules, including the unreflected hold/away veto and leave-one-out.
        if (a.ownership.contradicts(b.ownership) or first.ownership.contradicts(second.ownership)
                or not a.style.stable(b.style, .34)
                or not b.style.stable(a.style, .34)):
            return None
        cost = _roster(a, b)
    if cost is None or any(row["nearest"] < cost+.07 for row in tested):
        return None
    return dict(distance=round(float(cost), 5), boards=boards, fixtures=geometry, rivals=tested,
                reversed_sides=switched_sides, dates=[[v.bands[code][phase][1] for phase in (0, 1)]
                                                    for v in (left, right)])


def links(game, entries, views, base, read):
    proofs = {}
    qualified = sorted((e for e in entries if e.event in views), key=lambda e: (e.pts, e.event))
    for a, b in combinations(qualified, 2):
        if a.hoop == b.hoop and not (views[a.event].flow or views[b.event].flow):
            continue
        proof = compare(a, b, views[a.event], views[b.event], game)
        if proof:
            continuity = continuous(game, a, b, views[a.event], views[b.event], base, read)
            if continuity:
                proofs[a.event, b.event] = dict(proof, continuity=continuity)
    return proofs
