"""Anonymous, reversible game-local grouping with explicit cannot-link evidence."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import combinations

import numpy as np

from .appearance import Sample, consensus, distance, sample
from .edge import EdgeProof
from .flight import Release
from .imprint import Print, compatible, consensus_print
from .ownership import Ownership
from .tracks import Scene, Tracks, assignment
from .vision import Box


@dataclass
class Appearance:
    vector: np.ndarray
    frames: np.ndarray

    @classmethod
    def make(cls, items: list[Sample]):
        center = consensus(items)
        return None if center is None else cls(center, np.stack([s.look for s in items]))

    def compare(self, other: Appearance) -> float:
        return max(distance(self.vector, other.vector),
                   float(np.median(np.linalg.norm(self.frames-other.vector, axis=1))),
                   float(np.median(np.linalg.norm(other.frames-self.vector, axis=1))))

    def dissimilarity(self, other: Appearance) -> float:
        # Compare the centre AND the repeatability of observed poses.
        cross = np.linalg.norm(self.frames[:, None, :]-other.frames[None, :, :], axis=2)
        poses = max(float(np.median(cross.min(axis=0))), float(np.median(cross.min(axis=1))))
        return .5*(poses + self.compare(other))

    def stable(self, other: Appearance, limit: float) -> bool:
        """Withhold each individual observation. No single crop may establish a link."""
        if len(self.frames) < 3:
            return False
        for i in range(len(self.frames)):
            leave = np.delete(self.frames, i, axis=0)
            center = leave.mean(axis=0)
            norm = np.linalg.norm(center)
            if norm < 1e-6 or Appearance(center / norm, leave).compare(other) > limit:
                return False
        return True


@dataclass
class Entry:
    event: str
    pts: int
    epoch: int
    batch: int
    track: int
    span: frozenset[int]
    style: Appearance
    rivals: list[np.ndarray] = field(default_factory=list)
    peers: list[Appearance] = field(default_factory=list)
    references: tuple[int, ...] = ()
    continuous: frozenset[int] | None = None
    bodies: dict[int, Box] = field(default_factory=dict)
    witnessed: set[str] = field(default_factory=set)
    direct_only: bool = False
    marking: Print | None = None
    mark_conflict: bool = False
    early: bool = False
    hoop: str = ""
    after_entry: tuple[Appearance, ...] = ()
    ownership: Ownership | None = None
    requires_registration: bool = False


def conflicting_prints(scenes: list[Scene]) -> set[tuple[str, str]]:
    """Two bodies in one original frame can disqualify a print, even off the ball."""
    clashes = set()
    for frame in scenes:
        visible = [p for p in frame.people if p.marking is not None]
        for a, b in combinations(visible, 2):
            if a.marking.code == b.marking.code and a.box.iou(b.box) < .15:
                clashes.add(a.marking.code)
    return clashes


def trusted_span(tracks: Tracks, p: Release, strict: Tracks, guard: Release | None,
                 reverse: Tracks, base, *, diagnostic: dict | None = None) -> frozenset[int]:
    """Trace the exact observed body forward and backward, stopping at the first ambiguity.

    Optional diagnostic (a new empty dict) describes this initial tracking pass. It
    neither returns a partial span nor creates a different player suggestion.
    """
    proof = {} if diagnostic is None else diagnostic
    proof["release_pts"] = p.pts
    if guard is not None:
        proof["guard_pts"] = guard.pts

    def reject(reason):
        proof["status"] = reason
        return frozenset()

    if guard is None:
        return reject("guard_missing")
    if guard.ball != p.ball:
        return reject("guard_ball")
    if abs(guard.pts-p.pts)*base > .12:
        return reject("guard_pts")
    if guard.box.iou(p.box) < .56:
        return reject("guard_box")
    trace = tracks.traces[p.key].points
    key = next((k for k, body in reverse.at[-p.pts].items() if body is trace[p.pts]), None)
    if key is None:
        return reject("reverse_anchor")
    second = strict.traces[guard.key].points
    back = reverse.traces[key].points
    common = set()
    proof["directions"] = {}
    for direction, stamps in ((-1, sorted((t for t in trace if t <= p.pts), reverse=True)),
                              (1, sorted(t for t in trace if t >= p.pts))):
        last = p.pts
        evidence = {}
        proof["directions"]["backward" if direction < 0 else "forward"] = evidence
        for t in stamps:
            gap = (t-last)*direction*base
            # The order and thresholds below are identical to the original
            # short circuit; record only the first reason on each direction.
            if gap > .115:
                reason = "sampling_gap"
            elif second.get(t) is not trace[t]:
                reason = "strict_missing" if t not in second else "strict_other"
            elif back.get(-t) is not trace[t]:
                reason = "reverse_missing" if -t not in back else "reverse_other"
            elif (t, p.key) in tracks.ambiguous:
                reason = "joint_ambiguous"
            elif (t, guard.key) in strict.ambiguous:
                reason = "strict_ambiguous"
            elif (-t, key) in reverse.ambiguous:
                reason = "reverse_ambiguous"
            else:
                common.add(t)
                last = t
                continue
            evidence.update(status="blocked", reason=reason, pts=t,
                            last_accepted_pts=last if last in common else None,
                            gap_ms=round(float(gap)*1000, 3))
            break
        else:
            evidence.update(status="edge", last_accepted_pts=last if last in common else None)
    held = len(common.intersection(p.held, guard.held))
    departed = len(common.intersection(p.depart, guard.depart))
    proof.update(common_count=len(common), release_in_common=p.pts in common,
                 guard_in_common=guard.pts in common, held_common=held, depart_common=departed)
    if p.pts not in common or guard.pts not in common or held < 3 or departed < 2:
        return reject("insufficient_common")
    proof["status"] = "trusted"
    return frozenset(common)


def candidate(event: dict, batch: int, tracks: Tracks, p: Release, base, *,
              trusted: frozenset[int] | None = None, allow_direct=False,
              early=False, entry: EdgeProof | None = None, excluded: frozenset[int] = frozenset()) -> tuple[Entry | None, str]:
    """Do not let a weak geometric suggestion become a gallery anchor."""
    if p.score < .86 or len(p.held) < 3 or len(p.depart) < 2:
        return None, "weak_contact"
    trace = tracks.traces[p.key]
    if trusted is not None and p.pts not in trusted:
        return None, "track_disagreement"
    if early and (not trusted or max(trusted) != max(p.depart) or len(p.held) < 3):
        return None, "track_disagreement"
    span = trusted if early else frozenset(trace.points)
    if ((max(span)-p.pts)*base < (.085 if early else .12) or (p.pts-min(span))*base < .14):
        return None, "short_track"
    allowed = frozenset(t for t in (trace.points if trusted is None else trusted)
                        if -.55 <= (t-p.pts)*base <= .44)
    sections = []
    if entry is None:
        own = sample(tracks, p.key, p.pts, base, count=9, spacing=.06, allowed=allowed)
    else:
        if (not allow_direct or early or not trusted or not entry.first or not entry.second or
                not set(entry.first+entry.second) <= trusted or
                not p.pts < min(entry.first) <= max(entry.first) < min(entry.second)):
            return None, "track_disagreement"
        own = []
        for times in (entry.first, entry.second):
            center = (times[0]+times[-1])//2
            samples = sample(tracks, p.key, center, base, count=6, spacing=.078, allowed=set(times))
            style = Appearance.make(samples)
            if (len(samples) < 3 or style is None or
                    any(distance(s.look, style.vector) > .38 for s in samples)):
                return None, "unclear_kit"
            sections.append(style)
            own.extend(samples)
        a, b = sections
        if not (a.stable(b, .34) and b.stable(a, .34)):
            return None, "unclear_kit"
        allowed = frozenset(entry.first+entry.second)
    style = Appearance.make(own)
    if (style is None or len(own) < 3 or (entry is None and
            (not any(s.pts < p.pts for s in own) or not any(abs(s.pts-p.pts)*base <= .25 for s in own)))):
        return None, "unclear_kit"
    outliers = sum(distance(s.look, style.vector) > .38 for s in own)
    if outliers and (entry or not (allow_direct and trusted and len(own) >= 6 and outliers == 1)):
        return None, "unclear_kit"
    if excluded and (not trusted or not excluded.isdisjoint(trusted) or min(excluded) <= p.pts
                     or early or entry or outliers):
        return None, "track_disagreement"
    if any(abs(t-p.pts)*base <= .11 and (t, p.key) in tracks.ambiguous for t in span-excluded):
        return None, "person_overlap"
    readable = [(t, trace.points[t].marking) for t in sorted(allowed)
                if trace.points[t].marking and (t, p.key) not in tracks.ambiguous]
    marking = consensus_print(readable, base)
    if early and (not marking or min(marking.frames) >= p.pts):
        return None, "track_disagreement"
    contested = len({r.code for _, r in readable}) > 1 or bool(marking and any(
        (body.marking and body.marking.code == marking.code) or
        (body.look is not None and distance(body.look, style.vector) < .29)
        for t in allowed for key, body in tracks.at[t].items() if key != p.key))
    peers = []
    for other in tracks.traces:
        if other is trace or sum(t in span and abs(t-p.pts)*base <= .4 for t in other.points) < 2:
            continue
        descriptor = Appearance.make(sample(tracks, other.key, p.pts, base, allowed=span if early else None))
        if descriptor is not None:
            peers.append(descriptor)
    conflicts = [d.vector for d in peers]
    if entry and (not peers or contested or any(
            body.look is not None and any(distance(body.look, section.vector) < .29 for section in sections)
            for t in allowed for key, body in tracks.at[t].items() if key != p.key)):
        return None, "similar_kit"
    if any(distance(style.vector, r) < .23 for r in conflicts):
        return None, "similar_kit"
    return Entry(event["id"], event["pts"], event["epoch"], batch, p.key,
                 frozenset(trace.points), style, conflicts, peers, tuple(s.pts for s in own),
                 trusted, {t: x.box for t, x in trace.points.items()},
                 direct_only=bool(outliers), marking=marking, mark_conflict=contested,
                 early=early, hoop=event.get("hoop", ""), after_entry=tuple(sections),
                 requires_registration=bool(excluded)), (
                     "unclear_kit" if outliers else "unpaired")


def _distinct_in_frame(a: Entry, b: Entry) -> bool:
    if (a.batch, a.track) == (b.batch, b.track):
        return False
    # Different decode windows can sample alternate frames at 50 fps.
    # A lack of equal timestamps does not establish disjoint appearances.
    return not a.span or not b.span or max(min(a.span), min(b.span)) <= min(max(a.span), max(b.span))


def _known_distinct(a: Entry, b: Entry) -> bool:
    """Two decodes of the same time range can contain the very same person."""
    if a.batch == b.batch:
        return a.track != b.track and not a.span.isdisjoint(b.span)
    return any(a.bodies[t].iou(b.bodies[t]) < .15 for t in a.bodies.keys() & b.bodies.keys())


def _roster(a: Entry, b: Entry) -> float | None:
    """An independent rejection option for each row, including the suggested shooter."""
    reject = .42
    costs = [[s.dissimilarity(t) for t in [b.style, *b.peers]] for s in [a.style, *a.peers]]
    d = costs[0][0]
    alternatives = costs[0][1:] + [row[0] for row in costs[1:]]
    if d > .34 or min(alternatives) < d+.07:
        return None
    matched = assignment(costs, reject)
    if matched.get(0) != 0 or len(matched) < 2:
        return None
    best = sum(reject-costs[i][j] for i, j in matched.items())
    costs[0][0] = 1.
    rival = assignment(costs, reject)
    alternative = sum(reject-costs[i][j] for i, j in rival.items())
    if best-alternative < .07:
        return None
    return d


def _matching_print(a: Entry, b: Entry) -> bool:
    if (not a.marking or not b.marking or a.mark_conflict or b.mark_conflict or
            not a.peers or not b.peers or not compatible(a.marking, b.marking)):
        return False
    # No merely sub-threshold competitor should disappear because the number
    # on that competitor could not be read.
    if (any(distance(a.style.vector, r) < .29 for r in b.rivals) or
            any(distance(b.style.vector, r) < .29 for r in a.rivals)):
        return False
    return (a.style.stable(b.style, .52) and b.style.stable(a.style, .52)
            and any(p.dissimilarity(q) < .4 for p in a.peers for q in b.peers))


def _affinity(a: Entry, b: Entry) -> float | None:
    if a.requires_registration or b.requires_registration or (a.epoch, a.hoop) != (b.epoch, b.hoop):
        return None
    if any(item.ownership and item.ownership.ambiguous for item in (a, b)):
        return None
    if a.marking and b.marking and a.marking.code != b.marking.code:
        return None
    if a.after_entry or b.after_entry:
        # Require independent agreement across both visibility intervals.
        # A continuous ID, readable number or strong mean cannot bypass this.
        if (not a.peers or not b.peers or a.direct_only or b.direct_only or a.early or b.early or
                a.mark_conflict or b.mark_conflict or _distinct_in_frame(a, b) or
                (a.marking and b.marking and not compatible(a.marking, b.marking))):
            return None
        costs = []
        for u in (a.style, *a.after_entry):
            for v in (b.style, *b.after_entry):
                if not (u.stable(v, .34) and v.stable(u, .34)):
                    return None
                cost = _roster(replace(a, style=u), replace(b, style=v))
                if cost is None:
                    return None
                costs.append(cost)
        return max(costs)
    if a.event in b.witnessed and b.event in a.witnessed and not _distinct_in_frame(a, b):
        return 0.
    if a.direct_only or b.direct_only or a.mark_conflict or b.mark_conflict:
        return None
    if (a.ownership and b.ownership and not (a.early or b.early)
            and (a.batch, a.track) != (b.batch, b.track)
            and a.ownership.contradicts(b.ownership)):
        return None
    if not _distinct_in_frame(a, b) and _matching_print(a, b):
        return a.style.compare(b.style)
    if a.marking and b.marking and not compatible(a.marking, b.marking):
        return None
    if a.early or b.early:
        return None
    if a.batch == b.batch and a.track == b.track:
        # A persistent detector ID alone cannot defeat a sudden appearance change.
        if a.continuous is not None and b.continuous is not None and a.continuous.isdisjoint(b.continuous):
            return None
        return 0. if a.style.compare(b.style) <= .42 else None
    if _distinct_in_frame(a, b):
        return None
    d = a.style.compare(b.style)
    if d > .34:
        return None
    if a.peers or b.peers:
        if not (a.peers and b.peers and a.style.stable(b.style, .34) and b.style.stable(a.style, .34)):
            return None
        return _roster(a, b)
    if d > .25 and not (a.rivals and b.rivals):
        return None
    # An alternative player in either image can disprove a match. Never update
    # an appearance using another unconfirmed match.
    if any(distance(a.style.vector, r) < d+.07 for r in b.rivals):
        return None
    if any(distance(b.style.vector, r) < d+.07 for r in a.rivals):
        return None
    return d


def group(entries: list[Entry], *, registered: dict | None = None) -> dict[str, dict]:
    """Complete-link clusters. Reject a bridge between two incompatible identities."""
    entries = sorted(entries, key=lambda e: (e.pts, e.event))
    if len({e.event for e in entries}) != len(entries):
        raise ValueError("A physical event cannot name two shooters")
    anchors = range(len(entries))
    registered = registered or {}
    linked = {key for pair in registered for key in pair}
    costs = {}
    near = {i: [] for i in anchors}
    possible = {i: [] for i in anchors}
    for i, j in combinations(anchors, 2):
        a, b = entries[i], entries[j]
        if a.epoch != b.epoch or _distinct_in_frame(a, b):
            continue
        # A cross-lock proposal must also compete with weak, simultaneous
        # alternatives that have no positive registered edge of their own.
        if a.hoop != b.hoop and a.event not in linked and b.event not in linked:
            continue
        # Keep weak alternatives BEFORE mutually exclusive roster assignments.
        # Suppressing one of U/W does not make V's colour independent evidence.
        if ((a.event, b.event) in registered or a.event in b.witnessed
                or distance(a.style.vector, b.style.vector) <= .34 or
                (a.marking and b.marking and a.marking.code == b.marking.code)):
            possible[i].append(j)
            possible[j].append(i)
        proof = registered.get((a.event, b.event))
        d = proof["distance"] if proof else _affinity(a, b)
        if d is not None:
            costs[i, j] = costs[j, i] = d
            near[i].append(j)
            near[j].append(i)
    blocked = set()
    for i, choices in near.items():
        if not choices:
            continue
        # Two simultaneous, distinct tracks also veto a later *unequal*
        # appearance tie. A small colour advantage cannot establish identity.
        if (any(_known_distinct(entries[a], entries[b]) for a, b in combinations(possible[i], 2))
                or any(_distinct_in_frame(entries[a], entries[b]) for a, b in combinations(choices, 2))):
            blocked.add(i)
            continue
        best = min(costs[i, j] for j in choices)
        close = [j for j in choices if costs[i, j] <= best+.075]
        if any((a, b) not in costs for a, b in combinations(close, 2)):
            blocked.add(i)
    clusters = {i: {i} for i in anchors}
    for cost, i, j in sorted((d, i, j) for (i, j), d in costs.items() if i < j):
        if i in blocked or j in blocked or clusters[i] is clusters[j]:
            continue
        if not all((a, b) in costs for a in clusters[i] for b in clusters[j]):
            continue
        merged = clusters[i] | clusters[j]
        for m in merged:
            clusters[m] = merged
    result = {}
    for i, entry in enumerate(entries):
        peers = clusters[i] - {i}
        if peers:
            same = all((entry.batch, entry.track) == (entries[j].batch, entries[j].track)
                       or entries[j].event in entry.witnessed for j in peers)
            printed = not same and all(_matching_print(entry, entries[j]) for j in peers)
            result[entry.event] = dict(group="g-"+entries[min(clusters[i])].event,
                                       reason="same_track" if same else "kit_print" if printed else "multi_frame",
                                       distance=round(max(costs[i, j] for j in peers), 3))
        else:
            single = ("track_disagreement" if entry.requires_registration else
                      "person_overlap" if entry.ownership and entry.ownership.ambiguous else
                      "ambiguous_identity" if entry.mark_conflict else
                      "unclear_kit" if entry.direct_only else "unpaired")
            result[entry.event] = dict(group=None, reason="ambiguous_identity" if i in blocked else single)
    return result


def _comparable(item: Entry, event: dict) -> bool:
    """Tie a comparison to the final visible release. Discard superseded evidence."""
    shot = event.get("shooter") or {}
    who = event.get("identity") or {}
    release = shot.get("release") or {}
    diag = shot.get("diagnostics") or {}
    if (event.get("result") != "likely" or event.get("conflicts") or who.get("group")
            or who.get("reason") != "unpaired" or shot.get("reason") != "suggested"
            or release.get("method") or not shot.get("has_consensus")
            or shot.get("print_conflict") or shot.get("print_frames")
            or diag.get("arrivals") != 1 or diag.get("disputed_hold") or diag.get("competing_ball")
            or (item.event, item.pts, item.epoch, item.hoop, item.batch, item.track) !=
            (event.get("id"), event.get("pts"), event.get("epoch"), event.get("hoop"),
             shot.get("batch"), release.get("track"))):
        return False
    t = release.get("pts")
    if (t not in item.bodies or t not in item.span or t >= item.pts
            or release.get("box") != item.bodies[t].rounded()
            or len({p for p in release.get("coupled", ()) if p < t}) < 3
            or len({p for p in release.get("departed", ()) if t < p < item.pts}) < 3):
        return False
    owner = item.ownership
    if (not owner or owner.ambiguous or owner.hold is None or owner.away is None
            or owner.evidence != shot.get("ownership")):
        return False
    held = {p for p in owner.evidence.get("hold", ()) if p < t}
    away = {p for p in owner.evidence.get("away", ()) if t <= p < item.pts}
    if len(held) < 4 or len(away) < 2 or max(away) <= t:
        return False
    refs = item.references
    frames = shot.get("appearance") or ()
    if (item.direct_only or item.early or item.marking or item.mark_conflict
            or item.requires_registration or not item.peers or not item.rivals
            or len(set(refs)) < 6 or len(set(refs)) != len(refs) or len(item.style.frames) != len(refs)
            or refs != tuple(shot.get("references") or ()) or not item.bodies.keys() >= set(refs)
            or len({f["pts"] for f in frames}) < 3
            or any(f["pts"] not in item.bodies or item.bodies[f["pts"]].rounded() != f["box"] for f in frames)):
        return False
    if item.after_entry:
        return (len(item.after_entry) == 2 and bool(shot.get("edge")) and min(refs) > t
                and tuple(f["pts"] for f in frames) == refs)
    return not shot.get("edge") and min(refs) < t


def _kit_pair(a: Entry, b: Entry) -> bool:
    """Each time block must stand on its own, including both views after a frame edge."""
    if (a.batch == b.batch or a.epoch == b.epoch or _distinct_in_frame(a, b)
            or _known_distinct(a, b) or distance(a.style.vector, b.style.vector) > .36
            or a.ownership.contradicts(b.ownership)):
        return False
    for x in (a.style, *a.after_entry):
        for y in (b.style, *b.after_entry):
            gap = x.compare(y)
            if (gap > .36 or any(distance(s.vector, r) < gap+.06
                                 for s in (x, y) for r in (*a.rivals, *b.rivals))
                    or not x.stable(y, .38) or not y.stable(x, .38)
                    or _roster(replace(a, style=x), replace(b, style=y)) is None):
                return False
    return True


def kit_comparisons(entries: list[Entry], events: dict[str, dict]) -> list[list[str]]:
    """Only offer isolated, mutually consistent sets for manual comparison. Never name or group."""
    eligible = [a for a in entries if _comparable(a, events.get(a.event, {}))]
    if len(eligible) < 3:
        return []
    peers = {a.event: {a.event} for a in eligible}
    for a, b in combinations(eligible, 2):
        if _kit_pair(a, b):
            peers[a.event].add(b.event)
            peers[b.event].add(a.event)
    result = []
    for key, cluster in peers.items():
        if (3 <= len(cluster) <= 6 and key == min(cluster)
                and all(peers[uid] == cluster for uid in cluster)):
            result.append(sorted(cluster, key=lambda uid: events[uid]["pts"]))
    return result
