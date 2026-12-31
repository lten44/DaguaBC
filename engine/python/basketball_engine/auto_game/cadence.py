"""Preserve both native sampling phases for unresolved high flights.

Choose windows using the original ball observations, before scoring any
players. No most-favourable-window selection, voting or interpolation.
"""
from __future__ import annotations

from dataclasses import dataclass

from .events import Ball
from .flight import arcs, localize, separate_exit
from .tracks import associate


@dataclass(frozen=True)
class Phases:
    first: frozenset[int]
    second: frozenset[int]
    reason: str = ""
    repeated: tuple[int, ...] = ()

    def evidence(self):
        return dict(first=sorted(self.first), second=sorted(self.second),
                    reason=self.reason, repeated=list(self.repeated))


def _requested(event, flights, base):
    if event["result"] != "likely" or event["conflicts"] or event.get("projection"):
        return False
    times = [p[0] for p in event["path"]]
    if sum(15 <= (b-a)*base*1000 <= 26 for a, b in zip(times, times[1:])) < 4:
        return False
    # Missing observations while the ball is still high and coming down.
    for flight in flights:
        points = flight.points
        last = points[-1]
        if (len(points) >= 9 and 180 <= (event["pts"]-last.pts)*base*1000 <= 1050 and
                last.y < -1.7 and abs(last.x) > 1 and last.y-points[-3].y > .12 and
                abs(points[-3].x) > abs(last.x)):
            return True
    return False


def supplement(observe, model, tools, video, history, scenes, events, repeated, check, *, baseline=None):
    base = video.base
    if repeated or len(scenes) < 15 or not any(e["result"] == "likely" for e in events):
        return scenes, {}
    if baseline is None:
        baseline = arcs(scenes, base)
    requests = [e for e in events if _requested(e, baseline, base)]
    if not requests:
        return scenes, {}
    known = {s.pts: s for s in scenes}
    merged, audits = known.copy(), {}
    for event in requests:
        target = event["pts"]
        window = frozenset(t for t in known if -2540 <= (t-target)*base*1000 <= 215)
        if len(window) < 15:
            continue
        a, z = min(window), max(window)
        duplicate = []
        result = observe(model, tools, video, history, a, z+1, interval_ms=15, existing=merged,
                         repeated=duplicate, check=lambda _: check(1.))
        stamps = {s.pts for s in result}
        other = frozenset(stamps-window)
        reason = ""
        if duplicate or len(result) != len(stamps) or not window.issubset(stamps):
            reason = "duplicate_or_missing"
        elif (not .78*len(window) <= len(other) <= 1.15*len(window) or
              any(not 15 <= (v.pts-u.pts)*base*1000 <= 26 for u, v in zip(result, result[1:]))):
            reason = "irregular_cadence"
        if not reason:
            merged.update((s.pts, s) for s in result)
        audits[event["id"]] = Phases(window, other, reason, tuple(duplicate))
    return [merged[t] for t in sorted(merged)], audits


def scoped(phase: Phases | None, original, merged):
    """Keep the decoding cache shared but prevent neighbouring ball or track evidence from leaking."""
    if not phase or phase.reason:
        return original
    allowed = {s.pts for s in original} | phase.second
    return [s for s in merged if s.pts in allowed]


def original_track(phase: Phases, sparse, dense, selected, trusted):
    """Resolve detector references on shared native frames. Track numbers are local to each pass."""
    trace = dense.traces[selected.key].points
    held = phase.first.intersection(selected.held, trusted)
    away = phase.first.intersection(selected.depart, trusted)
    if phase.reason or len(held) < 2 or len(away) < 2 or selected.pts not in trusted:
        return None
    common = sorted(set(trusted) & sparse.at.keys())
    if any(t not in trusted for t in phase.first if min(held) <= t <= max(away)):
        return None
    key = None
    for t in common:
        body = trace.get(t)
        matches = [k for k, person in sparse.at[t].items() if person is body]
        if (len(matches) != 1 or (key is not None and key != matches[0]) or
                (t, matches[0]) in sparse.ambiguous or (t, selected.key) in dense.ambiguous):
            return None
        key = matches[0]
    if key is not None:
        old = sparse.traces[key].points
        if any(trace[t] is not old[t] for t in trace.keys() & old.keys()):
            return None
    return key


def verify(phase, scenes, tracks, selected, target, route: list[Ball], base):
    """Both halves must support possession. Either half can disprove it."""
    if phase.reason:
        return phase.reason
    for primary, stamps in ((True, phase.first), (False, phase.second)):
        held = sorted(stamps.intersection(selected.held))
        away = sorted(stamps.intersection(selected.depart))
        if (len(held) < 2 or len(away) < 2 or (held[-1]-held[0])*base*1000 < 40
                or any(selected.key not in tracks.at[t] or (t, selected.key) in tracks.ambiguous
                       for t in [*held, *away])):
            return "insufficient_phase"
        # The original batch can contain an earlier competing approach outside
        # the bounded reread. Retain its full disproof power.
        part = [s for s in scenes if s.pts not in phase.second] if primary else [
            s for s in scenes if s.pts in stamps]
        flights = separate_exit(arcs(part, base), part, target, base, route)
        original = localize(part, associate(part, base, joint=True), target, base, route=route, flights=flights)
        if (original.reason in ("second_touch", "competing_people", "competing_ball") or
                original.diagnostics.get("competing_ball") or original.diagnostics.get("disputed_hold")):
            return "rival_phase"
        for proposal in original.choices:
            body = tracks.at[proposal.pts].get(selected.key)
            if (body is None or body.box.iou(proposal.box) < .72 or
                    abs(proposal.pts-selected.pts)*base*1000 > (60 if original.selected else 120)):
                return "different_release"
    return ""
