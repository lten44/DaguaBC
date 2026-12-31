"""Local release analysis. Decode overlapping play windows once per registered hoop."""
from __future__ import annotations

from collections import defaultdict
from math import sqrt
from time import perf_counter

from . import (arm_lift, ball_replay, jump_ball, kit_link, kit_repeat, launch_trace, layup, net_turn, palm_lift, reach,
               registered_kit, release_check, release_view, shirt_path, sleeve_transfer, uncover, wrist_flight)
from .airborne import reobserve
from .appearance import consensus, describe, sample
from .cadence import original_track, scoped, supplement as supplement_cadence, verify as verify_cadence
from .contact import challenge
from .continuity import Anchor, continuity, eligible
from .early import before_cover
from .edge import verify_entry
from .events import Ball
from .flight import Localization, arcs, localize, separate_exit
from .groups import candidate, conflicting_prints, group, kit_comparisons, trusted_span
from .hold import needs_check, recheck
from .lift import recover
from .media import Tools, Video, frames
from .ownership import (audit as audit_ownership, contested_lift, foreground_conflict, hidden_owner,
                        screen_weak_contact)
from .scan import Progress, _at
from . import shot_order
from .time_guard import stationary
from .tracks import Person, Scene, Tracks, associate
from .vision import Box, Detector, unique
from .vision import is_repeat as _repeat


def views(w: int, h: int):
    span = min(w, max(round(w*.61), round(h*.95)))
    for x in sorted({0, w-span}):
        yield x, 0, x+span, h


def observe(model: Detector, tools: Tools, video: Video, history, lo, hi,
            *, check=lambda f: None, interval_ms=31, tiled=True, repeated: list[int] | None = None,
            people_only=False, existing=None, inspect=None, gallery=None):
    """Ball and body boxes use the same frame and global source coordinate plane."""
    scenes = []
    prior = None
    reader = getattr(tools, "full_reader", None) or frames
    for i, frame in enumerate(reader(tools, video, lo, hi, width=1536, interval_ms=interval_ms)):
        t = frame.pts
        if i % 4 == 0:
            check((t-lo)/(hi-lo))
        # Keep source clocks. A long freeze must remain a gap, not a set of
        # independent hold samples or a reason to speed up the subsequent ball.
        if prior is not None and _repeat(prior, frame.image):
            if repeated is not None:
                repeated.append(t)
            continue
        prior = frame.image
        if inspect:
            inspect(frame)
        if existing and t in existing:
            scenes.append(existing[t])
            continue
        h, w = frame.image.shape[:2]
        sx, sy = video.width/w, video.height/h
        found, players = [], []
        for region in views(w, h) if tiled else [None]:
            x, _, right, _ = region or (0, 0, w, h)
            def intact(box: Box):
                return (not x or box.l > x+2) and (right == w or box.r < right-2)
            if not people_only:
                found.extend(b for b in model.objects(frame.image, region)[0] if intact(b))
            players.extend(b for b in model.persons(frame.image, region) if intact(b))
        people = [Person(p.box.scale(sx, sy), p.look, p.occlusion, p.marking)
                  for p in describe(frame.image, unique(players), print_rivals=None if people_only else players)]
        if gallery is not None:
            roster = kit_link.see(frame.image, t, people, sx, sy)
            if roster:
                gallery.append(roster)
        balls = [Ball(t, b.x*sx, b.y*sy, sqrt(b.w*sx*b.h*sy), b.conf) for b in unique(found)
                 if .48 <= b.w / b.h <= 2.1]
        rim = _at(history, t).rim(video.width, video.height)
        scenes.append(Scene(t, people, balls, rim))
    return scenes


def work_list(game: dict, video: Video):
    segments = defaultdict(list)
    for e in game["events"]:
        if e.get("front_of_rim", {}).get("rivals"):
            # The path through the hoop cannot be assigned to either ball.
            continue
        projected = e.get("projection") and e["result"] == "likely"
        if e["result"] == "outside" or (e["conflicts"] and not projected) or (
                not e["path"] and not e.get("launch_probe")
                and e["reason"] not in ("motion_only", "central_motion")):
            continue
        segments[e["hoop"]].append(e)
    work, extra = [], []
    for h in game["hoops"]:
        if not h["competition_ready"]:
            continue
        stop = min([game["source"]["analysis_end"], h.get("verified", h["last"]) + video.ticks(451)] +
                   [r["pts"] for r in game["transitions"] if r["epoch"] > h["epoch"]])
        for e in segments[h["id"]]:
            target = e.get("shot_anchor", e["pts"])
            lo = max(h["start"], target - video.ticks(2540))
            hi = min(stop, target + video.ticks(215))
            for row in game["coverage"]:
                if row["end"] <= lo or row["start"] >= hi:
                    continue
                if row["state"] == "unassessed":
                    if row["end"] <= target:
                        lo = max(lo, row["end"])
                    else:
                        hi = min(hi, row["start"])
            if not lo <= target < hi:
                continue
            # A bounded batch also caps the lifetime of appearance descriptors.
            if e.get("launch_probe") and not e["path"]:
                extra.append([h, lo, hi, [e]])
                continue
            if (work and work[-1][0] is h and work[-1][2] >= lo and
                    (hi - work[-1][1])*video.base <= 12):
                work[-1][2] = max(work[-1][2], hi)
                work[-1][3].append(e)
            else:
                work.append([h, lo, hi, [e]])
    # A failed supplemental window must not change the batching, IDs or
    # temporal neighbours of any pre-existing forward/backward association.
    return work + extra


def reverse_tracks(scenes: list[Scene], base) -> Tracks:
    return associate([Scene(-s.pts, s.people, [], s.rim) for s in reversed(scenes)], base, joint=True)


def _evidence(z: Localization, tracks: Tracks, base, *, looks=None, event=None):
    action = dict(reason=z.reason, alternatives=[o.compact() for o in z.choices],
                  diagnostics=z.diagnostics, release=None, appearance=[], path=[p.compact() for p in z.path])
    chosen = z.selected
    if chosen is not None:
        action["release"] = chosen.compact()
        clean = sample(tracks, chosen.key, chosen.pts, base)
        action["appearance"] = [dict(pts=p.pts, box=p.box.rounded()) for p in clean]
        action["has_consensus"] = consensus(clean) is not None
        if looks is not None:
            looks[event] = shot_order.remember(action, clean, tracks.traces[chosen.key].points)
    return action


def _link(model, tools, video, history, a: Anchor, b: Anchor, check):
    during = observe(model, tools, video, history, a.scenes[-1].pts+1, b.scenes[0].pts,
                     interval_ms=65, people_only=True, check=check)
    chain = ([s for s in a.scenes if s.pts >= a.pts] + during +
             [s for s in b.scenes if s.pts <= b.pts])
    proof = continuity(chain, video.base, a.body, b.body)
    if proof:
        a.entry.witnessed.add(b.entry.event)
        b.entry.witnessed.add(a.entry.event)
        proof["from_event"] = a.entry.event
    return proof


def shooters(model: Detector, tools: Tools, video: Video, game: dict, *,
             progress: Progress = lambda stage, fraction: None):
    """Update an unreviewed analysis only. No naming or write to a review database."""
    started = perf_counter()
    previous = model.report()
    for e in game["events"]:
        e["shooter"] = dict(reason="insufficient_event" if model.people else "model_unavailable",
                            alternatives=[], release=None, appearance=[], path=[])
        e["identity"] = dict(group=None, reason="unknown")
    work = work_list(game, video) if model.people else []
    survey = kit_link.Survey(work)
    diagnostics = []
    entries = []
    registered_views = {}
    elevated = {}
    lifted = {}
    palm_scopes = {}
    jumps = {}
    review_times = {}
    looks = {}
    replay = {}
    clashes = defaultdict(set)
    prior = None
    for i, (h, lo, hi, events) in enumerate(work):
        def check(f):
            progress("players", (i+f)/len(work))
        history = [(t, Box(*coords)) for t, *coords in h["roi_updates"]]
        def read_native(start, stop, known):
            duplicates = []
            rows = observe(model, tools, video, history, start, stop, interval_ms=0, existing=known,
                           repeated=duplicates, check=lambda _: check(1.))
            return rows, duplicates
        repeated = []
        extra = dict(gallery=survey.gallery[i]) if i in survey.gallery else {}
        original = observe(model, tools, video, history, lo, hi, check=check, repeated=repeated, **extra)
        survey.collect(i, original)
        baseline = arcs(original, video.base)
        targets = [dict(e, pts=e["shot_anchor"]) if "shot_anchor" in e else e for e in events]
        merged, phases = supplement_cadence(observe, model, tools, video, history, original,
                                            targets, repeated, check, baseline=baseline)
        supplemental = len(events) == 1 and events[0].get("launch_probe") and not events[0]["path"]
        if not supplemental:
            clashes[h["epoch"]].update(conflicting_prints(merged))
        sparse = associate(original, video.base, joint=True)
        ordinary = None
        diagnostics.append(dict(hoop=h["id"], start=lo, end=hi, frames=len(original),
                                extra_frames=len(merged)-len(original), ball_tracks=len(baseline),
                                tracks=len(sparse.traces), low_links=sparse.low_links,
                                covered_frames=sum(bool(r.people) for r in original), repeated_pts=repeated,
                                events=[e["id"] for e in events]))
        for e in events:
            target = e.get("shot_anchor", e["pts"])
            phase = phases.get(e["id"])
            scenes = scoped(phase, original, merged)
            if scenes is original:
                tracks, shared = sparse, baseline
                if ordinary is None:
                    ordinary = associate(scenes, video.base), reverse_tracks(scenes, video.base)
                strict, reverse = ordinary
            else:
                tracks = associate(scenes, video.base, joint=True)
                strict = associate(scenes, video.base)
                reverse = reverse_tracks(scenes, video.base)
                shared = arcs(scenes, video.base)
            passage = e.get("passage", {})
            turning = bool(passage.get("mesh", {}).get("net_turn"))
            route = [Ball(*row) for row in (passage["approach"] if turning else e["path"])]
            flights = shared
            if e["result"] == "likely" and not e["conflicts"] and not e.get("projection"):
                flights = separate_exit(shared, scenes, target, video.base, route)
            z = localize(scenes, tracks, target, video.base, route=route, flights=flights)
            supported = flights
            detail = None
            measured = None
            missing_sky = []
            guard = None
            probe = e.get("launch_probe")
            traced = None
            if (probe and not phase and not e["conflicts"]
                    and (e["result"] == "review" or launch_trace.verified_swing(e))
                    and (not route or (z.reason == "no_departure" and not z.choices))):
                traced = launch_trace.follow(probe, scenes, set(repeated), video.base, flights,
                                             tracks, strict, reverse)
                if traced:
                    z, guard = traced
            if probe and not route and not traced:
                # The original ball-only query would not run the player pass.
                # Never fall back to a free association with a different visit.
                continue
            if e["result"] == "likely" and not traced:
                z, supported, detail = challenge(model, tools, video, scenes, tracks, target, route, flights, z)
                if not z.selected and detail is None and not repeated:
                    audit = reobserve(model, tools, video, scenes, tracks, target, route, flights, z)
                    if audit:
                        tested, extended, evidence = audit
                        guard = localize(scenes, strict, target, video.base, route=route, flights=extended)
                        if (len(guard.choices) == 1 and guard.selected and
                                guard.selected.pts == tested.selected.pts and
                                trusted_span(tracks, tested.selected, strict, guard.selected, reverse, video.base)):
                            z, supported, detail = tested, extended, evidence
                if not z.selected and not repeated and not e.get("conflicts"):
                    measured = recover(model, tools, video, scenes, tracks, strict, target, route, flights, z,
                                       read_native=read_native, missing_sky=missing_sky)
                    if measured:
                        z, release_guard, evidence = measured
                        if detail:
                            evidence["first_pass"] = detail
                        detail = evidence
            entry = None
            if turning:
                if z.selected:
                    entry = net_turn.incoming(route, z.selected.pts, z.path, target, video.base)
                if not entry:
                    action = _evidence(z, tracks, video.base)
                    action.update(batch=i, release=None, appearance=[], entry_unverified=True)
                    if z.selected:
                        action.update(reason="missing_route", review_pts=z.selected.pts)
                        action.pop("has_consensus", None)
                    e["shooter"] = action
                    continue
            if (not phase and not measured and not traced and uncover.eligible(e, z)
                    and (detail is None or detail.get("stage") == "rejected" and not detail.get("patch_pts"))):
                peer = localize(scenes, strict, target, video.base, route=route, flights=flights)
                proposal = uncover.verify(tools, video, scenes, tracks, strict, reverse, e, z, peer,
                                          lambda: check(1.))
                if proposal:
                    elevated[e["id"]] = proposal
            stable = (not phase and not measured and not traced and h.get("competition_ready")
                      and not h.get("conflicts") and not h.get("rim_checks"))
            still = stable and h["epoch"] not in game.get("moving_epochs", ())
            lift_peer = None
            if stable and detail is None and arm_lift.eligible(e, z):
                lift_peer = localize(scenes, strict, target, video.base, route=route, flights=flights)
                if arm_lift.eligible(e, lift_peer):
                    proposal = arm_lift.verify(tools, video, scenes, tracks, strict, reverse,
                                               flights, e, lambda: check(1.))
                    if proposal:
                        lifted[e["id"]] = proposal
            if (stable and detail is None and e["id"] not in elevated and e["id"] not in lifted
                    and release_check.eligible(e, z)):
                # A remote shift does not invalidate later, explicitly registered segments.
                # Limit this exception to a measured passage with a fresh sleeve check.
                local = None if still else stationary(game, h, lo, hi, video.base)
                if still or local:
                    proposal = release_check.verify(model, tools, video, scenes, tracks, strict, reverse,
                                                    flights, e, z, repeated, lambda: check(1.))
                    if proposal:
                        if local:
                            proposal[1]["stationary"] = local
                        lifted[e["id"]] = proposal
            if (stable and not repeated and e["id"] not in elevated and e["id"] not in lifted
                    and e.get("reason") == "observed_descent" and arm_lift.eligible(e, z)
                    and (detail is None or detail.get("stage") == "rejected"
                         and detail.get("baseline") == "no_departure" and detail.get("patch_pts") == [])):
                # A remote camera shift must not erase a locally measured lift.
                # Never carry this exception into the other release methods.
                palm_lock = None if still else stationary(game, h, lo, hi, video.base)
                if (still or palm_lock) and lift_peer is None:
                    lift_peer = localize(scenes, strict, target, video.base, route=route, flights=flights)
                if (still or palm_lock) and arm_lift.eligible(e, lift_peer):
                    proposal = palm_lift.verify(tools, video, scenes, tracks, strict, reverse,
                                                flights, e, lambda: check(1.))
                    if proposal:
                        if palm_lock:
                            proposal[1]["stationary"] = palm_lock
                        lifted[e["id"]] = proposal
                        palm_scopes[e["id"]] = (history, scenes)
            if (missing_sky and still and not repeated and detail is None and
                    e["id"] not in elevated and e["id"] not in lifted and lift_peer is not None and
                    arm_lift.eligible(e, lift_peer) and arm_lift.eligible(e, z) and
                    not any(u.diagnostics.get("disputed_hold") for u in (z, lift_peer))):
                proposal = jump_ball.verify(model, tools, video, scenes, flights, e,
                                            missing_sky, lambda: check(1.))
                if proposal:
                    jumps[e["id"]] = proposal
            if (still and not repeated and detail is None and lift_peer is not None and
                    e["id"] not in elevated and e["id"] not in lifted and e["id"] not in jumps and
                    all(arm_lift.eligible(e, u) and (u.diagnostics.get("disputed_hold") or
                        u.diagnostics.get("occluded_body")) for u in (z, lift_peer))):
                wrist = wrist_flight.verify(model, tools, video, scenes, flights, e, lambda: check(1.))
                if wrist:
                    tick, position = wrist
                    review_times[e["id"]] = tick
                    if position:
                        jumps[e["id"]] = position
            if (stable and e["id"] not in elevated and e["id"] not in lifted and e["id"] not in jumps
                    and e["id"] not in review_times and layup.eligible(e, z)
                    and (detail is None or detail.get("stage") == "rejected"
                         and detail.get("baseline") == "no_departure" and detail.get("patch_pts") == [])
                    and not any(o is not e and abs(o["pts"]-target)*video.base < .70 for o in game["events"])):
                if lift_peer is None:
                    lift_peer = localize(scenes, strict, target, video.base, route=route, flights=flights)
                if layup.eligible(e, lift_peer):
                    result = layup.verify(model, tools, video, scenes, flights, e, (tracks, strict, reverse),
                                          repeated, game.get("motion_intervals", ()), lambda: check(1.))
                    if result:
                        tick, position = result
                        review_times[e["id"]] = tick
                        if position:
                            jumps[e["id"]] = position
            action = _evidence(z, tracks, video.base, looks=looks, event=e["id"])
            action["batch"] = i
            if entry:
                action["verified_approach"] = entry
            if traced:
                action["first_impact"] = probe["contact"]
            if flights is not shared:
                action["matched_exit"] = sorted(t for f in flights for t in f.exit_pts)
            if phase:
                action["phases"] = phase.evidence()
            if detail is not None:
                action["challenge"] = detail
                if detail.get("stage") == "contested_launch":
                    action["review_pts"] = detail["review_pts"]
            e["shooter"] = action
            if (not phase and not measured and not traced and not z.selected
                    and z.reason in {"no_departure", "weak_departure"}
                    and not action.get("review_pts") and z.diagnostics.get("arrivals") == 1
                    and not z.diagnostics.get("competing_ball") and not turning):
                point = ball_replay.locate(e, scenes, flights, video.base, game.get("motion_intervals", ()))
                if point:
                    replay[e["id"]] = point
            if e.get("projection"):
                e["identity"]["reason"] = "hoop_check"
                continue
            if z.selected:
                if not measured:
                    if not traced:
                        guard = localize(scenes, strict, target, video.base, route=route, flights=supported)
                    release_guard = guard.selected
                initial = {}
                trusted = trusted_span(tracks, z.selected, strict, release_guard, reverse, video.base,
                                       diagnostic=initial)
                if not measured and guard is not None:
                    initial["guard_localization"] = dict(reason=guard.reason, choices=len(guard.choices))
                action["initial_span_diagnostic"] = initial
                if measured and release_guard and needs_check(z.selected, detail, video.base):
                    verification = recheck(observe, model, tools, video, history, scenes, tracks,
                                           z.selected, detail)
                    if verification is None:
                        trusted = frozenset()
                    else:
                        z.selected, trusted, detail["native_hold"] = verification
                        action["release"] = z.selected.compact()
                        action["alternatives"] = [action["release"]]
                if measured and not trusted:
                    detail["position_only"] = True
                if phase:
                    problem = verify_cadence(phase, scenes, tracks, z.selected, target, route, video.base)
                    if problem:
                        action["phases"]["reason"] = problem
                        action["review_pts"] = z.selected.pts
                        action.update(reason="competing_people" if problem in ("rival_phase", "different_release")
                                      else "weak_departure", release=None, appearance=[])
                        e["identity"]["reason"] = "track_disagreement"
                        continue
                # Agreement of three body tracks does not imply possession.
                # Never let a vetoed position reach the gallery, grouping or crop.
                if (not measured and not phase and not traced and detail is None
                        and 0 <= z.selected.ball < len(supported)):
                    conflict = foreground_conflict(scenes, tracks, strict, reverse, z.selected,
                                                   supported[z.selected.ball], trusted, video.base,
                                                   video.width, video.height)
                    if conflict:
                        action.update(reason="competing_people", review_pts=z.selected.pts, release=None,
                                      appearance=[], references=[], has_consensus=False,
                                      ownership=dict(depth_conflict=conflict))
                        e["identity"]["reason"] = "person_overlap"
                        if (h.get("competition_ready") and not h.get("conflicts") and not h.get("rim_checks")
                                and h["epoch"] not in game.get("moving_epochs", ())
                                and z.diagnostics.get("arrivals") == 1 and not z.diagnostics.get("competing_ball")
                                and len(z.choices) == 1 and len(conflict["others"]) == 1):
                            rear = sleeve_transfer.verify(tools, video, e, scenes, tracks, strict, reverse,
                                                          z.selected, conflict, supported, repeated,
                                                          lambda: check(1.))
                            if rear:
                                lifted[e["id"]] = rear
                        continue
                item, reason = candidate(e, i, tracks, z.selected, video.base, trusted=trusted,
                                         allow_direct=e["result"] == "likely")
                if (reason == "unclear_kit" and not item and e["result"] == "likely" and
                        not repeated and not e["conflicts"] and len(z.choices) == 1 and
                        not (detail and detail.get("position_only")) and
                        not any(z.diagnostics.get(k) for k in ("disputed_hold", "competing_ball"))):
                    entered = verify_entry(tools, video, tracks, z.selected, trusted)
                    if entered:
                        action["edge"] = entered.evidence
                        item, reason = candidate(e, i, tracks, z.selected, video.base, trusted=trusted,
                                                 allow_direct=True, entry=entered)
                        if item:
                            trace = tracks.traces[z.selected.key].points
                            action["appearance"] = [dict(pts=t, box=trace[t].box.rounded())
                                                    for t in item.references]
                            action["has_consensus"] = True
                if (reason == "track_disagreement" and e["result"] == "likely" and detail is None and guard
                        and len(z.choices) == len(guard.choices) == 1):
                    proof = before_cover(scenes, tracks, strict, z.selected, release_guard,
                                         supported[z.selected.ball], video.base)
                    if proof:
                        checked, span, forecast = proof
                        alternate, why = candidate(e, i, tracks, checked, video.base, trusted=span, early=True)
                        if alternate:
                            item, reason, trusted = alternate, why, span
                            action["pre_cover"] = forecast
                if phase and item:
                    original_key = original_track(phase, sparse, tracks, z.selected, trusted)
                    action["phases"]["original_track"] = original_key
                    if original_key is None:
                        item, reason = None, "track_disagreement"
                    else:
                        # The grouping pass uses the original batch namespace.
                        # Preserve simultaneous-body exclusions from both passes.
                        original_points = sparse.traces[original_key].points
                        item.track = original_key
                        item.span = item.span.union(original_points)
                        item.bodies.update((t, body.box) for t, body in original_points.items())
                action["consistent_frames"] = len(trusted)
                action["references"] = list(item.references) if item else []
                monitor = None
                if (not repeated and not traced and not phase and not turning
                        and (item and not item.early and not item.after_entry and not item.direct_only
                             or not item and not trusted and not measured and detail is None
                             and 0 <= z.selected.ball < len(supported))):
                    monitor = registered_kit.prepare(game, h, e, z, guard, scenes, tracks, strict, reverse,
                                                     initial, video.base, lambda t: _at(history, t), item)
                check_owner = audit_ownership(model, tools, video, tracks, z.selected, trusted,
                                              monitor=monitor)
                obscured = hidden_owner(scenes, tracks, z.selected, z.path, video.base)
                if (not obscured and not item and not trusted and not measured
                        and not phase and not traced and detail is None):
                    contest = contested_lift(scenes, tracks, strict, reverse, z.selected,
                                             release_guard, z.path, video.base)
                    if contest:
                        obscured = dict(contested_lift=contest)
                if obscured:
                    check_owner.evidence["hidden_owner"] = obscured
                action["ownership"] = check_owner.evidence
                if (i in survey.gallery and not item and not check_owner.ambiguous
                        and not phase and not measured and not traced and detail is None):
                    survey.direct[e["id"]] = kit_link.certify(z, guard, tracks, strict, reverse)
                if traced and (check_owner.ambiguous or check_owner.hold is None or check_owner.away is None):
                    action.update(reason="competing_people", release=None, appearance=[], review_pts=z.selected.pts)
                    e["identity"]["reason"] = "person_overlap"
                    continue
                if check_owner.ambiguous:
                    reason = "person_overlap"
                    # Preserve the raw alternatives for diagnostics. A merged
                    # body cannot provide a safe automatic portrait centre.
                    if check_owner.evidence["split"] or obscured:
                        action.update(reason="competing_people", release=None, appearance=[])
                        action["review_pts"] = (z.selected.pts if obscured else
                                                check_owner.evidence["split"][0]["pts"])
                        if (not item and not phase and not measured and not traced and detail is None
                                and reach.eligible(e, z, guard, check_owner.evidence)):
                            proposal = reach.verify(model, tools, video, scenes, z, e, lambda: check(1.))
                            if proposal:
                                elevated[e["id"]] = proposal
                if monitor and not check_owner.ambiguous:
                    observed = monitor.summarize(check_owner, tracks, video.base)
                    if observed and monitor.passage and observed.flow:
                        cross = monitor.passage
                        # Re-run the foreground veto on the entire path. An
                        # initially empty trusted span could not have done so.
                        depth = foreground_conflict(scenes, tracks, strict, reverse, z.selected,
                                                    supported[z.selected.ball], cross.common | cross.disputed,
                                                    video.base, video.width, video.height)
                        if not depth:
                            item, reason = candidate(e, i, tracks, z.selected, video.base,
                                                     trusted=cross.common, excluded=cross.disputed)
                        else:
                            check_owner.evidence["passage_blocked"] = depth
                    if observed and item:
                        registered_views[e["id"]] = observed
                if item:
                    item.ownership = check_owner
                    if supplemental and item.marking:
                        # A rejected extra window cannot silently veto an old group.
                        item.mark_conflict |= item.marking.code in conflicting_prints(merged)
                    entries.append(item)
                    if item.marking:
                        action["print_frames"] = list(item.marking.frames)
                        action["print_conflict"] = item.mark_conflict
                    if (e["result"] == "likely" and scenes and not item.requires_registration
                            and not item.early and not item.after_entry
                            and not check_owner.ambiguous):
                        body = tracks.at[z.selected.pts][z.selected.key]
                        current = Anchor(item, h["id"], z.selected.pts, body, scenes)
                        if prior and eligible(prior, current, game["coverage"], video.base):
                            proof = _link(model, tools, video, history, prior, current, lambda _: check(1.))
                            if proof:
                                action["continuous_path"] = proof
                        prior = current
                e["identity"]["reason"] = reason
    duplicated = launch_trace.unique_releases(game["events"], video.base)
    if duplicated:
        entries = [entry for entry in entries if entry.event not in duplicated]
        for e in game["events"]:
            if e["id"] in duplicated:
                e["shooter"].update(reason="competing_ball", release=None, appearance=[], references=[])
                e["identity"]["reason"] = "unknown"
    for entry in entries:
        if entry.marking and entry.marking.code in clashes[entry.epoch]:
            entry.mark_conflict = True
    progress("grouping", 0.)
    read = release_view.reader(tools, video, lambda: progress("grouping", 0.))
    pairs = registered_kit.links(game, entries, registered_views, video.base, read)
    groups = group(entries, registered=pairs)
    by_id = {e["id"]: e for e in game["events"]}
    for (a, b), proof in pairs.items():
        if groups[a]["group"] and groups[a]["group"] == groups[b]["group"]:
            for key, other in ((a, b), (b, a)):
                by_id[key]["shooter"].setdefault("registered_kit", []).append(dict(peer=other, **proof))
    conflicts = {entry.event for entry in entries if entry.mark_conflict}
    for e in game["events"]:
        if e["id"] in groups:
            e["identity"] = groups[e["id"]]
            if e["id"] in conflicts:
                e["shooter"]["print_conflict"] = True
    # A corrected position never enters the track gallery. The separate
    # garment test must establish its own chain of possession and competitors.
    reach.apply(game["events"], elevated, video.base)
    # A lift alone is not an identity. Verify a continuous walk or an
    # independent multi-view comparison with measured losses and rivals.
    reach.apply(game["events"], lifted, video.base)
    survey.evaluate(game, tools, video, lambda: progress("grouping", 0.), entries)
    if len(lifted) >= 2:
        shirt_path.assign(game, tools, video, lambda: progress("grouping", 0.))
    if len(palm_scopes) >= 2:
        def fill(history, lo, hi, repeats, interval):
            return observe(model, tools, video, history, lo, hi, interval_ms=interval, people_only=True,
                           repeated=repeats, check=lambda _: progress("grouping", 0.))
        kit_repeat.assign(game, tools, video, palm_scopes, fill, lambda: progress("grouping", 0.))
    # A newly recovered sleeve can suggest where to look, never a name or group.
    reach.apply(game["events"], jumps, video.base)
    for e in game["events"]:
        action = e["shooter"] = screen_weak_contact(e, video.base)["shooter"]
        if (e["id"] in review_times and not action.get("release") and action["reason"] == "no_departure"
                and not e["identity"].get("group")):
            action.setdefault("review_pts", review_times[e["id"]])
        if (e["id"] in replay and e["result"] == "likely" and not e["conflicts"]
                and not action.get("release") and "review_pts" not in action
                and not e["identity"].get("group")):
            action["ball_replay"] = replay[e["id"]]
    game["shot_neighbors"] = shot_order.neighbors(game["events"], looks, video.base)
    game["kit_comparisons"] = kit_comparisons(entries, by_id)
    report = model.report()
    for key in ("ball_calls", "person_calls"):
        game["detector"][key] += report[key]-previous[key]
    for key in ("provider", "person_provider", "fallback", "person_load_error", "fixed_providers", "dynamic_fallback"):
        if key in report:
            game["detector"][key] = report[key]
    game["player_windows"] = diagnostics
    game["seconds"]["players"] = round(perf_counter()-started, 3)
    progress("grouping", 1.)
    video.check()
    return game
