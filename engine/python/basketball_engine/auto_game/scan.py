"""Stream a selected source range, propose on both channels, then inspect native-frame windows."""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from functools import partial
from math import ceil, hypot
from statistics import median
from time import perf_counter
from typing import Callable

import numpy as np

from basketball_highlight.rim_check import MIN_RIM_WIDTH_PX
from p3.event_ledger import physical_event_id
from . import edge_net, rotation
from .activity import Crowd, by_hoop, intervals, participation, rapid
from .board import same_boards
from .court import Court, suggest_roles
from .decode import dense_window
from .disk import measure as measure_disk
from .events import Ball, Crossing, NetSignal, Seed, ball_seeds, crossings, gap_seeds, normalized, paths
from .layout import choices, positions, recommend, replay_prefixes
from .media import Tools, Video, frames
from . import (basket_pull, bounce, fast_exit, front_of_rim, lateral, launch_trace, net_review, net_swing, net_turn, outlet,
               relock, rim_gap, rim_roll, snag)
from .passage import NetWindow, check_delayed, reconcile, supplement
from .projection import resolve as verify_projections
from .reel import FirstLook
from .rim_structure import verify_passages
from .silhouette import PixelAudit
from .time_guard import before_terminal_loss, stationary
from .vision import Box, Detector

Progress = Callable[[str, float], None]
VERSION = "auto-game-100"


@dataclass
class Lane:
    rows: list[tuple[int, list[Ball]]] = field(default_factory=list)
    motion: NetSignal = field(default_factory=NetSignal)
    crowd: list[Crowd] = field(default_factory=list)
    roster: list[rotation.Roster] = field(default_factory=list)

    def proposals(self, video: Video) -> list[Seed]:
        primary = ball_seeds(paths(self.rows, video.base, gap=.21), video.base)
        return sorted(primary + gap_seeds(self.rows, video.base, primary) +
                      self.motion.seeds(video.base), key=lambda seed: (seed.pts, seed.channel))


def _usable(b: Box, w: int, h: int, source_w: int, *, pinned=False) -> bool:
    return (b.w * source_w / w >= MIN_RIM_WIDTH_PX and b.l > 1 and b.r < w-1
            and b.t > 0 and b.b < h and (pinned or b.conf >= .16))


def _coverage(rows: list, start: int, stop: int, state: str, epoch: int, ids: list[str]):
    if stop <= start:
        return
    if rows and (rows[-1]["end"] == start and rows[-1]["state"] == state and
                 rows[-1]["epoch"] == epoch and rows[-1]["hoops"] == ids):
        rows[-1]["end"] = stop
    else:
        rows.append(dict(start=start, end=stop, state=state, epoch=epoch, hoops=ids))


def _empty_picture(court, tools, video, coverage, progress):
    """Repeated blank pictures do not cut a manual clip into sub-second pieces.

    Only for a completely untracked analysis. Inspect even the native frames
    between detector samples. This can never join tracks or extend coverage.
    """
    if (court.all or not court.idle_pairs or video.width > 4096 or
            any(r["state"] == "sampled" for r in coverage)):
        return
    runs = []
    for t, old in sorted(court.idle_pairs.items()):
        if not runs or runs[-1][-1] != old:
            runs.append([old])
        runs[-1].append(t)
    for run in runs:
        boundaries = set(run)
        start = prior = None
        deltas = []
        valid = False
        for f in frames(tools, video, run[0], run[-1]+1, width=4096):
            if prior is not None:
                delta = f.pts-prior.pts
                valid &= (0 < delta*video.base*1000 <= 50 and np.array_equal(prior.image, f.image))
                deltas.append(delta)
            if f.pts in boundaries:
                if (valid and start == court.idle_pairs.get(f.pts) and len(deltas) >= 3 and
                        max(deltas) <= 1.5*median(deltas)):
                    court.unchanged.append(dict(start=start, pts=f.pts, frames=len(deltas)+1))
                start, valid, deltas = f.pts, True, []
                progress("scan", 1.)
            prior = f
    if not court.unchanged:
        return
    repeats = {r["pts"] for r in court.unchanged}
    retained, mapping = [], {0: 0}
    for boundary in court.transitions:
        if boundary["cause"] != "occluded" or boundary["pts"] not in repeats:
            retained.append(dict(boundary, epoch=len(retained)+1))
        mapping[boundary["epoch"]] = len(retained)
    for row in coverage:
        row["epoch"] = mapping[row["epoch"]]
    court.epoch = len(retained)
    court.moving = {mapping[n] for n in court.moving}
    court.transitions = retained


def sweep(model: Detector, tools: Tools, video: Video, lo: int, hi: int, progress: Progress, hint=None,
          first_look=None):
    court = Court(video.base, hint)
    lanes = defaultdict(Lane)
    coverage = []
    last = lo
    sample_crowd = bool(model.people) and (hi-lo)*video.base >= 12
    last_people = None
    activity_seconds = 0.
    last_epoch, live, count = 0, [], 0
    reader = getattr(tools, "full_reader", None) or frames
    for frame in reader(tools, video, lo, hi, interval_ms=56):
        t = frame.pts
        h, w = frame.image.shape[:2]
        active, _ = court.update(frame, model)
        # A long gap or an unverified transition cannot be covered by the preceding observation.
        until = min(t, last + video.ticks(125))
        if last_epoch != court.epoch:
            until = last
        _coverage(coverage, last, until, "sampled" if live else "no_lock", last_epoch, live)
        _coverage(coverage, until, t, "unassessed", last_epoch, [])
        live = []
        for hoop in active:
            box = hoop.box
            if not _usable(box, w, h, video.width, pinned=hoop.reference is not None):
                continue
            lane = lanes[hoop.key]
            rim = box.rim(w, h)
            lane.motion.observe(frame.image, t, rim, video.base)
            if not lane.rows or (t - lane.rows[-1][0]) * video.base >= .096:
                balls, _ = model.objects(frame.image, box.focus(w, h), size=320)
                lane.rows.append((t, normalized(t, balls, rim)))
            if hoop.reliable:
                live.append(hoop.key)
        if first_look is not None:
            shifting = bool(court.motion_intervals and court.motion_intervals[-1][1] == t)
            first_look.observe(frame, lanes, live, court.epoch, motion=shifting)
        if live and sample_crowd and (last_people is None or (t-last_people)*video.base >= .95):
            before = perf_counter()
            rims = {o.key: o.box.rim(w, h) for o in active if o.key in live}
            people = model.persons(frame.image)
            for key, snapshot in by_hoop(t, rims, people).items():
                lanes[key].crowd.append(snapshot)
                if len(rims) == 1:
                    lanes[key].roster.append(rotation.sample(
                        video.relative_ms(t), court.epoch, rims[key], frame.image, people))
            last_people = t
            activity_seconds += perf_counter()-before
        last, last_epoch = t, court.epoch
        count += 1
        if count % 10 == 1:
            progress("scan", (t - lo) / (hi - lo))
    until = min(hi, last + video.ticks(125))
    _coverage(coverage, last, until, "sampled" if live else "no_lock", last_epoch, live)
    _coverage(coverage, until, hi, "unassessed", last_epoch, [])
    if first_look is not None:
        first_look.finish()
    _empty_picture(court, tools, video, coverage, progress)
    progress("scan", 1.)
    return court, lanes, coverage, count, w, h, activity_seconds


def windows(seeds: list[Seed], video: Video, lo: int, hi: int):
    """Only the decoding work is coalesced. Each observed crossing keeps its own identity."""
    work = []
    for seed in sorted(seeds, key=lambda item: item.pts):
        start = max(lo, seed.pts - video.ticks(540))
        stop = min(hi, seed.pts + video.ticks(730))
        if seed.channel == "delayed":
            stop = min(hi, max(stop, seed.evidence[-1][0] + video.ticks(340)))
        elif seed.hold:
            stop = min(hi, stop+video.ticks(320),
                       max(stop, seed.hold["points"][-1][0]+video.ticks(310)))
        if stop <= start:
            continue
        if work and work[-1][1] >= start:
            work[-1][1] = max(stop, work[-1][1])
            work[-1][2].append(seed)
        else:
            work.append([start, stop, [seed]])
    return work


def _at(history, tick: int) -> Box:
    idx = bisect_right(history, tick, key=lambda item: item[0]) - 1
    if idx < 0:
        raise ValueError("No registration before this observation")
    return history[idx][1]


def _dense(model, tools, video, history, lo, hi, group, check, *, alternate=False, primary=None,
           rim_window=None, paired=None):
    area = [_at(history, lo)] + [b for p, b in history if lo < p < hi]
    rims = [b.rim(video.width, video.height) for b in area]
    x = max(0, int(min(u - 2.6*w for u, _, w in rims)))
    y = max(0, int(min(v - 2.6*w for _, v, w in rims)))
    r = min(video.width, ceil(max(u + 2.6*w for u, _, w in rims)))
    bot = min(video.height, ceil(max(v + 2.6*w for _, v, w in rims)))
    # A tight crop blown up to 512 pixels can erase detector continuity at
    # the net. Keep ~60 model pixels per rim width even if the camera pans.
    size = min(640, max(320, 32*round(1.85*max(r-x, bot-y)/median(b.w for b in area))))
    alternate_crop = (x, y, r-x, bot-y)
    if not alternate:
        y = max(0, int(min(b.y - 1.95*b.w for b in area)))
        bot = min(video.height, ceil(max(b.y + 3.1*b.w for b in area)))
        size = 512
    inputs = []
    audit = PixelAudit(group, video.base)
    def verify_step(step):
        check()
        return measure_disk(tools, video, lo, hi,
                            lambda t: _at(history, t).rim(video.width, video.height), step)

    net = NetWindow(video.base, primary, measure=verify_step if alternate else None)
    crop = (x, y, r-x, bot-y)
    if paired is None:
        stream = frames(tools, video, lo, hi, width=4096, crop=crop)
    else:
        stream = paired.secondary(crop) if alternate else paired.primary(crop, alternate_crop)
    for f in stream:
        if len(inputs) % 15 == 0:
            check()
        roi = _at(history, f.pts)
        balls, _ = model.objects(f.image, size=size)
        rim = roi.rim(video.width, video.height)
        local_rim = (rim[0] - x, rim[1] - y, rim[2])
        audit.observe(f.image, local_rim, f.pts)
        if rim_window is not None:
            rim_window.observe(f.pts, f.image, local_rim)
        obs = normalized(f.pts, [b.shift(x, y) for b in balls], rim)
        net.observe(f.image, local_rim, f.pts, obs)
        inputs.append((f.pts, obs))
    return (crossings(paths(inputs, video.base, gap=.15), video.base), inputs, audit.finish(), size,
            net.finish())


def _needs_alternate(group, candidates, base, witnesses=()) -> bool:
    if any(s.channel == "delayed" or s.hold for s in group):
        return True
    for c in candidates:
        if (c.reason == "edge_or_side" and
                sum(abs(p.x) < .28 and abs(p.y) < .19 for p in c.route) >= 2 and
                any(abs(p.x) < .8 and .54 < p.y < 1.2 for p in c.route) and
                not any(abs(w.transit.contact.pts-c.pts)*base < .32 for w in witnesses)):
            return True
    for seed in group:
        if seed.channel == "ball" and all(abs(p[2]) > .47 for p in seed.evidence):
            continue
        if not any(abs(c.pts-seed.pts)*base <= .36 for c in candidates):
            return True
    return any(c.reason in {"no_exit", "weak_observation", "weak_exit", "gap_or_reversal"} for c in candidates)


def _combine(primary: list[Crossing], alternate: list[Crossing], base):
    """Reconcile scales by shared measured ball positions, never just by time."""
    combined = list(primary)
    for candidate in alternate:
        near = [c for c in primary if abs(c.pts-candidate.pts)*base <= .19]
        same = [c for c in near if sum(
            p.pts == q.pts and hypot(p.x-q.x, p.y-q.y) < .27
            for p in c.route for q in candidate.route) >= 3]
        if len(same) == 1:
            first = same[0]
            original = combined[primary.index(first)]
            if original.result != candidate.result and "outside" in {original.result, candidate.result}:
                original.result, original.reason = "review", "scale_conflict"
            elif (original.reason in {"no_exit", "weak_exit", "weak_observation"} and
                  candidate.result == "likely"):
                combined[primary.index(first)] = candidate
            continue
        if near:
            for item in [*near, candidate]:
                item.result, item.reason = "review", "scale_conflict"
        combined.append(candidate)
    return sorted(combined, key=lambda c: (c.pts, c.track))


def link_proposals(seeds: list[Seed], observed: list[Crossing], video: Video):
    """Crossings come from one dense pass, never one winner per overlapping seed window."""
    evidence = [[] for _ in observed]
    extra: list[list[Seed]] = []
    for s in seeds:
        ranked = []
        for i, c in enumerate(observed):
            dt = abs(float((s.pts - c.pts) * video.base))
            if dt > (.27 if s.channel == "motion" else .46):
                continue
            if s.channel == "motion":
                ranked.append((dt, i))
            else:
                matches = [hypot(p.x - raw[1], p.y - raw[2]) for p in c.route for raw in s.evidence
                           if abs(p.pts - raw[0]) * video.base <= .055]
                if matches and min(matches) < .40:
                    ranked.append((dt + .1 * min(matches), i))
        ranked.sort()
        if ranked and (len(ranked) == 1 or ranked[1][0] - ranked[0][0] > .065):
            evidence[ranked[0][1]].append(s)
        else:
            # No shared trajectory yet. Only an independently verified passage
            # may attach a pure motion seed to a measured ball proposal later.
            extra.append([s])
    return [(c, ev) for c, ev in zip(observed, evidence)] + [(None, g) for g in extra]


def _event(video, source, hoop, history, crossing, support, nonce):
    pts = crossing.pts if crossing else support[0].pts
    box = _at(history, pts)
    channel = sorted({s.channel for s in support})
    key = f"t{pts}-r{crossing.track}" if crossing else f"t{pts}-s{nonce}"
    event_id = physical_event_id(source["source_id"], source, camera_epoch_id=f"c{hoop.epoch}",
                                 hoop_id=hoop.key, cluster_id=key)
    result = crossing.result if crossing else "review"
    reason = crossing.reason if crossing else "motion_only" if channel == ["motion"] else "no_crossing"
    if result == "likely" and (not video.square or not hoop.reliable or box.w < MIN_RIM_WIDTH_PX):
        reason = "unknown_geometry"
        result = "review"
    return dict(id=event_id, pts=pts, ms=video.relative_ms(pts), epoch=hoop.epoch,
                hoop=hoop.key, box=box.rounded(), channels=channel, result=result, reason=reason,
                cross_x=round(crossing.cross_x, 4) if crossing else None,
                path=[p.compact() for p in crossing.route] if crossing else [],
                seeds=[asdict(s) for s in support], phase="unknown", conflicts=[])


def _unlinked_event(video, source, hoop, history, witness, index):
    """A rescan may show a different passage than its trigger. Preserve both for review."""
    t = witness.transit
    path = [p.compact() for p in t.approach+t.dwell+t.exit]
    seed = Seed(t.contact.pts, "passage", path)
    event = _event(video, source, hoop, history, None, [seed], f"net{index}")
    event.update(reason="net_unlinked", pixels=[], passage=witness.evidence(), path=path)
    return event


def mark_competition(events, base):
    """Guard same-ball projections. Nearby *distinct* events remain distinct."""
    for i, a in enumerate(events):
        for b in events[i+1:]:
            if (b["pts"] - a["pts"]) * base > .28:
                break
            if a["epoch"] != b["epoch"]:
                continue
            abox, bbox = Box(*a["box"]), Box(*b["box"])
            if abox.distance(bbox) > 1.65 * max(abox.w, bbox.w):
                continue
            # Only a shared raw frame along the path can ground a same-hoop conflict.
            if a["hoop"] == b["hoop"]:
                shared = any(p[0] == q[0] and hypot(p[1] - q[1], p[2] - q[2]) < .3
                             for p in a["path"] for q in b["path"])
                if not shared and a["pts"] != b["pts"]:
                    continue
            for first, second in ((a, b), (b, a)):
                first["conflicts"].append(second["id"])
                first["result"] = "review"
                first["reason"] = "competing_hoop" if a["hoop"] != b["hoop"] else "competing_ball"


def scan(model: Detector, tools: Tools, video: Video, lo: int, hi: int, digest: str | Callable[[], str], *,
         progress: Progress = lambda stage, fraction: None, hint: dict | None = None,
         preview: Callable[[dict], None] | None = None):
    started = perf_counter()
    initial = model.report()
    options = {} if preview is None else {"first_look": FirstLook(video, lo, hi, preview)}
    court, lanes, coverage, count, w, h, activity_seconds = sweep(
        model, tools, video, lo, hi, progress, hint, **options)
    swept = perf_counter()
    if callable(digest):
        digest = digest()
    verified_source = perf_counter()
    source = dict(source_id="s" + digest[:24], revision_sha256=digest, stream_index=video.stream,
                  time_base=[video.base.numerator, video.base.denominator], start_pts=video.start,
                  end_pts=video.end, width=video.width, height=video.height,
                  display_calibrated=video.square, analysis_start=lo, analysis_end=hi)
    tasks, hoops, events, dense_records = [], [], [], []
    bounce_proofs, pull_proofs, rolls = [], [], []
    front_proofs, turn_proofs, swing_proofs = {}, [], []
    breaks = {e["epoch"] - 1: e["pts"] for e in court.transitions}
    raw_count = Counter()
    for hoop in court.all:
        seeds = lanes[hoop.key].proposals(video)
        if hoop.epoch not in court.moving:
            lane = lanes[hoop.key]
            for record in hoop.rescans:
                t = record["pts"]
                if not record["confirmed"] or any(abs(s.pts-t)*video.base < .54 for s in seeds):
                    continue
                probe = lane.motion.recheck(t, lane.rows, video.base)
                if probe:
                    seeds.append(probe)
            if hoop.reliable:
                seeds = lane.motion.with_holds(lane.rows, video.base, seeds)
            seeds.sort(key=lambda s: (s.pts, s.channel))
        if not hoop.reliable and not seeds and hoop.reference is None:
            continue
        raw_count.update(seed.channel for seed in seeds)
        hoop.visits = sum(s.channel in ("ball", "gap") for s in seeds)
        view = hoop.road_map(w, h, video.width, video.height)
        hoops.append(view)
        history = [(p, b.scale(video.width/w, video.height/h)) for p, b in hoop.history]
        end = min(hi, breaks.get(hoop.epoch, hi), hoop.verified + video.ticks(450) + 1)
        for a, z, group in windows(seeds, video, hoop.first, end):
            tasks.append((hoop, history, a, z, group))
    hoop_maps = {h["id"]: h for h in hoops}
    context = dict(coverage=coverage, source=source, transitions=court.transitions,
                   moving_epochs=court.moving, motion_intervals=getattr(court, "motion_intervals", None))
    paired_readings = {}
    for j, (hoop, history, a, z, group) in enumerate(tasks):
        def check():
            progress("verify", j / len(tasks))
        check()
        info = hoop_maps[hoop.key]
        inspectable = (video.square and hoop.reliable and info["competition_ready"]
                       and not info.get("conflicts") and not info.get("rim_checks"))
        stable = inspectable and hoop.epoch not in court.moving
        # Reuse primary pixels only. Neither a local lock nor a saved crop
        # authorizes other positive evidence in a moving camera epoch.
        view = front_of_rim.RimWindow() if inspectable else None
        # Never expose a disputed track to an affirmative recovery method.
        veto_view = view
        if (not view and video.square and hoop.reliable and info["competition_ready"]
                and hoop.epoch not in court.moving and before_terminal_loss(info, z, video.base)):
            veto_view = front_of_rim.RimWindow()

        pair = dense_window(tools, video, a, z)
        process = partial(_dense, paired=pair) if pair is not None else _dense

        def verify(alternate, primary=None):
            observed, inputs, profiles, size, witnesses = process(
                model, tools, video, history, a, z, group, check, alternate=alternate,
                primary=primary, rim_window=None if alternate else veto_view)
            dense_records.append(dict(hoop=hoop.key, start=a, end=z, frames=len(inputs),
                                      alternate=alternate, size=size, net_witnesses=len(witnesses),
                                      crossings=[dict(pts=c.pts, reason=c.reason, result=c.result) for c in observed],
                                      ball_observations=sum(len(points) for _, points in inputs),
                                      first_pts=inputs[0][0], last_pts=inputs[-1][0]))
            return observed, profiles, witnesses, inputs
        candidates, profiles, witnesses, rows = verify(False)
        other_rows = None
        second_net = []
        if _needs_alternate(group, candidates, video.base, witnesses):
            secondary, other_profiles, second_net, other_rows = verify(True, dict(rows))
            witnesses = check_delayed(witnesses, second_net, group, video.base)
            witnesses = supplement(witnesses, second_net, rows, video.base)
            if (not witnesses and len(second_net) == 1 and hoop.epoch not in court.moving
                    and hoop_maps[hoop.key]["competition_ready"] and not hoop_maps[hoop.key].get("conflicts")
                    and all(p["direction"] not in {"multiple", "side"} for readings in (profiles, other_profiles)
                            for p in readings.values())
                    and outlet.eligible(second_net[0].transit, rows, other_rows, candidates+secondary,
                                        group, video.base)):
                audit = {}
                extra = outlet.check(model, tools, video, a, z,
                                     lambda t: _at(history, t).rim(video.width, video.height),
                                     rows, other_rows, second_net[0], group, check, audit)
                dense_records[-1]["outlet"] = audit
                if extra:
                    witnesses.append(extra)
            offset = max((c.track for c in candidates), default=-1) + 1
            for c in secondary:
                c.track += offset
            candidates = _combine(candidates, secondary, video.base)
        batch = []
        for k, (cross, support) in enumerate(link_proposals(group, candidates, video)):
            e = _event(video, source, hoop, history, cross, support, k)
            e["pixels"] = [dict(pts=p, **profiles[p]) for p in sorted({s.pts for s in support})]
            directions = {row["direction"] for row in e["pixels"]}
            if e["result"] == "likely" and directions & {"side", "multiple"}:
                e.update(result="review", reason="pixel_conflict")
            elif not cross and "center" in directions:
                e.update(result="review", reason="central_motion")
            if e["result"] == "likely" and not any(
                    row["start"] <= e["pts"] < row["end"] and hoop.key in row["hoops"] for row in coverage):
                e.update(result="review", reason="unverified_interval")
            batch.append(e)
        unlinked = []
        # The native net grid stays fixed when the detected rim briefly
        # shrinks. Test a single existing path in that grid. Never combine
        # a new trigger, create another event or borrow the alternate's mesh.
        def rim_at(t):
            return _at(history, t).rim(video.width, video.height)

        if (not witnesses and video.square and hoop.reliable
                and lateral.eligible(batch, info, coverage, rows, rim_at, video.base)):
            if other_rows is None:
                secondary, other_profiles, second_net, other_rows = verify(True)
                dense_records[-1]["purpose"] = "fixed_grid"
            log = dict(pixel_witness=False)
            dense_records[-1]["fixed_grid"] = log
            if (len(secondary) == 1 and secondary[0].pts == batch[0]["pts"]
                    and secondary[0].reason == "edge_or_side"
                    and all(p["direction"] not in {"multiple", "side"} for p in other_profiles.values())):
                extra = lateral.check(batch[0], rows, other_rows, rim_at, tools, video, check, log)
                if extra:
                    witnesses.append(extra)
        exit_ready = (view is not None and not view.stop and not witnesses and not second_net
                      and len(candidates) == 1 and fast_exit.candidate(batch, rows, coverage, hoop.key))
        exit_lock = (fast_exit.local_lock(context, info, rows, batch[0]["pts"], video.base)
                     if exit_ready and not stable else None)
        if exit_ready and (stable or exit_lock):
            if other_rows is None:
                secondary, other_profiles, second_net, other_rows = verify(True, dict(rows))
                dense_records[-1]["purpose"] = "fast_exit"
            if (not second_net and len(secondary) == 1 and secondary[0].pts == batch[0]["pts"]
                    and secondary[0].reason == "edge_or_side"
                    and all(p["direction"] in {"unknown", "edge"} for p in other_profiles.values())):
                extra = fast_exit.check(batch[0], view.images, view.rims, rows, other_rows, video.base)
                if extra:
                    if exit_lock:
                        extra.mesh["fast_exit"]["stationary"] = exit_lock
                    witnesses.append(extra)
        if (stable and not witnesses and not second_net and other_rows
                and len(candidates) == len(secondary) == len(batch) == 1
                and secondary[0].reason == "observed_descent" and secondary[0].result == "likely"
                and all(p["direction"] in {"unknown", "center"} for p in other_profiles.values())):
            # Crossings remain as originally reported at each scale.
            extra = rim_gap.check(batch, rows, other_rows, rim_at, coverage, tools, video, check,
                                  extra_profiles=(*profiles.values(), *other_profiles.values()))
            if extra:
                witnesses.append(extra)
        pending = reconcile(batch, witnesses, video, info, coverage, unlinked=unlinked)
        if (not unlinked and len(witnesses) == 1 and other_rows and hoop.reliable
                and not any(p["direction"] in {"side", "multiple"} for p in other_profiles.values())):
            proof = None
            if hoop.epoch not in court.moving:
                proof = bounce.check_pair(pending, rows, other_rows, info, coverage, rim_at, tools, video, check)
            if proof:
                bounce_proofs.append(proof)
            elif (inspectable and len(second_net) == 1 and len(candidates) == len(secondary) == 1
                  and candidates[0].pts == secondary[0].pts
                  and all(c.result == "likely" and c.reason == "observed_descent"
                          for c in (candidates[0], secondary[0]))):
                lock = None if stable else stationary(context, info, a, z, video.base)
                if stable or lock:
                    roll = rim_roll.check_pair(pending, view, rows, other_rows, coverage, video.base)
                    if roll:
                        if lock:
                            roll[2]["stationary"] = lock
                        rolls.append(roll)
        if (not unlinked and not witnesses and not second_net and other_rows and hoop.reliable
                and len(pending) == 2 and len(secondary) == 1 and secondary[0].reason == "edge_or_side"
                and all(p["direction"] == "unknown" for p in other_profiles.values())):
            pulled = None
            if hoop.epoch not in court.moving and secondary[0].pts == pending[0]["pts"]:
                pulled = snag.check(pending, rows, other_rows, info, coverage, rim_at, tools, video, check)
            if not pulled and 0 < (pending[0]["pts"]-secondary[0].pts)*video.base <= .043:
                pulled = snag.check_registered(pending, rows, other_rows, info, context, rim_at, tools,
                                               video, check, alternate_pts=secondary[0].pts)
            if pulled:
                pull_proofs.append((*pending, pulled))
        # An internally repeated crossing gets its own corroboration pass.
        # Never add those measurements to the primary proposals or release search.
        if (stable and not (unlinked or witnesses or second_net)
                and net_turn.eligible(pending, candidates, video.base)):
            if other_rows is None:
                extra, readings, other_net, alternate = verify(True, dict(rows))
                dense_records[-1]["purpose"] = "net_turn"
            else:
                extra, readings, other_net, alternate = secondary, other_profiles, second_net, other_rows
            if (not extra and not other_net and readings
                    and all(p["direction"] == "unknown" for p in readings.values())):
                proof = net_turn.check(pending, rows, alternate, info, coverage, rim_at, tools, video, check)
                if proof:
                    turn_proofs.append(proof)
        if veto_view and not (unlinked or witnesses or second_net):
            for event in pending:
                proof = veto_view.inspect(event, rows, other_rows, video.base)
                if proof and view is None and proof.get("method") != "offset_drop":
                    continue
                if proof and not stable:
                    lock = veto_view.registered(context, info, a, z, event["pts"], video.base)
                    if not lock:
                        continue
                    proof["stationary"] = lock
                if proof:
                    front_proofs[event["id"]] = proof
        local = pending + [_unlinked_event(video, source, hoop, history, w, k) for k, w in enumerate(unlinked)]
        events.extend(local)
        if not hint and other_rows:
            for e in local:
                if e["reason"] in {"competing_ball", "net_unlinked"}:
                    paired_readings[e["id"]] = (rows, other_rows)
        # Schedule the physical check without depending on a person model.
        # The two callers may share inference but no release is used as a vote.
        if (not unlinked and video.square and info["competition_ready"]
                and not info.get("conflicts") and not info.get("rim_checks")):
            visit = launch_trace.nominate(pending, rows, video.base)
            if visit and launch_trace.stable(history, visit, coverage, video.base):
                people = getattr(model, "people", None)
                swing = (hoop.reliable and len(pending) == 1 and not candidates and not witnesses
                         and not second_net and net_swing.eligible(
                             visit, rows, info, coverage, hoop_maps, court.motion_intervals, video.base))
                if not people and not swing:
                    continue
                if other_rows is None:
                    secondary, other_profiles, second_net, other_rows = verify(True)
                    dense_records[-1]["purpose"] = "net_swing" if swing else "release"
                if (not any(c.result == "outside" for c in secondary)
                        and all(p["direction"] not in {"side", "multiple"} for p in other_profiles.values())):
                    probe = launch_trace.corroborate(visit, other_rows, video.base)
                    if probe and people:
                        visit.event["launch_probe"] = probe
                    if (swing and probe and not second_net and len(secondary) <= 1 and
                            all(c.reason == "competing_ball" and c.result == "review" and
                                abs(c.pts-visit.contact)*video.base <= .05 for c in secondary)
                            and all(p["direction"] == "unknown" for p in other_profiles.values())):
                        proof = net_swing.check(rows, other_rows, rim_at, probe, tools, video, check)
                        if proof:
                            swing_proofs.append((visit.event, proof))
    events.sort(key=lambda e: (e["pts"], e["hoop"], e["id"]))
    if len({e["id"] for e in events}) != len(events):
        raise ValueError("Ambiguous physical evidence IDs")
    direct = {e["id"] for e in events if e["result"] == "likely" and e["reason"] == "observed_descent"}
    mark_competition(events, video.base)
    verify_projections(events, hoop_maps, video, tools, model, court.moving, direct)
    if pull_proofs:
        events = snag.attach(events, pull_proofs, video.base)
    if turn_proofs:
        events = net_turn.attach(events, turn_proofs, video.base)
    for event, proof in swing_proofs:
        net_swing.attach(event, events, proof, video.base)
    verify_passages(events, hoop_maps, video)
    if bounce_proofs:
        events = bounce.attach(events, bounce_proofs, video.base)
    if rolls:
        events = rim_roll.attach(events, rolls, video.base)
    front_of_rim.apply(events, front_proofs, video.base)

    def recheck():
        progress("verify", len(tasks)/(len(tasks)+1))

    basket_pull.recover(events, hoop_maps, context, video, tools, recheck)
    events = net_review.recover(events, hoop_maps, context, video, tools, recheck)
    fold_probes = net_review.probe_empty(events, hoop_maps, lanes, context, video, tools, recheck)
    if not hint:
        fold_probes.extend(net_review.complete_lifts(events, hoop_maps, lanes, context, video, tools, recheck))
        events = net_review.confirm_pairs(events, hoop_maps, paired_readings, context, video, tools, recheck)
        net_review.confirm_threads(events, hoop_maps, context, video, tools, recheck)
        fold_probes.extend(net_review.probe_brief(events, hoop_maps, lanes, context, video, tools, recheck))
        net_review.screen_fronts(events, hoop_maps, context, video, tools, recheck)
    for event in events:
        if event.get("launch_probe") and not launch_trace.isolated(event, events, video.base):
            del event["launch_probe"]
        if (event["channels"] == ["occlusion"] and not event.get("passage")
                and not event["conflicts"] and event["result"] != "outside"):
            event.update(result="review", reason="occluded_rim")
    before = perf_counter()
    hints = []
    for hoop in hoops:
        lane = lanes[hoop["id"]]
        hoop["activity"] = participation(lane.crowd, video.base, video.start)
        if not hoop["competition_ready"] or len(lane.crowd) < 12:
            continue
        arrivals = [e["pts"] for e in events if e["hoop"] == hoop["id"] and
                    e["result"] == "likely" and not e["conflicts"]]
        hints.extend(intervals(hoop["id"], hoop["epoch"], lane.crowd, lane.rows, arrivals, coverage, video.base))
    samples = sorted((row for lane in lanes.values() for row in lane.roster), key=lambda row: row.ms)
    rotations = rotation.hints(events, samples)
    pairs = rapid(events, video.base)
    fixtures = same_boards(court.all, court.moving)
    areas = positions(hoops, court.moving, video.base)
    roles, sides = recommend(hoops, choices(hoops, areas, fixtures), suggest_roles(hoops),
                             events, pairs, video.base)
    prefixes = replay_prefixes(hoops, court.all, roles, court.moving, events, pairs, video.base, video.start)
    if not hint:
        excluded = set(areas) | set(fixtures) | set(sides) | set(prefixes)
        resumed = relock.suggest(hoops, roles, excluded, events, pairs, context, tools, video, recheck)
        for key, proof in resumed.items():
            roles[key] = "suggested"
            hoop_maps[key]["board_return"] = proof
    activity_seconds += perf_counter()-before
    edge_net.annotate(events, roles, coverage, getattr(court, "motion_intervals", ()),
                      tools, video, lo, hi, recheck)
    progress("verify", 1.)
    video.check()
    report = model.report()
    for key in ("ball_calls", "person_calls"):
        report[key] -= initial[key]
    return dict(version=VERSION, source=source, hint=hint, frames=count, hoops=hoops, coverage=coverage,
                rotations=rotations, phase_suggestions=hints, rapid=pairs, activity_seconds=round(activity_seconds, 3),
                roles=roles, fixtures=fixtures, areas=areas, side_advice=sides, basket_prefixes=prefixes,
                moving_epochs=sorted(court.moving),
                motion_intervals=getattr(court, "motion_intervals", []),
                transitions=court.transitions, motion=dict(court.motions), unchanged=court.unchanged,
                proposals=dict(raw_count), fold_probes=fold_probes,
                events=events, dense=dense_records, detector=report,
                seconds=dict(scan=round(swept-started, 3), verify=round(perf_counter()-verified_source, 3)))
