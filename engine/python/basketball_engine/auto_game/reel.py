"""Ephemeral playback drawn from one ongoing sweep. No decisions or persistent IDs."""
from __future__ import annotations

import base64
import os
from bisect import bisect_right
from collections import deque
from math import hypot

import cv2

from .events import ball_seeds, gap_seeds, paths


def playback_id(video):
    """Match Windows BY_HANDLE_FILE_INFORMATION without floating-point time or JSON ID rounding."""
    if os.name != "nt":
        return None
    volume, index, _, written, _ = video.stamp
    return f"{volume:08x}{index:016x}-{written//100}"


def player_ranges(rows, boundaries, disputed, legacy, *, spans=None, companions=None):
    """Original-source review only. Never include another person's nearby anchor."""
    edges = sorted(set(boundaries))
    def owner(row):
        if (row.get("practice") or row["scope"] == "side" or row["phase"] == "unrelated"
                or row["verdict"] == "skip"):
            return None
        if row["name"]:
            return None  # Named playback uses the same plan as the export.
        group = row["group"]
        if (not legacy and group and group not in disputed and not row["corrected"] and row["release"]
                and (row["result"] == "likely" or row["verdict"] == "keep")):
            return ("group", group)
        return None

    spans = spans or {}
    tags = [owner(row) for row in rows]
    times = [row["ms"] for row in rows]
    # A neighbouring anchor may lie just outside the requested interval.
    margin = max((last-first for first, last in spans.values()), default=0)
    ranges = {}
    for i, row in enumerate(rows):
        if not tags[i]:
            continue
        t = times[i]
        first, last = spans.get(row["id"], (t, t))
        edge = bisect_right(edges, t)
        if not 0 < edge < len(edges):
            continue
        lo, hi = max(edges[edge-1], t-3500), min(edges[edge], t+1400)
        left, right = lo, hi
        for j in range(bisect_right(times, left-margin-1), bisect_right(times, right+margin-1)):
            if tags[j] == tags[i]:
                continue
            other = rows[j]
            if companions and companions.get(row["id"]) == other["id"]:
                continue
            if other["verdict"] != "keep" and (other["result"] == "outside" or
                    other["reason"] == "no_crossing" and not other["pathCount"]):
                continue
            at = times[j]
            start, stop = spans.get(other["id"], (at, at))
            if stop < left or start >= right:
                continue
            if abs(at-t) < 160:
                hi = lo
                break
            if at < t:
                lo = max(lo, stop+1, (stop+first)//2)
            else:
                hi = min(hi, max(last+1, (last+start)//2), start)
        if companions and row["id"] in companions and not lo <= row["release"]["ms"] < t:
            continue
        if lo <= first <= t <= last < hi and hi-lo >= 250:
            ranges[row["id"]] = [lo, hi]
    return ranges


def verified_aliases(events):
    """Only the exact pair reprojected and followed through the net."""
    by_id = {e["id"]: e for e in events}
    aliases = {}
    for e in events:
        proof = e.get("net_weave")
        alias = (e.get("projection") or {}).get("alias") if proof else None
        other = by_id.get(alias)
        if (other and e["result"] == "likely" and e["conflicts"] == [alias]
                and other["conflicts"] == [e["id"]] and other.get("net_alias_of") == e["id"]
                and other["result"] == "review" and other["epoch"] == e["epoch"]
                and other["hoop"] != e["hoop"]
                and proof.get("outlet", {}).get("body")):
            aliases[alias] = e["id"]
        if (proof and proof.get("method") == "drawn_exit" and proof.get("approach_id")
                and proof.get("previous") == "no_crossing" and not e["conflicts"] and not e["path"]
                and e["result"] == "likely" and e["channels"] == ["ball"] and proof.get("rail")
                and len(proof.get("mesh", ())) >= 4 and proof.get("outlet", {}).get("clear")):
            first = by_id.get(proof["approach_id"])
            if (first and first.get("net_alias_of") == e["id"] and first["epoch"] == e["epoch"]
                    and first["hoop"] == e["hoop"] and first["pts"] < e["pts"]
                    and not first["conflicts"] and first["result"] == "review" and not first["path"]
                    and first["reason"] == "no_crossing" and first["channels"] == ["ball"]):
                aliases[first["id"]] = e["id"]
        fold = e.get("net_fold") or {}
        members = fold.get("companions")
        if (members and len(members) <= 2 and fold.get("method") == "tighten"
                and e["result"] == "likely" and e["reason"] == "net_fold" and "motion" in e["channels"]
                and not e["conflicts"] and fold.get("exit") and fold.get("approach_pts")
                and fold.get("flanks") and len(fold.get("threads", ())) >= 4):
            others = [by_id.get(uid) for uid in members]
            if all(q and not q["conflicts"] and not q["path"] and q["channels"] == ["ball"]
                   and q.get("net_alias_of") == e["id"] and q["result"] == "review"
                   and q["epoch"] == e["epoch"] and q["hoop"] == e["hoop"]
                   and q["reason"] in {"no_crossing", "central_motion"} for q in others):
                aliases.update((uid, e["id"]) for uid in members)
        siblings = (proof or {}).get("companions")
        if (other and e.get("passage") and siblings and len(siblings) == 2 and proof.get("method") == "carried_exit"
                and proof.get("previous") == "competing_hoop" and len(proof.get("threads", ())) >= 3
                and proof.get("clear") and proof.get("moving") and proof.get("flanks")
                and e["result"] == "likely" and e["conflicts"] == [alias]
                and other["hoop"] != e["hoop"] and len(set(siblings+[alias, e["id"]])) == 4
                and set(other["conflicts"]) == {e["id"], *siblings}):
            records = [by_id.get(uid) for uid in siblings]
            if (all(p and p.get("net_alias_of") == e["id"] and not p["path"]
                    and p["result"] == "review" and p["epoch"] == e["epoch"]
                    for p in [other, *records])
                    and all(p["hoop"] == e["hoop"] and p["conflicts"] == [alias] for p in records)
                    and [p["channels"] for p in records] == [["motion"], ["ball"]]):
                aliases.update((uid, e["id"]) for uid in [alias, *siblings])
    return aliases


def _same_pulse(shot, movement, tail, base):
    """The three motion samples must bridge two independently matched ball tracks."""
    p = shot.get("passage") or {}
    mesh = p.get("mesh") or {}
    approach, below = p.get("approach", ()), p.get("exit", ())
    if (len(approach) < 4 or len(below) < 4 or p.get("dwell") or p.get("alternate")
            or p.get("supporting_records") or p.get("supporting_record")
            or not mesh.get("relaxation") or not mesh.get("peak") or mesh.get("lateral")
            or shot["path"] != approach+below or movement["path"] or tail["path"]
            or any(e.get("projection") or len(e.get("seeds", ())) != 1 for e in (shot, movement, tail))):
        return False
    a, m, b = (e["seeds"][0] for e in (shot, movement, tail))
    if (a["channel"] != b["channel"] or a["channel"] != "ball" or m["channel"] != "motion"
            or a.get("track") is None or b.get("track") in (None, a["track"])
            or any(seed.get("hold") or seed["pts"] != event["pts"]
                   for seed, event in ((a, shot), (m, movement), (b, tail)))
            or any(len(z["evidence"]) != n for z, n in ((a, 2), (m, 3), (b, 2)))):
        return False
    first, onset, end = m["evidence"]
    contact, peak = p["contact"], mesh["peak"][0]
    if not (first[0] == a["evidence"][-1][0] == a["pts"] == approach[-2][0]
            < contact == approach[-1][0] < onset[0] == m["pts"] < peak
            <= end[0] == b["evidence"][0][0] == b["pts"] < below[0][0] < b["evidence"][1][0]
            and onset[2] >= .065 and end[3] > onset[3] and (below[0][0]-contact)*base <= .42):
        return False
    # Confirm geometry at exactly shared times, not just nearby detections.
    exit_point = next((q for q in below if q[0] == b["evidence"][1][0]), None)
    if exit_point is None:
        return False
    for raw, observed in ((a["evidence"][1], approach[-2]), (b["evidence"][1], exit_point)):
        if (hypot(raw[1]-observed[1], raw[2]-observed[2]) > .12 or
                not .78*observed[3] <= raw[3] <= 1.22*observed[3]):
            return False
    above, upper = a["evidence"]
    lower, bottom = b["evidence"]
    return (all(q[4] >= .50 and .32 <= q[3] <= .72 for q in (above, upper, lower, bottom,
                                                               approach[-2], approach[-1], below[0], exit_point))
            and above[0] < approach[0][0] and (approach[0][0]-above[0])*base <= .043
            and above[2] < approach[0][2] < upper[2] < approach[-1][2] < 0
            and .30 < lower[2] < below[0][2] < bottom[2] and below[-1][2] >= 1.25
            and abs(lower[1]-below[0][1]) < .18 and abs(lower[1]-approach[-1][1]) < .32
            and abs(above[1]-approach[0][1]) < .42 and (below[0][0]-lower[0])*base <= .12)


def motion_companions(rows, events, baskets, base):
    """Local playback exception only. Preserve every ID, guard and user decision."""
    primary = {c["id"] for c in (baskets or {}).get("cues", ())}
    out = {}
    for i, shot in enumerate(rows):
        if (shot["id"] not in primary or shot["reason"] != "net_passage" or not shot["release"]
                or i+2 >= len(rows) or shot["result"] != "likely" or not shot["group"]):
            continue
        triple = rows[i:i+3]
        _, pulse, tail = triple
        if (pulse["reason"] != "motion_only" or tail["reason"] != "no_crossing"
                or pulse["result"] != "review" or tail["result"] != "review"
                or pulse["channels"] != ["motion"] or tail["channels"] != ["ball"]
                or not 0 < pulse["ms"]-shot["ms"] < 160
                or any(r["hoop"] != shot["hoop"] or r["epoch"] != shot["epoch"] or r["rapid"]
                       or r["conflicts"] or r["verdict"] != "pending" or r["name"] or r["corrected"]
                       or r["aim"] is not None or r["phase"] not in ("match", "unknown")
                       or r["scope"] == "side" or r["printConflict"] for r in triple)
                or any(r["release"] or r["group"] or r["reviewPts"] is not None for r in (pulse, tail))
                or i and shot["ms"]-rows[i-1]["ms"] < 1000
                or i+3 < len(rows) and rows[i+3]["ms"]-shot["ms"] < 1200):
            continue
        if _same_pulse(*(events[r["id"]] for r in triple), base):
            out[shot["id"]] = pulse["id"]
    return out


def passage_span(e):
    """The contact and last measured outlet must stay in one piece."""
    first = last = e["pts"]
    passage = e.get("passage") or {}
    if passage.get("exit") and passage.get("contact") is not None:
        first = min(first, passage["contact"])
        last = max(last, passage["exit"][-1][0])
    fold = e.get("net_fold")
    if fold and fold.get("exit"):
        first = min(first, fold["iron"][0])
        last = max(last, fold["exit"][-1][0])
        if fold.get("rim_chain"):
            first = min(first, fold["rim_chain"][0][0])
        if fold.get("shared"):
            first = min(first, fold["shared"][0])
    proof = e.get("net_weave") or {}
    if proof.get("method") == "drawn_exit" and proof.get("rail"):
        first = min(first, proof["rail"][0][0])
    if proof.get("method") == "woven_relock":
        entry = proof.get("bridge") or proof.get("disk")
        if entry:
            first = min(first, entry[0][0])
    if proof.get("method") in {"carried_exit", "caught_drop"}:
        if proof.get("disk"):
            last = max(last, proof["disk"][-1][0])
        if proof.get("clear"):
            last = max(last, proof["clear"][-1])
    outlet = proof.get("outlet", {})
    body, track = outlet.get("body"), outlet.get("track")
    if proof.get("roll"):
        first = min(first, proof["roll"]["turns"][0])
    if proof.get("trace") and proof.get("shared"):
        first = min(first, proof["shared"][0])
    return first, max(last, body[-1][0] if body else track[-1] if track else last)


def playback_span(video, event):
    first, last = passage_span(event)
    if first == last:
        return event["ms"], event["ms"]
    # Start early enough to include the first frame even when its timestamp
    # rounds up. The stop in video plans is exclusive.
    return min(event["ms"], int((first-video.start)*video.base*1000)), max(event["ms"], video.relative_ms(last))


def _outlet_end(e, report, last, hard_edges, blocked):
    """Show one independently verified exposure at the onset of a foreground wipe.

    Keep every other barrier, including a phase, user skip or gap starting at
    that same PTS. The following tracked PTS is an exclusive playback stop.
    """
    proof = e.get("net_weave") or {}
    if (proof.get("method") != "interrupted_exit" or proof.get("end") != last
            or proof.get("outlet", {}).get("clear") != [last]):
        return None
    edge = next(((a, b) for a, b, *why in report.get("motion_intervals", ())
                 if a == last and why == ["weak_background"]), None)
    if not edge or blocked.count(edge) != 1:
        return None
    end = next((p[0] for p in e["path"] if p[0] > last), None)
    if (not end or end > edge[1] or any(last <= k < end for k in hard_edges)
            or any(a < end and last < b and (a, b) != edge for a, b in blocked)
            or not any(p["start"] <= last < end <= p["end"] and p["state"] == "sampled"
                       and p["epoch"] == e["epoch"] and e["hoop"] in p["hoops"] for p in report["coverage"])):
        return None
    return end


def basket_preview(video, report, targets, *, intervals=(), skipped=()):
    """A read-only source playlist after physical checks, independent of shooters.

    When the user picks a basket, never substitute an unselected one (even
    after a cut). An unconfirmed suggestion is clearly labelled in the UI.
    """
    if not targets and report.get("selection_unresolved"):
        return None
    source = report["source"]
    lo, hi = source["analysis_start"], source["analysis_end"]
    edges = {lo, hi}
    edges.update(c["pts"] for c in report["transitions"] if lo < c["pts"] < hi)
    edges.update(t for r in intervals for t in (r["start"], r["end"]))
    blocked = [(a, b) for a, b, *_ in report.get("motion_intervals", ())]
    blocked.extend((r["start"], r["end"]) for r in report["coverage"] if r["state"] == "unassessed")
    # Cuts have room to stop before a rejected or competing anchor. This is
    # a playback guard only, never evidence against another physical event.
    pad = video.ticks(250)
    blocked.extend((t-pad, t+pad) for t in skipped)
    prefixes = {} if targets else report.get("basket_prefixes", {})
    for part in prefixes.values():
        edges.add(part["start"])
        blocked.append((part["end"], part["resume"]))
    candidates = []
    aliases = verified_aliases(report["events"])
    verified = set(aliases.values())
    for e in report["events"]:
        if e["id"] in aliases:
            continue
        t, key = e["pts"], e["hoop"]
        part = prefixes.get(key)
        chosen = (key in targets.get(e["epoch"], ()) if targets
                  else report["roles"].get(key) == "suggested"
                  or (part and part["start"] <= t < part["end"]
                      and all(part["start"] <= p[0] < part["end"] for p in e["path"])))
        if (e["result"] != "likely" or not chosen
                or (e["conflicts"] or e.get("projection")) and e["id"] not in verified):
            if e["result"] == "likely" or e["conflicts"] or (not chosen and e["path"]):
                blocked.append((t-pad, t+pad))
            continue
        phase = next((r["phase"] for r in reversed(intervals) if r["start"] <= t < r["end"]), "unknown")
        if phase in ("unknown", "match"):
            candidates.append(e)
    if not candidates:
        return None
    barriers = []
    for a, b in sorted(blocked):
        if b <= lo or a >= hi or b <= a:
            continue
        if barriers and a <= barriers[-1][1]:
            barriers[-1] = (barriers[-1][0], max(b, barriers[-1][1]))
        else:
            barriers.append((a, b))
    hard_edges = edges.copy()
    edges.update(t for interval in barriers for t in interval if lo < t < hi)
    edges = sorted(edges)
    starts = [a for a, _ in barriers]
    cues = []
    for e in sorted(candidates, key=lambda item: (item["pts"], item["id"])):
        t = e["pts"]
        j = bisect_right(starts, t)
        if not lo <= t < hi or (j and t < barriers[j-1][1]):
            continue
        k = bisect_right(edges, t)
        first, last = passage_span(e)
        stop = edges[k]
        if last == stop:
            stop = _outlet_end(e, report, last, hard_edges, blocked)
        if not stop or first < edges[k-1] or last >= stop:
            continue
        a = video.relative_ms(max(edges[k-1], t-video.ticks(3500)))
        b = video.relative_ms(min(stop, t+video.ticks(1400)))
        ms = video.relative_ms(t)
        if a <= ms < b and b-a >= 250:
            cues.append(dict(id=e["id"], pts=t, ms=ms, hoop=e["hoop"], start=a, end=b))
    if not cues:
        return None
    return dict(kind="baskets", scope="target" if targets else "suggested", cues=cues,
                includesPrefix=any(c["hoop"] in prefixes for c in cues),
                timeBase=[video.base.numerator, video.base.denominator], origin=video.start,
                size=video.stamp[2], modified=video.stamp[3]//1_000_000, sourceId=playback_id(video))


class FirstLook:
    """Small time-indexed preview. A bounded suffix never edits the official lane."""

    def __init__(self, video, lo, hi, publish):
        self.video, self.lo, self.hi, self.publish = video, lo, hi, publish
        self.watermark = lo - 1
        self.scene_start = lo
        self.previous = self.epoch = None
        self.next_update = lo
        self.lanes = {}
        self.images = deque(maxlen=64)
        self.shown = False
        self.next_picture = lo

    def observe(self, frame, lanes, live, epoch, *, motion=False):
        t, v = frame.pts, self.video
        if (motion or (self.epoch is not None and epoch != self.epoch)
                or (self.previous is not None and (t-self.previous)*v.base > .245)):
            # Drop unannounced candidates at a cut or shift. A previous pan
            # must not disable an entire game once the view has settled.
            self.images.clear()
            self.lanes.clear()
            self.scene_start = self.next_picture = self.next_update = t
            self.watermark = t-1
        self.epoch, self.previous = epoch, t
        if motion:
            return
        # Keep only the opening silent preview. Stop resizing after it is sent.
        if not self.shown and t >= self.next_picture:
            h, w = frame.image.shape[:2]
            scale = min(1., 512/w, 320/h)
            small = cv2.resize(frame.image, (max(1, round(w*scale)), max(1, round(h*scale))),
                               interpolation=cv2.INTER_AREA)
            self.images.append((t, small))
            self.next_picture = t + v.ticks(95)
        for key in self.lanes.keys() - set(live):
            del self.lanes[key]
        for key in live:
            self.lanes.setdefault(key, (lanes[key].rows, epoch, t))
        if t >= self.next_update:
            self._update(t - v.ticks(1400))
            self.next_update = t + v.ticks(450)

    def finish(self):
        self._update(self.hi - 1)
        self.images.clear()
        self.lanes.clear()

    def _pictures(self, start, end):
        v = self.video
        frames = []
        size = 0
        for t, image in self.images:
            if not start <= t < end:
                continue
            ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 76])
            if not ok:
                return []
            size += len(data)
            if size > 2 << 20:
                return []
            frames.append(dict(pts=t, ms=v.relative_ms(t), jpeg=base64.b64encode(data).decode("ascii")))
        # Do not animate through an unobserved interval.
        if len(frames) < 3 or any(b["ms"]-a["ms"] > 245 for a, b in zip(frames, frames[1:])):
            return []
        return frames

    def _update(self, through):
        if through <= self.watermark:
            return
        v = self.video
        cues = []
        for key, (rows, epoch, first) in self.lanes.items():
            # At most about 10 Hz. Include pre-roll to avoid cutting the approach
            # on a preview update. Full-history verification runs independently.
            tail = [row for row in rows[-48:] if row[0] >= first]
            tracks = paths(tail, v.base, gap=.21)
            ball = ball_seeds(tracks, v.base)
            # A gap can straddle two *other* samples of an already tracked
            # descent. Suppress only that redundant playback request.
            gaps = []
            for gap in gap_seeds(tail, v.base, ball):
                a, b = gap.evidence
                if not any(a[0] <= item.pts <= b[0] and
                           all(any(p.compact() == point for p in tracks[item.track].points)
                               for point in (a, b)) for item in ball):
                    gaps.append(gap)
            for seed in ball + gaps:
                t = seed.pts
                if not self.watermark < t <= through:
                    continue
                a = max(self.scene_start, t-v.ticks(3500))
                z = min(self.hi, t+v.ticks(1400))
                cues.append(dict(pts=t, ms=v.relative_ms(t), hoop=key, epoch=epoch,
                                 channel=seed.channel, start=v.relative_ms(a), end=v.relative_ms(z)))
        self.watermark = through
        if not cues:
            return
        cues.sort(key=lambda e: (e["pts"], e["hoop"], e["channel"]))
        v.check()
        pictures = []
        if not self.shown:
            anchor = cues[0]["pts"]
            pictures = self._pictures(max(self.scene_start, anchor-v.ticks(3500)),
                                      min(self.hi, anchor+v.ticks(1400)))
            self.images.clear()
            self.shown = True
        self.publish(dict(cues=cues, pictures=pictures, timeBase=[v.base.numerator, v.base.denominator],
                          origin=v.start, size=v.stamp[2], modified=v.stamp[3]//1_000_000,
                          sourceId=playback_id(v)))
