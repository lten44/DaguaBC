"""Experimental P3 authoritative event ledger. Pure synthetic records only."""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import copy
import hashlib
import hmac
import json
from pathlib import Path
import re
import sys

SCHEMA = "daguabc.event-ledger.v1"
SNAPSHOT = "daguabc.event-snapshot.v1"
PLAN = "daguabc.default-export-plan.v1"
POLICY = "accepted-physical-events-v1"
MAX_TICK = 2**53 - 1
MAX_BYTES = 24 * 1024 * 1024
MAX_ROWS = 15000
KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}\Z")
SHA = re.compile(r"[a-fA-F0-9]{64}\Z")
COVERAGE_STATES = ("assessed", "pending", "unassessed")
STATE_REASONS = {
    "assessed": ("scan_complete",),
    "pending": ("queued_for_analysis", "awaiting_confirmation", "unknown"),
    "unassessed": ("no_coverage_evidence", "camera_gap", "occluded", "decode_failed", "not_sampled",
                   "awaiting_confirmation", "unknown"),
}
DEFAULT_REASON = {k: v[0] for k, v in STATE_REASONS.items()}
QUEUE = ("actionable", "hidden", "merged", "not_openable", "outside_range", "unknown")
DECISIONS = ("pending", "accepted", "rejected", "deferred")
AUTHORITIES = ("manual_adjudicated", "upstream_verified_event_cluster")


class LedgerError(ValueError):
    """Invalid or conflicting declared event provenance; do not infer a join."""


def _need(condition, message):
    if not condition:
        raise LedgerError(message)


def _fields(value, names, path):
    _need(isinstance(value, dict) and set(value) <= set(names),
          f"{path}: only documented fields are allowed")


def _id(x, where):
    _need(isinstance(x, str) and KEY.fullmatch(x), f"{where}: expected a stable anonymous ID")
    return x


def _sha(x, where):
    _need(isinstance(x, str) and SHA.fullmatch(x), f"{where}: invalid SHA-256")
    return x.lower()


def _int(x, lo, hi, where):
    _need(type(x) is int and lo <= x <= hi, f"{where}: invalid integer or native PTS")
    return x


def _list(value, where, *, nonempty=False):
    _need(isinstance(value, list) and (not nonempty or value) and len(value) <= MAX_ROWS,
          f"{where}: expected a bounded array")
    return value


def _ids(value, where, *, nonempty=False):
    keys = [_id(k, where) for k in _list(value, where, nonempty=nonempty)]
    _need(len(set(keys)) == len(keys), f"{where}: duplicate ID")
    return sorted(keys)


def _canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _hash(obj):
    return hashlib.sha256(_canonical(obj).encode("utf-8")).hexdigest()


def _event_id(game_id, source, epoch_id, hoop_id, cluster_id):
    # Timing, clip contexts, decisions and version/hash of an evidence receipt
    # may change; the immutable authoritative physical namespace must not.
    return "evt-" + _hash([
        "daguabc.physical-event.v1", game_id, source["source_id"], source["revision_sha256"],
        source["stream_index"], epoch_id, hoop_id, cluster_id,
    ])


def physical_event_id(game_id, source, *, camera_epoch_id, hoop_id, cluster_id):
    """Get the reviewed physical ID. This does not infer candidate association."""
    _id(game_id, "game_id")
    _need(isinstance(source, dict), "source: expected scope object")
    checked = {
        "source_id": _id(source.get("source_id"), "source_id"),
        "revision_sha256": _sha(source.get("revision_sha256"), "revision_sha256"),
        "stream_index": _int(source.get("stream_index"), 0, 65535, "stream_index"),
    }
    return _event_id(game_id, checked, _id(camera_epoch_id, "camera_epoch_id"),
                     _id(hoop_id, "hoop_id"), _id(cluster_id, "cluster_id"))


def _source(raw):
    _fields(raw, ("source_id", "revision_sha256", "stream_index", "time_base", "start_pts", "end_pts"),
            "source")
    source = {
        "source_id": _id(raw.get("source_id"), "source.source_id"),
        "revision_sha256": _sha(raw.get("revision_sha256"), "source.revision_sha256"),
        "stream_index": _int(raw.get("stream_index"), 0, 65535, "source.stream_index"),
    }
    lo = _int(raw.get("start_pts"), -MAX_TICK, MAX_TICK - 1, "source.start_pts")
    hi = _int(raw.get("end_pts"), lo + 1, min(MAX_TICK, lo + MAX_TICK), "source.end_pts")
    base = raw.get("time_base")
    _need(isinstance(base, list) and len(base) == 2, "source.time_base: [num, den] required")
    source.update(start_pts=lo, end_pts=hi,
                  time_base=[_int(x, 1, 10**9, "source.time_base") for x in base])
    return source


def _span(item, lo, hi, where):
    start = _int(item.get("start_pts"), lo, hi - 1, where + ".start_pts")
    end = _int(item.get("end_pts"), start + 1, hi, where + ".end_pts")
    return start, end


def _disjoint(sorted_rows, label):
    _need(all(a["end_pts"] <= b["start_pts"] for a, b in zip(sorted_rows, sorted_rows[1:])),
          f"{label}: overlapping half-open intervals")


def _epochs(items, lo, hi):
    seen, result = set(), []
    for i, row in enumerate(_list(items, "camera_epochs")):
        where = f"camera_epochs[{i}]"
        _fields(row, ("camera_epoch_id", "start_pts", "end_pts"), where)
        key = _id(row.get("camera_epoch_id"), where + ".camera_epoch_id")
        _need(key not in seen, f"{where}: duplicate camera epoch")
        seen.add(key)
        left, right = _span(row, lo, hi, where)
        result.append({"camera_epoch_id": key, "start_pts": left, "end_pts": right})
    result.sort(key=lambda r: r["start_pts"])
    _disjoint(result, "camera_epochs")
    return result


def _coverage(items, lo, hi):
    result = []
    for i, row in enumerate(_list(items, "coverage")):
        where = f"coverage[{i}]"
        _fields(row, ("start_pts", "end_pts", "state", "reason", "receipt_id"), where)
        state = row.get("state")
        _need(state in COVERAGE_STATES, f"{where}: invalid declared coverage state")
        reason = row.get("reason", DEFAULT_REASON[state])
        _need(reason in STATE_REASONS[state], f"{where}: reason conflicts with coverage state")
        start, end = _span(row, lo, hi, where)
        item = {"start_pts": start, "end_pts": end, "state": state, "reason": reason}
        if state == "assessed" or "receipt_id" in row:
            item["receipt_id"] = _id(row.get("receipt_id"), where + ".receipt_id")
        result.append(item)
    result.sort(key=lambda r: r["start_pts"])
    _disjoint(result, "coverage")
    return result


def _proposals(items, epochs, lo, hi):
    ids = set()
    result = []
    for i, row in enumerate(_list(items, "proposals")):
        where = f"proposals[{i}]"
        _fields(row, ("proposal_id", "pts_ticks", "camera_epoch_id", "hoop_id"), where)
        proposal_id = _id(row.get("proposal_id"), where + ".proposal_id")
        _need(proposal_id not in ids, f"{where}: duplicate proposal ID")
        ids.add(proposal_id)
        _need("camera_epoch_id" in row and "hoop_id" in row,
              f"{where}: identity fields required (null means not known)")
        eid, hoop = row["camera_epoch_id"], row["hoop_id"]
        pts = _int(row.get("pts_ticks"), lo, hi - 1, where + ".pts_ticks")
        if eid is not None:
            epoch = epochs.get(_id(eid, where + ".camera_epoch_id"))
            _need(epoch and epoch["start_pts"] <= pts < epoch["end_pts"],
                  f"{where}: proposal outside the declared camera epoch")
        if hoop is not None:
            _id(hoop, where + ".hoop_id")
        result.append({"proposal_id": proposal_id, "pts_ticks": pts, "camera_epoch_id": eid, "hoop_id": hoop})
    return sorted(result, key=lambda p: (p["pts_ticks"], p["proposal_id"]))


def _surfaces(raw, proposals):
    result = {}
    if "auto_kept" in raw:
        item = raw["auto_kept"]
        _fields(item, ("receipt_id", "proposal_ids"), "auto_kept")
        ids = _ids(item.get("proposal_ids"), "auto_kept.proposal_ids")
        _need(set(ids) <= proposals.keys(), "auto_kept references nonexistent proposals")
        result["auto_kept"] = {"receipt_id": _id(item.get("receipt_id"), "auto_kept.receipt_id"),
                               "proposal_ids": ids}
    if "review_queue" in raw:
        item = raw["review_queue"]
        _fields(item, ("receipt_id", "entries"), "review_queue")
        seen, entries = set(), []
        auto_ids = set(result.get("auto_kept", {}).get("proposal_ids", ()))
        for i, row in enumerate(_list(item.get("entries"), "review_queue.entries")):
            where = f"review_queue.entries[{i}]"
            _fields(row, ("proposal_id", "status"), where)
            pid = _id(row.get("proposal_id"), where + ".proposal_id")
            status = row.get("status")
            _need(pid in proposals and pid not in seen and status in QUEUE,
                  f"{where}: unknown/duplicate proposal or invalid queue status")
            _need(status != "actionable" or pid not in auto_ids,
                  f"{where}: the same proposal cannot appear in A and actionable Q")
            seen.add(pid)
            entries.append({"proposal_id": pid, "status": status})
        result["review_queue"] = {"receipt_id": _id(item.get("receipt_id"), "review_queue.receipt_id"),
                                  "entries": sorted(entries, key=lambda row: row["proposal_id"])}
    return result


def _clusters(items, source, game_id, epochs, proposals):
    lo, hi = source["start_pts"], source["end_pts"]
    seen_id, seen_member, result = set(), set(), []
    for i, row in enumerate(_list(items, "clusters")):
        where = f"clusters[{i}]"
        _fields(row, ("cluster_id", "camera_epoch_id", "hoop_id", "anchor_pts", "clip_start_pts",
                      "clip_end_pts", "authority", "receipt_id", "proposal_ids"), where)
        cid = _id(row.get("cluster_id"), where + ".cluster_id")
        camera = _id(row.get("camera_epoch_id"), where + ".camera_epoch_id")
        hoop = _id(row.get("hoop_id"), where + ".hoop_id")
        authority = row.get("authority")
        _need(authority in AUTHORITIES, f"{where}: binding authority required")
        receipt = _id(row.get("receipt_id"), where + ".receipt_id")
        epoch = epochs.get(camera)
        _need(epoch, f"{where}: physical event needs a known camera epoch")
        anchor = _int(row.get("anchor_pts"), epoch["start_pts"], epoch["end_pts"] - 1, where + ".anchor_pts")
        start = _int(row.get("clip_start_pts"), lo, anchor, where + ".clip_start_pts")
        end = _int(row.get("clip_end_pts"), anchor + 1, hi, where + ".clip_end_pts")
        event_id = _event_id(game_id, source, camera, hoop, cid)
        _need(event_id not in seen_id, f"{where}: duplicate authoritative physical scope")
        seen_id.add(event_id)
        members = _ids(row.get("proposal_ids"), where + ".proposal_ids",
                       nonempty=authority != "manual_adjudicated")
        for pid in members:
            p = proposals.get(pid)
            _need(p and pid not in seen_member, f"{where}: unknown or multiply assigned proposal")
            _need(p["camera_epoch_id"] == camera and p["hoop_id"] == hoop,
                  f"{where}: cannot bind a proposal across hoop or camera epoch")
            seen_member.add(pid)
        result.append((event_id, {
            "cluster_id": cid, "camera_epoch_id": camera, "hoop_id": hoop, "anchor_pts": anchor,
            "clip_start_pts": start, "clip_end_pts": end, "authority": authority, "receipt_id": receipt,
            "proposal_ids": members,
        }))
    return sorted(result, key=lambda x: (x[1]["anchor_pts"], x[0]))


def _decision(row, event_ids, where, *, in_log):
    keys = ("event_id", "state", "receipt_id", "revision") if in_log else ("event_id", "state", "receipt_id")
    _fields(row, keys, where)
    event_id = _id(row.get("event_id"), where + ".event_id")
    state = row.get("state")
    _need(event_id in event_ids and state in DECISIONS, f"{where}: unknown event or invalid review state")
    decision = {"event_id": event_id, "state": state, "receipt_id": _id(row.get("receipt_id"), where + ".receipt_id")}
    if in_log:
        decision["revision"] = _int(row.get("revision"), 1, MAX_ROWS, where + ".revision")
    return decision


def _decisions(items, event_ids):
    rows = [_decision(row, event_ids, f"decisions[{i}]", in_log=True)
            for i, row in enumerate(_list(items, "decisions"))]
    rows.sort(key=lambda r: r["revision"])
    _need(all(i == x["revision"] for i, x in enumerate(rows, 1)), "review revisions must be unique and contiguous")
    _need(len({x["receipt_id"] for x in rows}) == len(rows), "review receipts must be unique")
    return rows


def _normalize(raw):
    _fields(raw, ("schema", "origin", "game_id", "run_id", "source", "target_hoop_ids", "camera_epochs",
                  "coverage", "proposals", "auto_kept", "review_queue", "clusters", "decisions",
                  "previous_snapshot_sha256"), "root")
    _need(raw.get("schema") == SCHEMA and raw.get("origin") == "synthetic",
          f"expected {SCHEMA}, origin=synthetic")
    game_id = _id(raw.get("game_id"), "game_id")
    source = _source(raw.get("source"))
    lo, hi = source["start_pts"], source["end_pts"]
    epochs = _epochs(raw.get("camera_epochs"), lo, hi)
    by_epoch = {x["camera_epoch_id"]: x for x in epochs}
    props = _proposals(raw.get("proposals"), by_epoch, lo, hi)
    by_proposal = {x["proposal_id"]: x for x in props}
    clusters = _clusters(raw.get("clusters"), source, game_id, by_epoch, by_proposal)
    manifest = {
        "schema": SCHEMA, "origin": "synthetic", "game_id": game_id,
        "run_id": _id(raw.get("run_id"), "run_id"), "source": source,
        "target_hoop_ids": _ids(raw.get("target_hoop_ids"), "target_hoop_ids", nonempty=True),
        "camera_epochs": epochs,
        "coverage": _coverage(raw.get("coverage"), lo, hi), "proposals": props,
        **_surfaces(raw, by_proposal),
        "clusters": [item for _, item in clusters],
        "decisions": _decisions(raw.get("decisions"), {key for key, _ in clusters}),
    }
    if "previous_snapshot_sha256" in raw:
        manifest["previous_snapshot_sha256"] = _sha(raw["previous_snapshot_sha256"],
                                                    "previous_snapshot_sha256")
    return manifest, clusters


def _find(rows, starts, pts):
    i = bisect_right(starts, pts) - 1
    return rows[i] if i >= 0 and pts < rows[i]["end_pts"] else None


def _review_coverage(manifest):
    sources, epochs = manifest["coverage"], manifest["camera_epochs"]
    source_starts = [x["start_pts"] for x in sources]
    epoch_starts = [x["start_pts"] for x in epochs]
    lo, hi = manifest["source"]["start_pts"], manifest["source"]["end_pts"]
    boundaries = sorted({lo, hi, *(p[k] for x in (sources, epochs) for p in x
                                    for k in ("start_pts", "end_pts"))})
    rows = []
    for start, end in zip(boundaries, boundaries[1:]):
        epoch = _find(epochs, epoch_starts, start)
        declared = _find(sources, source_starts, start)
        c = {
            "start_pts": start, "end_pts": end,
            "state": declared["state"] if declared else "unassessed",
            "reason": declared["reason"] if declared else "no_coverage_evidence",
            "camera_epoch_id": epoch["camera_epoch_id"] if epoch else None,
            "coverage_receipt_id": declared.get("receipt_id") if declared else None,
            "declared_state": declared["state"] if declared else None,
            "proposal_count": 0, "event_count": 0,
        }
        if not epoch:
            c.update(state="unassessed", reason="camera_gap")
        rows.append(c)
    return rows


def _assessed_islands(rows):
    """Continuous assessed context within a single camera epoch."""
    intervals = []
    for row in rows:
        if row["state"] != "assessed":
            continue
        if (intervals and intervals[-1]["end_pts"] == row["start_pts"]
                and intervals[-1]["camera_epoch_id"] == row["camera_epoch_id"]):
            intervals[-1]["end_pts"] = row["end_pts"]
        else:
            intervals.append({k: row[k] for k in ("start_pts", "end_pts", "camera_epoch_id")})
    return intervals


def _membership(manifest):
    auto = manifest.get("auto_kept")
    auto_ids = set(auto["proposal_ids"]) if auto is not None else None
    queue = manifest.get("review_queue")
    qmap = {q["proposal_id"]: q["status"] for q in queue["entries"]} if queue is not None else None
    return auto_ids, qmap


def _event_row(key, cluster, target, decision, coverage, auto, queue):
    members = cluster["proposal_ids"]
    a_ids = [p for p in members if p in auto] if auto is not None else None
    q_ids = [p for p in members if queue.get(p) == "actionable"] if queue is not None else None
    q_excluded = [{"proposal_id": p, "status": queue[p]}
                  for p in members if p in queue and queue[p] != "actionable"] if queue is not None else None
    row = {
        "event_id": key, **copy.deepcopy(cluster), "role": "competition" if target else "auxiliary",
        "decision": decision["state"] if decision else "pending",
        "decision_revision": decision["revision"] if decision else None,
        "decision_receipt_id": decision["receipt_id"] if decision else None,
        "coverage_state": coverage["state"],
        "auto_proposal_ids": a_ids, "queue_actionable_ids": q_ids, "queue_excluded": q_excluded,
        "default_export_exclusion": None, "planned_clip_id": None,
        "effective_clip_start_pts": None, "effective_clip_end_pts": None, "context_trims": [],
    }
    if row["decision"] != "accepted":
        row["default_export_exclusion"] = "not_accepted_" + row["decision"]
    elif not target:
        row["default_export_exclusion"] = "off_target_hoop"
    elif coverage["state"] != "assessed":
        row["default_export_exclusion"] = "coverage_not_assessed"
    return row


def _review(manifest, clusters):
    coverage = _review_coverage(manifest)
    starts = [x["start_pts"] for x in coverage]
    a, q = _membership(manifest)
    targets = set(manifest["target_hoop_ids"])
    decisions = {d["event_id"]: d for d in manifest["decisions"]}
    mapped = {p for _, row in clusters for p in row["proposal_ids"]}
    events, unresolved = [], []
    for p in manifest["proposals"]:
        slot = _find(coverage, starts, p["pts_ticks"])
        slot["proposal_count"] += 1
        pid = p["proposal_id"]
        if pid not in mapped:
            unresolved.append({**p, "coverage_state": slot["state"],
                               "auto_kept": pid in a if a is not None else None,
                               "queue_status": q.get(pid, "not_listed") if q is not None else None,
                               "reason": "no_authoritative_physical_event_binding"})
    for key, cluster in clusters:
        slot = _find(coverage, starts, cluster["anchor_pts"])
        slot["event_count"] += 1
        events.append(_event_row(key, cluster, cluster["hoop_id"] in targets, decisions.get(key), slot, a, q))
    state_counts = Counter(e["decision"] for e in events)
    states = {s: state_counts[s] for s in DECISIONS}
    summary = {
        "proposals": len(manifest["proposals"]),
        "physical_events_declared": len(events),
        "unresolved_proposals": len(unresolved),
        "decision_counts": states,
        "coverage_ticks": {
            s: sum(g["end_pts"] - g["start_pts"] for g in coverage if g["state"] == s)
            for s in COVERAGE_STATES
        },
        "zero_candidate_intervals": sum(g["proposal_count"] == 0 for g in coverage),
    }
    queue = manifest.get("review_queue")
    surfaces = {
        "A": {"status": "declared" if a is not None else "not_observed",
              "receipt_id": manifest["auto_kept"]["receipt_id"] if a is not None else None,
              "raw_proposal_count": len(a) if a is not None else None,
              "declared_physical_event_count": sum(bool(e["auto_proposal_ids"]) for e in events)
              if a is not None else None},
        "Q": {"status": "declared" if q is not None else "not_observed",
              "receipt_id": queue["receipt_id"] if q is not None else None,
              "actionable_proposal_count": sum(s == "actionable" for s in q.values()) if q is not None else None,
              "nonactionable_proposal_count": sum(s != "actionable" for s in q.values()) if q is not None else None,
              "declared_physical_event_count": sum(bool(e["queue_actionable_ids"]) for e in events)
              if q is not None else None},
        "E": {"status": "not_measured", "encoded_event_count": None},
    }
    return {"coverage": coverage, "events": events, "unresolved_proposals": unresolved,
            "surfaces": surfaces, "summary": summary}


def _clip_envelopes(manifest, review):
    events = review["events"]
    islands = _assessed_islands(review["coverage"])
    starts = [x["start_pts"] for x in islands]
    epochs = {e["camera_epoch_id"]: e for e in manifest["camera_epochs"]}
    excluded = defaultdict(list)
    for row in events:
        if row["default_export_exclusion"] is not None:
            excluded[row["camera_epoch_id"]].append(row["anchor_pts"])
    for xs in excluded.values():
        xs.sort()
    envelopes = []
    for row in events:
        if row["default_export_exclusion"] is not None:
            continue
        eid, anchor = row["camera_epoch_id"], row["anchor_pts"]
        epoch = epochs[eid]
        island = _find(islands, starts, anchor)
        _need(island is not None and island["camera_epoch_id"] == eid,
              "Internal coverage/epoch mismatch for export.")
        left, right = max(epoch["start_pts"], row["clip_start_pts"]), min(epoch["end_pts"], row["clip_end_pts"])
        trims = row["context_trims"]
        if (left, right) != (row["clip_start_pts"], row["clip_end_pts"]):
            trims.append("camera_epoch")
        raw = (left, right)
        left, right = max(left, island["start_pts"]), min(right, island["end_pts"])
        if (left, right) != raw:
            trims.append("assessed_coverage")
        anchors = excluded[eid]
        pos = bisect_left(anchors, anchor)
        if pos < len(anchors) and anchors[pos] == anchor:
            # One stream cannot omit a simultaneous non-accepted anchor by time.
            row["default_export_exclusion"] = "coincident_excluded_anchor"
            continue
        raw = (left, right)
        if pos:
            left = max(left, anchors[pos - 1] + 1)
        if pos < len(anchors):
            right = min(right, anchors[pos])
        if (left, right) != raw:
            trims.append("excluded_anchor")
        _need(left <= anchor < right, "Internal export range dropped its accepted anchor.")
        row.update(effective_clip_start_pts=left, effective_clip_end_pts=right)
        envelopes.append((left, right, eid, island["start_pts"], row))
    return sorted(envelopes, key=lambda x: (x[0], x[1], x[2], x[4]["event_id"]))


def _plan(manifest, review):
    groups = []
    for left, right, epoch, island_start, event in _clip_envelopes(manifest, review):
        if (groups and groups[-1]["camera_epoch_id"] == epoch
                and groups[-1]["island_start_pts"] == island_start
                and left <= groups[-1]["end_pts"]):
            g = groups[-1]
            g["end_pts"] = max(g["end_pts"], right)
            g["members"].append(event)
        else:
            groups.append({"start_pts": left, "end_pts": right, "camera_epoch_id": epoch,
                           "island_start_pts": island_start, "members": [event]})
    source = manifest["source"]
    clips, event_ids = [], []
    for clip in groups:
        side = {k: clip[k] for k in ("start_pts", "end_pts", "camera_epoch_id")}
        members = sorted(clip["members"], key=lambda e: (e["anchor_pts"], e["event_id"]))
        ids = [r["event_id"] for r in members]
        clip_id = "clip-" + _hash([POLICY, manifest["game_id"], source["source_id"], source["revision_sha256"],
                                  source["stream_index"], side, ids])
        for row in members:
            row["planned_clip_id"] = clip_id
        event_ids.extend(ids)
        clips.append({**side, "clip_id": clip_id, "event_ids": ids, "members": [
            {k: row[k] for k in ("event_id", "anchor_pts", "hoop_id", "camera_epoch_id")}
            for row in members
        ]})
    _need(len(set(event_ids)) == len(event_ids), "Internal export would duplicate a physical event.")
    return {
        "schema": PLAN, "policy": POLICY, "origin": "synthetic", "encoded_output_status": "not_measured",
        "game_id": manifest["game_id"], "run_id": manifest["run_id"], "source": copy.deepcopy(source),
        "clip_count": len(clips), "event_count": len(event_ids), "event_ids": event_ids, "clips": clips,
        "exclusions": [{"event_id": row["event_id"], "reason": row["default_export_exclusion"]}
                       for row in review["events"] if row["default_export_exclusion"] is not None],
        "warning": "Default plan membership only; no encoded clip or independent event truth was verified.",
    }


def make_snapshot(payload):
    """Verify synthetic declarations and derive one reusable review/export snapshot."""
    manifest, clusters = _normalize(payload)
    review = _review(manifest, clusters)
    plan = _plan(manifest, review)
    revision = len(manifest["decisions"])
    body = {
        "schema": SNAPSHOT, "origin": "synthetic", "policy": POLICY,
        "independently_verified": False, "review_revision": revision,
        "manifest": manifest, "review": review, "default_export_plan": plan,
    }
    return {**body, "snapshot_sha256": _hash(body)}


def reopen_snapshot(snapshot, *, expected_sha256=None):
    """Rebuild the derived view/plan. Embedded or external digest alone is not evidence."""
    _fields(snapshot, ("schema", "origin", "policy", "independently_verified", "review_revision",
                       "manifest", "review", "default_export_plan", "snapshot_sha256"), "snapshot")
    _need(snapshot.get("schema") == SNAPSHOT, "snapshot: unsupported schema")
    claimed = _sha(snapshot.get("snapshot_sha256"), "snapshot.sha256")
    if expected_sha256 is not None:
        expected = _sha(expected_sha256, "expected_sha256")
        _need(hmac.compare_digest(claimed, expected), "snapshot: external expected revision digest differs")
    fresh = make_snapshot(snapshot.get("manifest"))
    _need(hmac.compare_digest(claimed, fresh["snapshot_sha256"]),
          "snapshot: source manifest or snapshot digest has changed")
    saved_body = {k: x for k, x in snapshot.items() if k != "snapshot_sha256"}
    _need(hmac.compare_digest(_hash(saved_body), fresh["snapshot_sha256"]),
          "snapshot: saved review or default export evidence differs from canonical rebuild")
    return fresh


def append_review(snapshot, action, *, expected_sha256):
    """Optimistic append only; do not overwrite a review snapshot already in use."""
    _need(expected_sha256 is not None, "append requires the old snapshot SHA-256")
    previous = reopen_snapshot(snapshot, expected_sha256=expected_sha256)
    event_ids = {row["event_id"] for row in previous["review"]["events"]}
    entry = _decision(action, event_ids, "action", in_log=False)
    manifest = previous["manifest"]
    _need(all(row["receipt_id"] != entry["receipt_id"] for row in manifest["decisions"]),
          "this decision receipt has already been added")
    manifest["decisions"].append({**entry, "revision": len(manifest["decisions"]) + 1})
    manifest["previous_snapshot_sha256"] = previous["snapshot_sha256"]
    return make_snapshot(manifest)


def default_export_manifest(snapshot, *, expected_sha256=None):
    """The same plan as the reopened review, with its review revision bound."""
    verified = reopen_snapshot(snapshot, expected_sha256=expected_sha256)
    return {**verified["default_export_plan"], "snapshot_sha256": verified["snapshot_sha256"],
            "review_revision": verified["review_revision"]}


def _unique(pairs):
    obj = dict(pairs)
    _need(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def _nonfinite(_):
    raise LedgerError("non-finite JSON number")


def _read(path, *, cap=MAX_BYTES):
    with path.open("rb") as f:
        data = f.read(cap + 1)
    _need(len(data) <= cap, "ledger input exceeds its local byte budget")
    return json.loads(data.decode("utf-8-sig"), object_pairs_hook=_unique, parse_constant=_nonfinite)


def main(argv=None):
    parent = argparse.ArgumentParser(description=__doc__)
    sub = parent.add_subparsers(dest="command", required=True)
    freeze = sub.add_parser("snapshot", help="build snapshot from local synthetic ledger")
    freeze.add_argument("input", type=Path)
    verify = sub.add_parser("verify", help="reopen and verify an existing snapshot")
    verify.add_argument("input", type=Path)
    verify.add_argument("--expected-sha256")
    output = sub.add_parser("export-plan", help="get review-identical default plan (no encoded export)")
    output.add_argument("input", type=Path)
    output.add_argument("--expected-sha256")
    decision = sub.add_parser("review", help="append a single local review decision to a new snapshot")
    decision.add_argument("input", type=Path)
    decision.add_argument("action", type=Path)
    decision.add_argument("--expected-sha256", required=True)
    for parser in (freeze, verify, output, decision):
        parser.add_argument("--output", type=Path, help="new file only; stdout by default")
    args = parent.parse_args(argv)
    try:
        raw = _read(args.input, cap=MAX_BYTES if args.command == "snapshot" else 3 * MAX_BYTES)
        if args.command == "snapshot":
            result = make_snapshot(raw)
        elif args.command == "verify":
            result = reopen_snapshot(raw, expected_sha256=args.expected_sha256)
        elif args.command == "export-plan":
            result = default_export_manifest(raw, expected_sha256=args.expected_sha256)
        else:
            action = _read(args.action, cap=32 * 1024)
            result = append_review(raw, action, expected_sha256=args.expected_sha256)
        body = json.dumps(result, ensure_ascii=True, indent=2, sort_keys=True, allow_nan=False) + "\n"
        _need(len(body) <= 3 * MAX_BYTES, "snapshot output exceeds its bounded reopen budget")
        if args.output is None:
            sys.stdout.write(body)
        else:
            with args.output.open("x", encoding="utf-8", newline="\n") as f:
                f.write(body)
    except (ValueError, RecursionError) as exc:
        message = str(exc) if isinstance(exc, LedgerError) else "invalid JSON or snapshot data"
        print("Ledger rejected: " + message, file=sys.stderr)
        return 2
    except OSError as exc:
        print("Ledger I/O: " + type(exc).__name__, file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
