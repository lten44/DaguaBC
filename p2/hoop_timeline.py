"""P2 shadow replay for synthetic rim boxes, not a detector or product setting."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from fractions import Fraction
import json
import math
from pathlib import Path
import sys

SCHEMA = "daguabc.hoop_timeline.v1"
MAX_GAP_MS = 750
MAX_SHIFT_FRAC = 0.06
MAX_TICKS = 2**53 - 1
OBSERVATIONS = ("observed", "not_sampled", "decode_failed", "out_of_frame", "occluded")


class ReplayError(ValueError):
    """Invalid synthetic observations; do not guess a coordinate or identity."""


def _check(ok, message):
    if not ok:
        raise ReplayError(message)


def _keys(obj, allowed, path):
    _check(isinstance(obj, dict) and set(obj) <= set(allowed),
           f"{path}: expected an object with documented fields only")


def _name(value, path):
    _check(isinstance(value, str) and value == value.strip() and 0 < len(value) <= 128
           and value.isprintable(), f"{path}: invalid id")
    return value


def _int(value, minimum, maximum, path):
    _check(type(value) is int and minimum <= value <= maximum, f"{path}: invalid integer")
    return value


def _pixel(value, limit, path):
    _check(type(value) in (float, int) and -limit <= value <= limit and math.isfinite(value),
           f"{path}: invalid pixel value")
    return value


def _validate(data):
    _keys(data, ("schema", "split", "width", "height", "time_base", "frames"), "root")
    _check(data.get("schema") == SCHEMA and data.get("split") == "synthetic",
           f"expected {SCHEMA} and split=synthetic")
    w = _int(data.get("width"), 1, 100000, "width")
    h = _int(data.get("height"), 1, 100000, "height")
    frames = data.get("frames")
    _check(isinstance(frames, list) and frames, "nonempty frames required")
    time_base = data.get("time_base", [1, 1000])
    _check(isinstance(time_base, list) and len(time_base) == 2, "time_base: [num, den] required")
    num, den = [_int(v, 1, 10**9, "time_base") for v in time_base]
    tick_ms = Fraction(num * 1000, den)
    field = "source_pts" if "time_base" in data else "pts_ms"
    previous = -1
    roles = {}
    for i, f in enumerate(frames):
        where = f"frames[{i}]"
        _keys(f, (field, "cut", "motion", "boxes", "observation"), where)
        pts = _int(f.get(field), 0, MAX_TICKS, where + "." + field)
        _check(pts > previous, f"{where}: PTS must strictly increase; group simultaneous boxes")
        _check(pts * tick_ms <= MAX_TICKS, f"{where}: PTS too large")
        previous = pts
        _check(type(f.get("cut", False)) is bool, f"{where}: cut must be boolean")
        if "motion" in f:
            m = f["motion"]
            _keys(m, ("reliable", "dx", "dy"), where + ".motion")
            _check(type(m.get("reliable")) is bool, f"{where}: motion.reliable required")
            if m["reliable"] or "dx" in m or "dy" in m:
                _pixel(m.get("dx"), w, where + ".motion.dx")
                _pixel(m.get("dy"), h, where + ".motion.dy")
        boxes = f.get("boxes")
        _check(isinstance(boxes, list), f"{where}: boxes must be an explicit list")
        observation = f.get("observation", "observed")
        _check(observation in OBSERVATIONS and (observation == "observed" or not boxes),
               f"{where}: unavailable observations cannot include visible boxes")
        ids, locks = set(), set()
        for j, b in enumerate(boxes):
            box_path = f"{where}.boxes[{j}]"
            _keys(b, ("id", "xyxy", "lock"), box_path)
            key = _name(b.get("id"), box_path)
            _check(key not in ids, f"{box_path}: duplicate observation id")
            ids.add(key)
            rect = b.get("xyxy")
            _check(isinstance(rect, list) and len(rect) == 4, f"{box_path}: xyxy required")
            for x, limit in zip(rect, (w, h, w, h)):
                _pixel(x, limit, box_path)
            x0, y0, x1, y1 = rect
            _check(x0 >= 0 and y0 >= 0 and x1 - x0 >= 1 and y1 - y0 >= 1,
                   f"{box_path}: invalid box bounds")
            if "lock" in b:
                lock = b["lock"]
                _keys(lock, ("hoop_id", "role"), box_path + ".lock")
                hid = _name(lock.get("hoop_id"), box_path + ".lock.hoop_id")
                role = lock.get("role")
                _check(role in ("competition", "auxiliary"), f"{box_path}: invalid lock role")
                _check(hid not in locks, f"{box_path}: physical hoop used twice in one frame")
                _check(roles.setdefault(hid, role) == role, f"{box_path}: contradictory role")
                locks.add(hid)
    return field, tick_ms


def _ms(value):
    return int(value + Fraction(1, 2))


def _geometry(box, w, h):
    """Bounded, nested, half-open source-pixel ROIs. These are trial ratios."""
    x0, y0, x1, y1 = box
    d = x1 - x0
    cx = (x0 + x1) / 2

    def bounds(half, above, below):
        raw = [math.floor(cx - half * d), math.floor(y0 - above * d),
               math.ceil(cx + half * d), math.ceil(y1 + below * d)]
        clipped = [max(0, raw[0]), max(0, raw[1]), min(w, raw[2]), min(h, raw[3])]
        return clipped, clipped != raw

    evidence, e_clip = bounds(.75, .4, 1.25)
    search, s_clip = bounds(3, 4, 2.5)
    return {"evidence_xyxy": evidence, "search_xyxy": search, "evidence_clipped": e_clip,
            "search_clipped": s_clip, "tiny": d < 4 or y1 - y0 < 2}


@dataclass(frozen=True)
class _Track:
    visual_id: str
    rect: tuple
    seen: Fraction
    hoop_id: str | None = None
    role: str = "unknown"
    missing: bool = False
    bridge_ok: bool = True

    def shifted(self, dx, dy):
        return replace(self, rect=tuple(v + delta for v, delta in zip(self.rect, (dx, dy, dx, dy))))


def _close(prev, curr, trusted_motion):
    """Conservative center/scale gate; *not* nearest-neighbor selection."""
    x0, y0, x1, y1 = prev
    a, b, c, d = curr
    widths, heights = (x1 - x0, c - a), (y1 - y0, d - b)
    if max(widths) > 1.25 * min(widths) or max(heights) > 1.5 * min(heights):
        return False
    radius = min(24, max(1.5, min(widths) * (.25 if trusted_motion else .15)))
    return math.hypot(x0 + x1 - a - c, y0 + y1 - b - d) <= 2 * radius


def _associations(tracks, boxes, motion_ok):
    """Match only reciprocal unique neighbors; preserve all ambiguous proposals."""
    forward, backward = defaultdict(list), defaultdict(list)
    for b in boxes:
        for t in tracks:
            if _close(t.rect, b["xyxy"], motion_ok):
                forward[b["id"]].append(t)
                backward[t.visual_id].append(b)
    pairs, ambiguous = {}, set()
    for b in boxes:
        key, options = b["id"], forward[b["id"]]
        if len(options) == 1 and len(backward[options[0].visual_id]) == 1:
            t = options[0]
            if not t.missing or (t.bridge_ok and motion_ok):
                pairs[key] = t
            else:
                ambiguous.add(key)
        elif options:
            ambiguous.add(key)
    # Two observations can represent two nearby rings or a detector duplicate.
    # Keep both rows. A click on each remains authoritative; never NMS by distance.
    for i, b in enumerate(boxes):
        for other in boxes[:i]:
            if _close(b["xyxy"], other["xyxy"], True):
                ambiguous.update((b["id"], other["id"]))
    return pairs, ambiguous, forward, backward


def _break_reason(frame, tracks, boxes, now, w, h, motion_ok, forward):
    if frame.get("cut"):
        return "cut"
    m = frame.get("motion")
    if m is not None and not motion_ok:
        return "unreliable_motion"
    if m and (abs(m["dx"]) > w * MAX_SHIFT_FRAC or abs(m["dy"]) > h * MAX_SHIFT_FRAC):
        return "large_motion"
    if any(t.role == "competition" and now - t.seen > MAX_GAP_MS for t in tracks):
        return "target_timeout"
    if tracks and all(now - t.seen > MAX_GAP_MS for t in tracks):
        return "observation_timeout"
    if tracks and boxes and not any(forward.values()):
        return "geometry_jump"
    for box in boxes:
        if "lock" not in box:
            continue
        existing = [t for t in tracks if t.hoop_id == box["lock"]["hoop_id"]]
        if existing and existing[0] not in forward[box["id"]]:
            return "physical_id_moved"
        known = {t.hoop_id for t in forward[box["id"]] if t.hoop_id is not None}
        if known and box["lock"]["hoop_id"] not in known:
            return "physical_id_changed"
    return None


def _row(box, track, source, ambiguous, width, height):
    roi = _geometry(track.rect, width, height) if track.hoop_id is not None else None
    if track.role == "unknown":
        reason = "ambiguous" if ambiguous else "needs_role"
    elif track.role == "auxiliary":
        reason = "auxiliary"
    elif roi["tiny"]:
        reason = "tiny_geometry"
    elif roi["evidence_clipped"]:
        reason = "truncated_evidence"
    else:
        reason = "confirmed_target"
    return {
        "id": box["id"], "xyxy": list(track.rect), "visual_id": track.visual_id,
        "hoop_id": track.hoop_id, "role": track.role, "identity_source": source,
        "ambiguous_geometry": ambiguous, "roi": roi, "reason": reason,
        "eligible_for_competition_roi": reason == "confirmed_target",
    }


def replay(payload):
    """Replay supplied observations. No image processing, guessing or scoring."""
    field, tick_ms = _validate(payload)
    w, h = payload["width"], payload["height"]
    output, tracks, recoveries = [], [], []
    previous_targets, pending = set(), {}
    segment, created = 1, 0
    breaks = Counter()
    for index, frame in enumerate(payload["frames"]):
        now = frame[field] * tick_ms
        boxes = sorted(frame["boxes"], key=lambda b: b["id"])
        m = frame.get("motion", {})
        motion_ok = m.get("reliable", False)
        dx, dy = (m["dx"], m["dy"]) if motion_ok else (0, 0)
        shifted = [t.shifted(dx, dy) for t in tracks]
        recent = [t for t in shifted if now - t.seen <= MAX_GAP_MS]
        pairs, ambiguous, forward, backward = _associations(recent, boxes, motion_ok)
        reason = _break_reason(frame, shifted, boxes, now, w, h, motion_ok, forward) if index else None
        if reason:
            breaks[reason] += 1
            segment += 1
            recent = []
            pairs, ambiguous, _, backward = _associations([], boxes, motion_ok)
            for hid in previous_targets:
                pending.setdefault(hid, now)
        segment_id = f"s{segment:04d}"
        visible, next_tracks = [], []
        claimed = {b["lock"]["hoop_id"] for b in boxes if "lock" in b}
        for box in boxes:
            key, lock = box["id"], box.get("lock")
            prior = pairs.get(key) if key not in ambiguous else None
            if prior and prior.hoop_id in claimed and not lock:
                prior = None
                ambiguous.add(key)
            if prior is None:
                created += 1
                visual_id = f"{segment_id}.v{created:06d}"
            else:
                visual_id = prior.visual_id
            if lock:
                hoop, role, source = lock["hoop_id"], lock["role"], "explicit"
            elif prior and prior.hoop_id is not None:
                hoop, role, source = prior.hoop_id, prior.role, "tracked"
            else:
                hoop, role, source = None, "unknown", "none"
            track = _Track(visual_id, tuple(box["xyxy"]), now, hoop, role)
            next_tracks.append(track)
            visible.append(_row(box, track, source, key in ambiguous, w, h))

        # No stale geometry in output during a missed observation. Short bridges
        # require positive displacement evidence for every step, including return.
        for t in recent:
            if not backward.get(t.visual_id) and (t.hoop_id is None or t.hoop_id not in claimed):
                next_tracks.append(replace(t, missing=True, bridge_ok=t.bridge_ok and motion_ok))
        tracks = next_tracks
        current_targets = {r["hoop_id"] for r in visible if r["role"] == "competition"}
        for hid in previous_targets - current_targets:
            pending.setdefault(hid, now)
        for row in visible:
            hid = row["hoop_id"]
            if hid in pending:
                start = pending.pop(hid)
                recoveries.append({
                    "hoop_id": hid, "camera_segment_id": segment_id,
                    "first_unavailable_ms": _ms(start), "recovered_ms": _ms(now),
                    "elapsed_ms": _ms(now - start), "method": row["identity_source"],
                })
        previous_targets = current_targets
        output.append({
            "source_pts": frame[field], "pts_ms": _ms(now),
            "camera_segment_id": segment_id, "break_reason": reason,
            "observation": frame.get("observation", "observed"),
            "visible_candidate_count": len(visible),
            "confirmed_physical_count": sum(r["hoop_id"] is not None for r in visible),
            "eligible_target_ids": sorted(r["hoop_id"] for r in visible if r["eligible_for_competition_roi"]),
            "pending_target_ids": sorted(pending),
            "boxes": visible,
        })

    return {
        "schema": "daguabc.hoop_timeline.report.v1",
        "split": "synthetic", "scope": "shadow_only", "independently_verified": False,
        "warning": "Pre-supplied synthetic boxes and confirmations. Not video detection, UX or accuracy evidence.",
        "width": w, "height": h, "time_base": list(payload.get("time_base", [1, 1000])),
        "policy": {"max_gap_ms": MAX_GAP_MS, "max_background_axis_fraction": MAX_SHIFT_FRAC},
        "summary": {
            "samples": len(output), "segments": segment, "breaks": dict(breaks),
            "visual_tracks_created": created,
            "frames_with_eligible_target": sum(bool(f["eligible_target_ids"]) for f in output),
            "frames_without_visible_boxes": sum(not f["boxes"] for f in output),
            "unknown_box_rows": sum(r["role"] == "unknown" for f in output for r in f["boxes"]),
            "ambiguous_box_rows": sum(r["ambiguous_geometry"] for f in output for r in f["boxes"]),
            "explicit_locks": sum(r["identity_source"] == "explicit" for f in output for r in f["boxes"]),
            "pending_target_ids": sorted(pending),
        },
        "recoveries": recoveries, "frames": output,
    }


def _unique(pairs):
    obj = dict(pairs)
    _check(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def _nonfinite(_):
    raise ReplayError("non-finite number")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="synthetic rim observations (UTF-8 JSON)")
    parser.add_argument("--output", type=Path, help="new local JSON report; no overwrites")
    args = parser.parse_args(argv)
    try:
        payload = json.loads(args.input.read_text("utf-8-sig"),
                             object_pairs_hook=_unique, parse_constant=_nonfinite)
        data = json.dumps(replay(payload), ensure_ascii=True, sort_keys=True, indent=2, allow_nan=False)
        if args.output:
            with args.output.open("x", encoding="utf-8", newline="\n") as f:
                f.write(data + "\n")
        else:
            print(data)
    except (ValueError, RecursionError) as exc:
        message = str(exc) if isinstance(exc, ReplayError) else "invalid JSON/UTF-8"
        print(f"Invalid replay: {message}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"Replay I/O error: {type(exc).__name__}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
