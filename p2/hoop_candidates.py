"""P2 optional all-hoop candidate view from supplied, source-bound rows only."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
import json
import math
from pathlib import Path
import re
from statistics import median
import sys

from p2.hoop_timeline import ReplayError, SCHEMA as TIMELINE_SCHEMA, replay

SCHEMA = "daguabc.hoop_candidates.v1"
REPORT_SCHEMA = "daguabc.hoop_candidates.report.v1"
COORDINATE_SPACE = "unrotated_full_decoded_raster_square_pixels"
EXPERIMENT = "all_hoops_v1"
MAX_MS = 2**53 - 1
MAX_INPUT_BYTES = 16 * 1024 * 1024
MAX_FRAMES = 10000
MAX_BOXES_PER_FRAME = 128
MAX_BOX_ROWS = 100_000
DUPLICATE_IOU = 0.85
SUPPORT_GAP_MS = 3000
STABLE_SUPPORT = 2
MAX_SHIFT_FRACTION = .06
OBSERVATION = ("observed", "not_sampled", "decode_failed", "out_of_frame", "occluded")
IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}\Z")
SHA256 = re.compile(r"[A-Fa-f0-9]{64}\Z")


class CandidateError(ValueError):
    """Fail closed if timestamp/identity provenance or geometry is underspecified."""


def _require(valid, msg):
    if not valid:
        raise CandidateError(msg)


def _keys(obj, keys, where):
    _require(isinstance(obj, dict) and obj.keys() <= set(keys),
             f"{where}: only documented fields are allowed")


def _id(value, where):
    _require(isinstance(value, str) and IDENTIFIER.fullmatch(value), f"{where}: invalid id")
    return value


def _sha(value, where):
    _require(isinstance(value, str) and SHA256.fullmatch(value), f"{where}: invalid SHA-256")
    return value


def _integer(value, low, high, where):
    _require(type(value) is int and low <= value <= high, f"{where}: invalid integer")
    return value


def _number(value, low, high, where):
    _require(type(value) in (int, float) and low <= value <= high and math.isfinite(value),
             f"{where}: invalid or non-finite number")
    return value


def _rect(value, limits, where):
    _require(isinstance(value, list) and len(value) == 4, f"{where}: expected xyxy")
    x0, y0, x1, y1 = limits
    for i, n in enumerate(value):
        _number(n, x0 if i % 2 == 0 else y0, x1 if i % 2 == 0 else y1, where)
    _require(value[2] - value[0] >= 1 and value[3] - value[1] >= 1,
             f"{where}: degenerate or too small box")


def _validate(data):
    _keys(data, ("schema", "origin", "scan_id", "source", "frames",
                 "capture_receipt_id", "detector_revision_sha256"), "root")
    _require(data.get("schema") == SCHEMA, f"expected {SCHEMA}")
    origin = data.get("origin")
    _require(origin in ("synthetic", "retained"), "origin: synthetic or retained required")
    _id(data.get("scan_id"), "scan_id")
    if origin == "retained":
        _id(data.get("capture_receipt_id"), "capture_receipt_id")
        _sha(data.get("detector_revision_sha256"), "detector_revision_sha256")
    else:
        _require("capture_receipt_id" not in data and "detector_revision_sha256" not in data,
                 "a synthetic fixture cannot claim a retained detector capture")
    source = data.get("source")
    _keys(source, ("source_id", "revision_sha256", "stream_index", "time_base", "pts_kind",
                   "pts_origin_ticks", "width", "height", "viewport_xyxy", "coordinate_space"), "source")
    _id(source.get("source_id"), "source.source_id")
    _sha(source.get("revision_sha256"), "source.revision_sha256")
    _integer(source.get("stream_index"), 0, 65535, "source.stream_index")
    _require(source.get("coordinate_space") == COORDINATE_SPACE,
             "source.coordinate_space: explicit decoded square-pixel raster required")
    w = _integer(source.get("width"), 1, 100000, "source.width")
    h = _integer(source.get("height"), 1, 100000, "source.height")
    viewport = source.get("viewport_xyxy")
    _rect(viewport, (0, 0, w, h), "source.viewport_xyxy")
    _require(all(type(n) is int for n in viewport), "source.viewport_xyxy: integer edges required")
    _require(source.get("pts_kind") == ("container_pts" if origin == "retained" else "synthetic_pts"),
             "source.pts_kind: nominal FPS, requested and best-effort time are not exact PTS")
    time_base = source.get("time_base")
    _require(isinstance(time_base, list) and len(time_base) == 2, "source.time_base: [num, den] required")
    num, den = [_integer(n, 1, 10**9, "source.time_base") for n in time_base]
    tick_ms = Fraction(num * 1000, den)
    zero = _integer(source.get("pts_origin_ticks"), -MAX_MS, MAX_MS, "source.pts_origin_ticks")
    frames = data.get("frames")
    _require(isinstance(frames, list) and 0 < len(frames) <= MAX_FRAMES, "frames: invalid count")
    prev_index, prev_pts, last_segment = -1, -MAX_MS - 1, None
    frame_ids, segments, roles, count = set(), set(), {}, 0
    for i, f in enumerate(frames):
        where = f"frames[{i}]"
        _keys(f, ("frame_id", "presentation_index", "pts_ticks", "segment_id",
                  "boxes", "motion", "observation"), where)
        fid = _id(f.get("frame_id"), where + ".frame_id")
        _require(fid not in frame_ids, f"{where}: repeated physical frame id")
        frame_ids.add(fid)
        idx = _integer(f.get("presentation_index"), 0, MAX_MS, where + ".presentation_index")
        pts = _integer(f.get("pts_ticks"), -MAX_MS, MAX_MS, where + ".pts_ticks")
        _require(idx > prev_index and pts > prev_pts,
                 f"{where}: distinct presentation indices and strictly increasing native PTS required")
        _require(0 <= pts - zero <= MAX_MS and (pts - zero) * tick_ms <= MAX_MS,
                 f"{where}: PTS cannot be rebased losslessly into the timeline schema")
        prev_index, prev_pts = idx, pts
        segment = _id(f.get("segment_id"), where + ".segment_id")
        if segment != last_segment:
            _require(segment not in segments, f"{where}: noncontiguous camera segment")
            _require("motion" not in f, f"{where}: motion must not cross camera-segment starts")
            segments.add(segment)
            last_segment = segment
        if "motion" in f:
            motion = f["motion"]
            _keys(motion, ("reliable", "dx", "dy"), where + ".motion")
            _require(type(motion.get("reliable")) is bool, f"{where}: motion.reliable must be boolean")
            if motion["reliable"] or "dx" in motion or "dy" in motion:
                _number(motion.get("dx"), -w, w, where + ".motion.dx")
                _number(motion.get("dy"), -h, h, where + ".motion.dy")
        state = f.get("observation", "observed")
        boxes = f.get("boxes")
        _require(isinstance(boxes, list) and len(boxes) <= MAX_BOXES_PER_FRAME,
                 f"{where}: invalid box list")
        _require(state in OBSERVATION and (state == "observed" or not boxes),
                 f"{where}: absent observations cannot contain boxes")
        count += len(boxes)
        _require(count <= MAX_BOX_ROWS, "too many supplied box rows")
        ids, locks = set(), set()
        for j, row in enumerate(boxes):
            here = f"{where}.boxes[{j}]"
            _keys(row, ("id", "xyxy", "confidence", "lock"), here)
            key = _id(row.get("id"), here + ".id")
            _require(key not in ids, f"{here}: duplicate box id")
            ids.add(key)
            _rect(row.get("xyxy"), viewport, here + ".xyxy")
            _number(row.get("confidence"), 0, 1, here + ".confidence")
            if "lock" in row:
                lock = row["lock"]
                _keys(lock, ("hoop_id", "role", "receipt_id"), here + ".lock")
                if origin == "retained" or "receipt_id" in lock:
                    _id(lock.get("receipt_id"), here + ".lock.receipt_id")
                hid = _id(lock.get("hoop_id"), here + ".lock.hoop_id")
                role = lock.get("role")
                _require(role in ("competition", "auxiliary") and hid not in locks,
                         f"{here}: role invalid or physical hoop locked twice in one frame")
                _require(roles.setdefault(hid, role) == role, f"{here}: contradictory physical role")
                locks.add(hid)
    return tick_ms


def _box_order(box):
    return "lock" not in box, -box["confidence"], box["id"]


def _dimensions(rect):
    return rect[2] - rect[0], rect[3] - rect[1]


def _same_detection(a, b):
    """Tight IoU supports duplicate suppression, not physical role inference."""
    aa, bb = a["xyxy"], b["xyxy"]
    aw, ah = _dimensions(aa)
    bw, bh = _dimensions(bb)
    overlap = (max(0, min(aa[2], bb[2]) - max(aa[0], bb[0]))
               * max(0, min(aa[3], bb[3]) - max(aa[1], bb[1])))
    # Separate nearby rings (even overlapped) unless nearly the same footprint.
    return (overlap >= DUPLICATE_IOU * (aw * ah + bw * bh - overlap)
            and abs(aa[0] + aa[2] - bb[0] - bb[2]) <= .24 * min(aw, bw)
            and abs(aa[1] + aa[3] - bb[1] - bb[3]) <= .24 * min(ah, bh))


def _dedup(boxes):
    """Complete-link duplicate groups. No transitive bridge or lock collapse."""
    groups, ambiguous = [], set()
    for box in sorted(boxes, key=_box_order):
        close = []
        for i, members in enumerate(groups):
            flags = [_same_detection(box, member) for member in members]
            if any(flags):
                close.append((i, all(flags)))
        if len(close) == 1 and close[0][1] and "lock" not in box:
            groups[close[0][0]].append(box)
        else:
            if close:
                ambiguous.add(len(groups))
                ambiguous.update(i for i, _ in close)
            groups.append([box])
    return [{
        "id": entries[0]["id"],
        "xyxy": list(entries[0]["xyxy"]),
        "confidence": entries[0]["confidence"],
        "lock": dict(entries[0]["lock"]) if "lock" in entries[0] else None,
        "overlap_ambiguous": i in ambiguous,
        "members": [{"id": e["id"], "xyxy": list(e["xyxy"]), "confidence": e["confidence"]}
                    for e in sorted(entries, key=lambda e: e["id"])],
    } for i, entries in enumerate(groups)]


def _supports(a, b, trusted_motion):
    aw, ah = _dimensions(a)
    bw, bh = _dimensions(b)
    if max(aw, bw) > 1.25 * min(aw, bw) or max(ah, bh) > 1.5 * min(ah, bh):
        return False
    radius = min(36, max(1.5, min(aw, bw) * (.3 if trusted_motion else .15)))
    return math.hypot(a[0] + a[2] - b[0] - b[2], a[1] + a[3] - b[1] - b[3]) <= 2 * radius


def _shift(rect, dx, dy):
    return tuple(a + b for a, b in zip(rect, (dx, dy, dx, dy)))


def _refs(frame):
    return {k: frame[k] for k in ("frame_id", "presentation_index", "pts_ticks", "segment_id")}


@dataclass
class _Group:
    identifier: str
    segment: str
    epoch: int
    samples: list = field(default_factory=list)
    lock: dict | None = None
    lock_frame_id: str | None = None

    def add(self, frame, row):
        if row["lock"] and self.lock is None:
            self.lock = row["lock"]
            self.lock_frame_id = frame["frame_id"]
        self.samples.append({**_refs(frame), "box_id": row["id"], "xyxy": list(row["xyxy"]),
                             "confidence": row["confidence"]})

    def report(self):
        strongest = min(self.samples, key=lambda s: (-s["confidence"], s["pts_ticks"], s["box_id"]))
        support = len(self.samples)  # At most one member per presentation frame by construction.
        return {
            "candidate_id": self.identifier, "segment_id": self.segment, "support_epoch": self.epoch,
            "support_count": support, "stability": "multi_frame" if support >= STABLE_SUPPORT else "single_frame",
            "hoop_id": self.lock["hoop_id"] if self.lock else None,
            "role": self.lock["role"] if self.lock else "unknown",
            "lock_frame_id": self.lock_frame_id,
            "lock_receipt_id": self.lock.get("receipt_id") if self.lock else None,
            "median_confidence": median(s["confidence"] for s in self.samples),
            "preview": strongest, "support_frames": self.samples,
        }


@dataclass(frozen=True)
class _Anchor:
    group: _Group
    rect: tuple
    seen_ms: Fraction
    missing: bool = False


def _reduced(frames):
    return [{
        **_refs(f), "observation": f.get("observation", "observed"),
        "motion": dict(f["motion"]) if "motion" in f else None,
        "raw_box_count": len(f["boxes"]), "boxes": _dedup(f["boxes"]),
    } for f in frames]


def _registered_matches(active, observations, trusted_motion):
    forward, back = defaultdict(list), defaultdict(list)
    for row in observations:
        for anchor in active:
            if (not anchor.missing or trusted_motion) and _supports(
                    anchor.rect, row["xyxy"], trusted_motion):
                forward[row["id"]].append(anchor)
                back[anchor.group.identifier].append(row)
    return forward, back


def _conflicting_lock(active, observations, forward):
    for row in observations:
        if not row["lock"]:
            continue
        hid = row["lock"]["hoop_id"]
        spatial = forward[row["id"]]
        same = [a for a in active if a.group.lock and a.group.lock["hoop_id"] == hid]
        if same and not any(a.group.identifier == b.group.identifier for a in same for b in spatial):
            return True
        known = {a.group.lock["hoop_id"] for a in spatial if a.group.lock}
        if known and hid not in known:
            return True
    return False


def _groups(source, frames, tick_ms):
    active, all_groups = [], []
    epoch, segment, last_ms = 0, None, None
    width, height = source["width"], source["height"]
    for frame in frames:
        now = frame["pts_ticks"] * tick_ms
        m = frame["motion"]
        trusted_motion = bool(m and m["reliable"])
        dx, dy = (m["dx"], m["dy"]) if trusted_motion else (0, 0)
        reason = None
        if segment != frame["segment_id"]:
            reason = "declared_segment_start"
        elif m is not None and not trusted_motion:
            reason = "unreliable_motion"
        elif abs(dx) > width * MAX_SHIFT_FRACTION or abs(dy) > height * MAX_SHIFT_FRACTION:
            reason = "large_motion"
        elif now - last_ms > SUPPORT_GAP_MS:
            reason = "presentation_gap"
        if not reason:
            active = [_Anchor(a.group, _shift(a.rect, dx, dy), a.seen_ms, a.missing)
                      for a in active if now - a.seen_ms <= SUPPORT_GAP_MS]
            forwards, backwards = _registered_matches(active, frame["boxes"], trusted_motion)
            if _conflicting_lock(active, frame["boxes"], forwards):
                reason = "conflicting_lock"
            elif active and frame["boxes"] and not any(forwards.values()):
                reason = "no_compatible_geometry"
        if reason:
            epoch += 1
            active = []
            forwards, backwards = defaultdict(list), defaultdict(list)
        segment = frame["segment_id"]
        frame.update(support_epoch=epoch, support_epoch_start_reason=reason)
        new_active = []
        for row in frame["boxes"]:
            possible = forwards[row["id"]]
            picked = possible[0] if len(possible) == 1 and len(
                backwards[possible[0].group.identifier]) == 1 else None
            ambiguous = row["overlap_ambiguous"] or (bool(possible) and picked is None)
            if picked is None or ambiguous:
                g = _Group(f"cand-{len(all_groups) + 1:06d}", segment, epoch)
                all_groups.append(g)
            else:
                g = picked.group
            g.add(frame, row)
            row.update({
                "candidate_id": g.identifier,
                "association_ambiguous": ambiguous,
                # Sparse support never silently enables a frame-level competition ROI.
                "role": row["lock"]["role"] if row["lock"] else "unknown",
                "hoop_id": row["lock"]["hoop_id"] if row["lock"] else None,
            })
            new_active.append(_Anchor(g, tuple(row["xyxy"]), now))
        if trusted_motion:
            # A temporarily missing ring can contribute later only if every gap
            # step has a reliable background displacement. Never output a ghost row.
            new_active.extend(_Anchor(a.group, a.rect, a.seen_ms, True)
                              for a in active if not backwards[a.group.identifier])
        active, last_ms = new_active, now
    return [g.report() for g in all_groups]


def _full_frame(source):
    return source["viewport_xyxy"] == [0, 0, source["width"], source["height"]]


def _timeline_inputs(data, normalized):
    source = data["source"]
    _require(data["origin"] == "synthetic", "retained observations cannot impersonate synthetic timeline input")
    _require(_full_frame(source), "cropped observations cannot authorize a full-frame timeline ROI")
    origin = source["pts_origin_ticks"]
    sections = {}
    for f in normalized:
        key = f["segment_id"]
        section = sections.setdefault(key, {
            "declared_segment_id": key, "refs": [],
            "input": {"schema": TIMELINE_SCHEMA, "split": "synthetic", "width": source["width"],
                      "height": source["height"], "time_base": list(source["time_base"]), "frames": []},
        })
        box_rows = [{"id": row["id"], "xyxy": list(row["xyxy"]),
                     **({"lock": {k: row["lock"][k] for k in ("hoop_id", "role")}}
                        if row["lock"] else {})} for row in f["boxes"]]
        row = {"source_pts": f["pts_ticks"] - origin, "boxes": box_rows,
               "observation": f["observation"]}
        if f["motion"] is not None:
            row["motion"] = dict(f["motion"])
        section["refs"].append(_refs(f))
        section["input"]["frames"].append(row)
    return {
        "schema": "daguabc.hoop_candidates.timeline_adapter.v1",
        "source_id": source["source_id"], "source_revision_sha256": source["revision_sha256"],
        "stream_index": source["stream_index"], "pts_origin_ticks": origin,
        "sections": list(sections.values()),
    }


def timeline_inputs(data):
    """Pure adapter: one validated synthetic timeline document per source segment."""
    _validate(data)
    return _timeline_inputs(data, _reduced(data["frames"]))


def build_view(data, *, include_timeline=False):
    """Produce only an optional shadow view. No files, models or detector calls."""
    _require(type(include_timeline) is bool, "include_timeline must be boolean")
    tick_ms = _validate(data)
    source = data["source"]
    frames = _reduced(data["frames"])
    groups = _groups(source, frames, tick_ms)
    roles = Counter(g["role"] for g in groups)
    report = {
        "schema": REPORT_SCHEMA, "mode": EXPERIMENT, "scope": "shadow_only",
        "origin": data["origin"], "scan_id": data["scan_id"],
        "source": {**source, "time_base": list(source["time_base"]),
                   "viewport_xyxy": list(source["viewport_xyxy"])},
        "timestamp_provenance_verified": False, "independently_verified": False,
        "warning": ("Candidate rows only: not exhaustive hoop discovery, role determination, "
                    "source PTS verification, ball tracking or accuracy evidence."),
        "view_extent": "full_frame_declared" if _full_frame(source) else "cropped",
        "policy": {"duplicate_iou": DUPLICATE_IOU, "minimum_multi_frame_support": STABLE_SUPPORT,
                   "max_sparse_support_gap_ms": SUPPORT_GAP_MS,
                   "max_motion_axis_fraction": MAX_SHIFT_FRACTION},
        "summary": {
            "presentation_frames": len(frames),
            "frames_with_observed_boxes": sum(bool(f["boxes"]) for f in frames),
            "raw_box_rows": sum(f["raw_box_count"] for f in frames),
            "reduced_box_rows": sum(len(f["boxes"]) for f in frames),
            "candidate_groups": len(groups),
            "multi_frame_candidate_groups": sum(g["stability"] == "multi_frame" for g in groups),
            "role_counts_candidate_groups_not_physical_totals": {
                r: roles[r] for r in ("competition", "auxiliary", "unknown")
            },
        },
        "candidates": groups, "frames": frames,
    }
    if data["origin"] == "retained":
        report["capture_receipt_id"] = data["capture_receipt_id"]
        report["detector_revision_sha256"] = data["detector_revision_sha256"]
    if include_timeline:
        adapter = _timeline_inputs(data, frames)
        for section in adapter["sections"]:
            section["replay"] = replay(section["input"])
        report["timeline"] = adapter
    return report


def _unique(pairs):
    obj = dict(pairs)
    _require(len(pairs) == len(obj), "duplicate JSON key")
    return obj


def _nonfinite(_):
    raise CandidateError("non-finite number")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="explicit source-bound hoop box manifest, not a media file")
    parser.add_argument("--experimental-all-hoops-v1", action="store_true", required=True,
                        help="required explicit opt-in; never a production default")
    parser.add_argument("--with-timeline", action="store_true", help="also replay full-frame synthetic input")
    parser.add_argument("--output", type=Path, help="new local JSON report, default stdout")
    args = parser.parse_args(argv)
    try:
        with args.input.open("rb") as f:
            raw = f.read(MAX_INPUT_BYTES + 1)
        _require(len(raw) <= MAX_INPUT_BYTES, "input exceeds 16 MiB")
        manifest = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique, parse_constant=_nonfinite)
        output = json.dumps(build_view(manifest, include_timeline=args.with_timeline),
                            ensure_ascii=True, sort_keys=True, indent=2, allow_nan=False)
        if args.output:
            with args.output.open("x", encoding="utf-8", newline="\n") as f:
                f.write(output + "\n")
        else:
            print(output)
    except (ValueError, RecursionError) as exc:
        detail = str(exc) if isinstance(exc, (CandidateError, ReplayError)) else "invalid JSON/UTF-8"
        print(f"Invalid hoop-candidate input: {detail}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"Hoop-candidate I/O error: {type(exc).__name__}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
