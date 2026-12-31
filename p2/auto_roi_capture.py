"""Opt-in, bounded local FFmpeg/ONNX hoop-capture experiment. No default hooks."""
from __future__ import annotations

import argparse
from bisect import bisect_left
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import stat
import subprocess
import sys
import time

from p2.hoop_candidates import COORDINATE_SPACE, SCHEMA as CANDIDATE_SCHEMA

FLAG = "--experimental-capture-hoops-v1"
SCHEMA = "daguabc.auto-roi.capture.v1"
UNKNOWN_SAR_FLAG = "--allow-unknown-sar-coded-pixels"
UNCALIBRATED_SPACE = "unrotated_decoded_raster_display_sar_unknown"
MAX_PREFIX_MS = 20_000
MAX_SAMPLES = 12
MAX_PREFIX_FRAMES = 4800
MAX_PIXELS = 4096 * 2304
MAX_SAFE_INTEGER = 2**53 - 1
MAX_SOURCE_BYTES = 32 * 1024**3
MAX_BINARY_BYTES = 768 * 1024**2
MAX_PROBE_BYTES = 4 * 1024**2
MAX_FRAMEHASH_BYTES = 32 * 1024
MAX_HASH_SECONDS = 120
PROBE_SECONDS = 45
DECODE_SECONDS = 70
HOOP_NAMES = {"hoop", "rim", "basketball hoop", "basketball_hoop"}
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,75}\Z")
SHA = re.compile(r"[a-fA-F0-9]{64}\Z")
PTS = re.compile(r"-?(0|[1-9][0-9]{0,18})\Z")
TB = re.compile(r"([1-9][0-9]{0,8})/([1-9][0-9]{0,8})\Z")
FFPROBE_FIELDS = (
    "stream=index,codec_type,width,height,time_base,sample_aspect_ratio,start_pts:"
    "stream_tags=rotate:stream_side_data=side_data_type,rotation,displaymatrix:"
    "stream_disposition=attached_pic:"
    "frame=media_type,stream_index,pts,best_effort_timestamp,width,height,sample_aspect_ratio:"
    "frame_side_data=side_data_type,rotation,displaymatrix"
)


class CaptureError(RuntimeError):
    """Safe-to-display experiment error, no file paths or process logs."""


def _need(condition, message):
    if not condition:
        raise CaptureError(message)


def _native_int(value):
    if isinstance(value, str) and PTS.fullmatch(value):
        value = int(value)
    return value if type(value) is int and -MAX_SAFE_INTEGER <= value <= MAX_SAFE_INTEGER else None


def _integer(value, lo, hi, desc):
    _need(type(value) is int and lo <= value <= hi, f"Invalid {desc}.")
    return value


def _sha_text(value):
    _need(isinstance(value, str) and SHA.fullmatch(value), "Expected SHA-256 is invalid.")
    return value.lower()


def _timestamp_base(value):
    _need(isinstance(value, str) and TB.fullmatch(value), "Missing or invalid native stream time_base.")
    a, b = map(int, value.split("/"))
    return Fraction(a, b)


def _safe_path(value, *, absolute=False):
    p = Path(value)
    _need(not absolute or p.is_absolute(), "Use an explicit absolute path to a trusted local tool.")
    _need(not str(p).startswith(("\\\\", "//")), "Network and device paths are not supported.")
    resolved = p.resolve(strict=True)
    _need(not str(resolved).startswith(("\\\\", "//")), "Resolved input must also be local.")
    return resolved


def _stamp(path):
    s = path.stat()
    _need(stat.S_ISREG(s.st_mode), "Only local regular files can be used.")
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


@dataclass(frozen=True)
class _File:
    supplied: Path
    path: Path
    stamp: tuple
    sha256: str

    def verify_unchanged(self):
        _need(_safe_path(self.supplied) == self.path and _stamp(self.path) == self.stamp,
              "A local input or tool changed during capture; evidence discarded.")


def _local_file(value, *, max_bytes, absolute=False):
    path = _safe_path(value, absolute=absolute)
    stamp = _stamp(path)
    _need(0 < stamp[2] <= max_bytes, "Empty file or local input exceeds size limit.")
    digest, remaining = hashlib.sha256(), stamp[2]
    start = time.monotonic()
    with path.open("rb") as f:
        while remaining:
            chunk = f.read(min(4 << 20, remaining))
            _need(chunk and time.monotonic() - start <= MAX_HASH_SECONDS,
                  "Local fingerprint read truncated or exceeded its time budget.")
            digest.update(chunk)
            remaining -= len(chunk)
        _need(not f.read(1), "Local file grew while being fingerprinted.")
    result = _File(Path(value), path, stamp, digest.hexdigest())
    result.verify_unchanged()
    return result


def _command(tool, args, *, stdout_cap, stderr_cap, timeout):
    """Bound both pipes concurrently; never execute a shell or write a frame file."""
    stop = time.monotonic() + timeout
    with subprocess.Popen([str(tool), *args], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, shell=False,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
        assert proc.stdout is not None and proc.stderr is not None
        with ThreadPoolExecutor(max_workers=2) as pool:
            tasks = {
                pool.submit(proc.stdout.read, stdout_cap + 1): ("stdout", stdout_cap),
                pool.submit(proc.stderr.read, stderr_cap + 1): ("stderr", stderr_cap),
            }
            outputs = {}
            try:
                while tasks:
                    remaining = stop - time.monotonic()
                    _need(remaining > 0, "Local decoder exceeded its time budget.")
                    done, _ = wait(tuple(tasks), timeout=remaining, return_when=FIRST_COMPLETED)
                    _need(done, "Local decoder exceeded its time budget.")
                    for future in done:
                        name, limit = tasks.pop(future)
                        data = future.result()
                        _need(len(data) <= limit, "Local decoder exceeded its bounded pipe size.")
                        outputs[name] = data
                _need(proc.wait(max(.001, stop - time.monotonic())) == 0,
                      "Local FFmpeg or FFprobe command failed.")
            except subprocess.TimeoutExpired as exc:
                raise CaptureError("Local decoder did not stop within its time budget.") from exc
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
    return outputs["stdout"], outputs["stderr"]


def _version(tool, kind):
    _need(tool.path.name.lower() in (kind, kind + ".exe"),
          f"Expected the trusted local {kind} executable, not a wrapper.")
    out, err = _command(tool.path, ["-version"], stdout_cap=32768, stderr_cap=1024, timeout=10)
    match = re.match(rb"^" + kind.encode() + rb" version ([A-Za-z0-9_.+~-]{1,150})[ \t]", out)
    _need(match and not err, f"Unexpected {kind} version response.")
    return match[1].decode("ascii")


def _nonidentity_transform(obj):
    tags, side = obj.get("tags", {}), obj.get("side_data_list", [])
    _need(isinstance(tags, dict) and isinstance(side, list) and all(isinstance(x, dict) for x in side),
          "Unusable source display-transform metadata.")
    return (("rotate" in tags and _native_int(tags["rotate"]) not in (0, 360))
            or any("rotation" in x or "displaymatrix" in x or x.get("side_data_type") == "Display Matrix"
                   for x in side))


@dataclass(frozen=True)
class _DecodedPts:
    presentation_index: int
    pts_ticks: int


@dataclass(frozen=True)
class _Stream:
    index: int
    time_base: Fraction
    width: int
    height: int
    prefix_pts: tuple[_DecodedPts, ...]
    sar_status: str

    @property
    def frame_bytes(self):
        return 3 * self.width * self.height


def _sar_status(obj):
    value = obj.get("sample_aspect_ratio")
    if value == "1:1":
        return "explicit_square"
    if value in (None, "N/A", "0:1"):
        return "unknown"
    raise CaptureError("Declared non-square or invalid sample aspect ratio is unsupported.")


def _parse_probe(raw, stream_index, *, allow_unknown_sar=False):
    data = json.loads(raw)
    _need(isinstance(data, dict), "Unexpected FFprobe response.")
    streams, frames = data.get("streams"), data.get("frames")
    _need(isinstance(streams, list) and len(streams) == 1 and isinstance(streams[0], dict),
          "Select exactly one absolute source video stream index.")
    stream = streams[0]
    disposition = stream.get("disposition", {})
    _need(stream.get("codec_type") == "video" and _native_int(stream.get("index")) == stream_index
          and isinstance(disposition, dict) and disposition.get("attached_pic", 0) in (0, "0"),
          "Selected source stream is not an ordinary video stream.")
    w, h = _native_int(stream.get("width")), _native_int(stream.get("height"))
    _need(w is not None and h is not None and 0 < w <= 4096 and 0 < h <= 4096 and w * h <= MAX_PIXELS,
          "Unsupported source raster or larger than bounded 4K scan.")
    _need(not _nonidentity_transform(stream), "Source has a nonidentity or ambiguous display transform.")
    sar_status = _sar_status(stream)
    _need(sar_status == "explicit_square" or allow_unknown_sar is True,
          "Source SAR is unknown; use the explicit coded-pixel diagnostic opt-in for uncalibrated boxes only.")
    tb = _timestamp_base(stream.get("time_base"))
    _need(isinstance(frames, list) and 0 < len(frames) <= MAX_PREFIX_FRAMES,
          "Missing or oversized decoded source prefix.")
    rows, previous = [], None
    for i, f in enumerate(frames):
        _need(isinstance(f, dict) and f.get("media_type") == "video"
              and _native_int(f.get("stream_index")) == stream_index, "Incorrect decoded source stream.")
        _need(_native_int(f.get("width")) == w and _native_int(f.get("height")) == h
              and not _nonidentity_transform(f),
              "Source geometry changes or has a nonidentity display transform.")
        _sar_status(f)  # A per-frame non-square declaration also blocks the diagnostic.
        pts = _native_int(f.get("pts"))
        _need(pts is not None and (previous is None or pts > previous),
              "Exact source PTS missing or not strictly increasing; best-effort/nominal time is not accepted.")
        best_effort = _native_int(f.get("best_effort_timestamp"))
        _need(best_effort is None or best_effort == pts,
              "Decoded best-effort and explicit source PTS disagree.")
        rows.append(_DecodedPts(i, pts))
        previous = pts
    return _Stream(stream_index, tb, w, h, tuple(rows), sar_status)


def _seconds(ms):
    return f"{ms // 1000}.{ms % 1000:03d}"


def _mov_input(path):
    # No playlists, URL inputs, MOV external media references or implicit seek.
    return ["-f", "mov", "-protocol_whitelist", "file", "-enable_drefs", "0",
            "-use_absolute_path", "0", "-i", str(path)]


def _probe(tool, media, stream_index, end_ms, *, allow_unknown_sar=False):
    out, err = _command(tool.path, [
        "-hide_banner", "-v", "error", "-threads", "2",
        "-read_intervals", f"%+{_seconds(end_ms + 1800)}",
        "-select_streams", str(stream_index), "-show_frames", "-show_streams",
        "-show_entries", FFPROBE_FIELDS, "-of", "json", *_mov_input(media.path),
    ], stdout_cap=MAX_PROBE_BYTES, stderr_cap=MAX_FRAMEHASH_BYTES, timeout=PROBE_SECONDS)
    _need(not err, "FFprobe reported an error; source PTS was not bound.")
    return _parse_probe(out, stream_index, allow_unknown_sar=allow_unknown_sar)


def _select(stream, start_ms, end_ms, interval_ms, max_samples):
    base = stream.time_base * 1000
    ticks = [x.pts_ticks for x in stream.prefix_pts]
    zero = ticks[0]
    last, planned = -1, []
    stop = zero + Fraction(end_ms, 1) / base
    for ms in range(start_ms, end_ms, interval_ms):
        pos = bisect_left(ticks, zero + Fraction(ms, 1) / base, max(last, 0))
        if pos == len(ticks) or ticks[pos] >= stop:
            break
        if pos != last:
            planned.append((ms, stream.prefix_pts[pos]))
            last = pos
        if len(planned) == max_samples:
            break
    _need(planned, "No exact source frames fell in the requested prefix sample window.")
    return planned


def _parse_framehash(raw, stream, plan):
    headers, rows = {}, []
    try:
        text = raw.decode("ascii").strip()
    except UnicodeError as exc:
        raise CaptureError("Invalid decoder framehash receipt.") from exc
    for line in text.splitlines():
        if line.startswith("#stream#"):
            continue
        if line.startswith("#"):
            field, delim, value = line.partition(":")
            _need(delim and field not in headers, "Invalid or repeated decoder framehash header.")
            headers[field] = value.strip()
        else:
            fields = [s.strip() for s in line.split(",")]
            _need(len(fields) == 6 and all(_native_int(s) is not None for s in fields[:5])
                  and SHA.fullmatch(fields[5]), "Unexpected decoder error or malformed checksum row.")
            rows.append((*map(int, fields[:5]), fields[5].lower()))
    _need(headers.get("#format") == "frame checksums" and headers.get("#version") == "2"
          and headers.get("#hash") == "SHA256" and headers.get("#codec_id 0") == "rawvideo"
          and headers.get("#media_type 0") == "video",
          "Decoder did not emit raw SHA-256 frame checksums.")
    packet_sar = headers.get("#sar 0")
    valid_sar = ("1/1",) if stream.sar_status == "explicit_square" else ("0/1", "1/1")
    _need(packet_sar in valid_sar, "Decoded framehash sample aspect ratio conflicts with the source contract.")
    _need(_timestamp_base(headers.get("#tb 0")) == stream.time_base
          and headers.get("#dimensions 0") == f"{stream.width}x{stream.height}",
          "Framehash time base or source raster differs.")
    _need(len(rows) == len(plan), "Not all requested presentation frames had checksum rows.")
    hashes = []
    for (index, dts, pts, duration, width, digest), (_, expected) in zip(rows, plan):
        _need(index == 0 and dts == pts == expected.pts_ticks and width == stream.frame_bytes
              and duration >= 0, "Raw emitted packet is not an exact match for its planned source frame.")
        hashes.append(digest)
    return hashes


def _validate_packets(raw, checksum, stream, plan):
    exact_bytes = stream.frame_bytes * len(plan)
    _need(len(raw) == exact_bytes, "Unexpected selected BGR byte count; no frame was rebound.")
    hashes = _parse_framehash(checksum, stream, plan)
    view = memoryview(raw)
    for i, expected in enumerate(hashes):
        packet = view[i * stream.frame_bytes:(i + 1) * stream.frame_bytes]
        _need(hashlib.sha256(packet).hexdigest() == expected,
              "Raw BGR bytes did not match their same-decode timestamp checksum.")
    return view, hashes


def _decode(tool, media, stream, plan):
    expr = "+".join(f"eq(n,{f.presentation_index})" for _, f in plan)
    tb = f"{stream.time_base.numerator}/{stream.time_base.denominator}"
    stdout, stderr = _command(tool.path, [
        "-hide_banner", "-nostats", "-nostdin", "-loglevel", "error", "-xerror",
        "-copyts", "-noautorotate", "-threads", "2", *_mov_input(media.path),
        "-map", f"0:{stream.index}", "-an", "-sn", "-dn",
        "-vf", f"select='{expr}',format=bgr24",
        "-c:v", "rawvideo", "-threads:v", "1", "-fps_mode", "passthrough",
        "-enc_time_base", tb, "-frames:v", str(len(plan)), "-f", "tee",
        "[f=rawvideo:avoid_negative_ts=disabled]pipe:1|"
        "[f=framehash:hash=sha256:avoid_negative_ts=disabled]pipe:2",
    ], stdout_cap=stream.frame_bytes * len(plan), stderr_cap=MAX_FRAMEHASH_BYTES,
       timeout=DECODE_SECONDS)
    return _validate_packets(stdout, stderr, stream, plan)


def _is_hoop(name):
    return str(name).strip().lower().replace("-", " ") in HOOP_NAMES


def _capture_boxes(results, w, h, hoop_name):
    _need(isinstance(results, (list, tuple)) and len(results) == 1,
          "The local model did not return one retained-box result for a selected frame.")
    rows, dropped = [], 0
    try:
        detections = results[0]
        for i, box in enumerate(detections.boxes):
            _need(i < 300, "Detector exceeded the full-frame box count contract.")
            if not hoop_name(detections.names[int(box.cls[0])]):
                continue
            bbox = [float(v) for v in box.xyxy[0]]
            conf = float(box.conf[0])
            if (len(bbox) != 4 or not all(math.isfinite(v) for v in bbox)
                    or not math.isfinite(conf) or not 0 <= conf <= 1
                    or not (0 <= bbox[0] < bbox[2] <= w and 0 <= bbox[1] < bbox[3] <= h)
                    or bbox[2] - bbox[0] < 1 or bbox[3] - bbox[1] < 1):
                dropped += 1
                continue
            rows.append({"id": f"box-{i:03d}", "xyxy": bbox, "confidence": conf})
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, OverflowError) as exc:
        raise CaptureError("Unexpected shape or class labels in the local detector result.") from exc
    _need(len(rows) <= 128, "Frame has more hoop boxes than the candidate manifest can retain.")
    return rows, dropped


def _config(start_ms, duration_ms, interval_ms, max_samples, stream_index, segment_id):
    _integer(start_ms, 0, MAX_PREFIX_MS - 1, "relative sample start-ms")
    _integer(duration_ms, 1, MAX_PREFIX_MS - start_ms, "relative duration-ms within the first 20 seconds")
    _integer(interval_ms, 100, MAX_PREFIX_MS, "sample interval-ms (at least 100 ms)")
    _integer(max_samples, 1, MAX_SAMPLES, "max-samples (1–12)")
    _integer(stream_index, 0, 1023, "absolute video stream index")
    _need(segment_id is None or isinstance(segment_id, str) and ID.fullmatch(segment_id),
          "A declared camera segment must be an anonymous stable ID.")


def _manifest(receipt, source, rows, segment_id, detector):
    if segment_id is None or source["coordinate_space"] != COORDINATE_SPACE:
        return None
    real = detector["mode"] == "local_onnx"
    evidence = {
        "schema": CANDIDATE_SCHEMA, "origin": "retained" if real else "synthetic", "scan_id": receipt,
        "source": {**source, "pts_kind": "container_pts" if real else "synthetic_pts"},
        "frames": [{**{k: f[k] for k in ("frame_id", "presentation_index", "pts_ticks", "boxes")},
                    "segment_id": segment_id} for f in rows],
    }
    if real:
        evidence["capture_receipt_id"] = receipt
        evidence["detector_revision_sha256"] = detector["model_sha256"]
    return evidence


def capture(video, *, ffmpeg, ffprobe, predict, stream_index=0, start_ms=0,
            duration_ms=12_000, interval_ms=1000, max_samples=MAX_SAMPLES,
            segment_id=None, hoop_name=_is_hoop, allow_unknown_sar=False):
    """Bounded MOV/MP4 prefix. Injected predictors are for synthetic fixtures only.

    The callable sees a read-only memoryview of one validated BGR24 raster and
    width/height. No inference happens before all source/time/packet checks.
    """
    _config(start_ms, duration_ms, interval_ms, max_samples, stream_index, segment_id)
    _need(type(allow_unknown_sar) is bool, "Unknown-SAR diagnostic opt-in must be explicit.")
    end_ms = start_ms + duration_ms
    _need(Path(video).suffix.lower() in (".mp4", ".mov"), "This trial supports explicit local MP4/MOV only.")
    decoder = _local_file(ffmpeg, max_bytes=MAX_BINARY_BYTES, absolute=True)
    probe = _local_file(ffprobe, max_bytes=MAX_BINARY_BYTES, absolute=True)
    decode_version, probe_version = _version(decoder, "ffmpeg"), _version(probe, "ffprobe")
    _need(decode_version == probe_version, "Use the same trusted FFmpeg/FFprobe build pair.")
    media = _local_file(video, max_bytes=MAX_SOURCE_BYTES)
    stream = _probe(probe, media, stream_index, end_ms, allow_unknown_sar=allow_unknown_sar)
    plan = _select(stream, start_ms, end_ms, interval_ms, max_samples)
    buffer, hashes = _decode(decoder, media, stream, plan)
    for file in (media, probe, decoder):
        file.verify_unchanged()
    rows = []
    for i, ((ms, frame), digest) in enumerate(zip(plan, hashes)):
        raster = buffer[i * stream.frame_bytes:(i + 1) * stream.frame_bytes]
        try:
            result = predict(raster, stream.width, stream.height)
        except CaptureError:
            raise
        except Exception as exc:
            raise CaptureError("Existing local detector failed; no capture written.") from exc
        boxes, dropped = _capture_boxes(result, stream.width, stream.height, hoop_name)
        rows.append({"frame_id": f"f-{stream.index}-{frame.presentation_index:06d}",
                     "presentation_index": frame.presentation_index, "pts_ticks": frame.pts_ticks,
                     "requested_relative_ms": ms, "bgr_sha256": digest, "boxes": boxes,
                     "discarded_invalid_geometry_count": dropped})
    for file in (media, probe, decoder):
        file.verify_unchanged()
    if isinstance(predict, _LocalOnnx):
        detector = predict.receipt()
    else:
        detector = {"mode": "injected_test_stub"}
    calibrated = stream.sar_status == "explicit_square"
    source = {"source_id": "source-" + media.sha256[:24], "revision_sha256": media.sha256,
              "stream_index": stream.index, "time_base": [stream.time_base.numerator, stream.time_base.denominator],
              "pts_origin_ticks": stream.prefix_pts[0].pts_ticks, "width": stream.width, "height": stream.height,
              "viewport_xyxy": [0, 0, stream.width, stream.height],
              "coordinate_space": COORDINATE_SPACE if calibrated else UNCALIBRATED_SPACE}
    receipt_data = json.dumps([source, detector, rows, segment_id, decoder.sha256, probe.sha256],
                              sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    receipt_id = "capture-" + hashlib.sha256(receipt_data).hexdigest()[:32]
    return {
        "schema": SCHEMA, "scope": "opt_in_shadow_capture", "independently_verified": False,
        "capture_receipt_id": receipt_id, "source": {**source, "pts_kind": "container_pts"},
        "source_identity_basis": "whole_file_sha256_and_unchanged_local_stat",
        "geometry": {"source_sar_status": stream.sar_status,
                     "source_sar": [1, 1] if calibrated else None,
                     "display_calibrated": calibrated,
                     "coded_pixel_diagnostic_opt_in": allow_unknown_sar,
                     "normalized_candidate_handoff_eligible": calibrated},
        "timestamp_binding": "ffprobe_native_decoded_pts_matched_to_same_decode_ffmpeg_packet_sha256",
        "exact_pts_for_selected_frames": True, "full_stream_coverage_verified": False,
        "absolute_presentation_index_basis": "both_local_decoders_from_stream_origin_without_seek",
        "backend": {"ffmpeg": {"version": decode_version, "sha256": decoder.sha256},
                    "ffprobe": {"version": probe_version, "sha256": probe.sha256}},
        "detector": detector,
        "sampling": {"coordinate": "relative_to_first_native_decoded_pts",
                     "requested_start_ms": start_ms, "requested_end_ms": end_ms,
                     "requested_sample_interval_ms": interval_ms, "max_samples": max_samples,
                     "available_prefix_pts_rows": len(stream.prefix_pts), "observed_frames": len(rows)},
        "camera_segment_id": segment_id, "camera_segment_externally_declared_not_verified": segment_id is not None,
        "frames": rows, "candidate_manifest": _manifest(receipt_id, source, rows, segment_id, detector),
        "warning": ("Selected-frame evidence only. No full-video hoop discovery, role selection or accuracy proof."
                    if calibrated else
                    "Uncalibrated coded-pixel evidence only: source SAR unknown and no normalized ROI handoff."),
    }


class _LocalOnnx:
    """Use the project's existing ONNX detector with an explicitly confirmed local model."""

    def __init__(self, path, expected_sha256, device, conf, imgsz):
        _need(Path(path).suffix.lower() == ".onnx", "Select only the existing trusted local .onnx checkpoint.")
        self.model = _local_file(path, max_bytes=MAX_BINARY_BYTES)
        _need(self.model.sha256 == _sha_text(expected_sha256), "Detector checkpoint SHA-256 did not match.")
        _need(device in ("cpu", "dml") and math.isfinite(conf) and 0 <= conf <= 1
              and type(imgsz) is int and 320 <= imgsz <= 1280 and imgsz % 32 == 0,
              "Invalid existing detector options.")
        self.device, self.conf, self.imgsz = device, conf, imgsz
        names = self.model.path.with_suffix(".onnx.names.json")
        self.names_input = _local_file(names, max_bytes=64 * 1024) if names.exists() else None
        self.labels = {0: "ball", 1: "hoop"}
        if self.names_input:
            declared = json.loads(self.names_input.path.read_bytes())
            self.names_input.verify_unchanged()
            selected = declared.get("names") if isinstance(declared, dict) else None
            _need(isinstance(selected, (dict, list)) and 0 < len(selected) <= 256,
                  "Local model class labels malformed.")
            entries = enumerate(selected) if isinstance(selected, list) else selected.items()
            labels = {}
            for i, name in entries:
                key = _native_int(i)
                _need(key is not None and 0 <= key <= 2047 and key not in labels
                      and isinstance(name, str) and 0 < len(name) <= 128 and name.isprintable(),
                      "Local model class labels malformed.")
                labels[key] = name
            _need(any(_is_hoop(n) for n in labels.values()), "Local model does not declare a hoop class.")
            self.labels = labels
        self.implementation = None
        self.runtime_version = None

    def __call__(self, raster, w, h):
        import numpy as np

        if self.implementation is None:
            # The existing implementation uses only installed ONNX Runtime and a
            # caller-approved file; never use the YOLO auto-download / .pt fallback.
            import onnxruntime as ort
            from basketball_highlight.onnx_detector import OnnxDetector

            self.model.verify_unchanged()
            self.implementation = OnnxDetector(self.model.path, device=self.device, imgsz=self.imgsz,
                                               max_batch=1, names=self.labels, letterbox_mode="square")
            self.runtime_version = ort.__version__
        image = np.frombuffer(raster, dtype=np.uint8).reshape(h, w, 3)
        return self.implementation.predict(image, device=self.device, conf=self.conf, iou=.7,
                                           agnostic_nms=False, max_det=300, imgsz=self.imgsz,
                                           rect=False, verbose=False)

    def receipt(self):
        self.model.verify_unchanged()
        if self.names_input:
            self.names_input.verify_unchanged()
        return {"mode": "local_onnx", "model_sha256": self.model.sha256,
                "class_label_sha256": self.names_input.sha256 if self.names_input else None,
                "backend_requested": self.device, "backend_used": self.implementation.device,
                "provider": self.implementation.provider, "runtime_version": self.runtime_version,
                "confidence_threshold": self.conf, "iou_threshold": .7, "model_input_size": self.imgsz,
                "max_det": 300, "rect": False, "stage": "full_frame_post_nms_before_winner_selection"}


def main(argv=None, *, hoop_name=_is_hoop):
    parser = argparse.ArgumentParser(
        description="Opt-in capture of local full-frame hoop boxes with exact selected native PTS."
    )
    parser.add_argument("--video", required=True, help="explicit local MP4 or MOV source")
    parser.add_argument("--model", required=True, help="existing trusted local ONNX for the project's detector")
    parser.add_argument("--expected-model-sha256", required=True, help="independently known existing ONNX SHA-256")
    parser.add_argument("--ffmpeg", required=True, help="absolute trusted local bundled ffmpeg")
    parser.add_argument("--ffprobe", required=True, help="absolute trusted local paired ffprobe")
    parser.add_argument("--output", required=True, type=Path, help="new experimental JSON; does not write a suggestion")
    parser.add_argument("--stream-index", type=int, default=0, help="absolute source video stream index")
    parser.add_argument("--start-ms", type=int, default=0, help="offset from first decoded native PTS, prefix only")
    parser.add_argument("--duration-ms", type=int, default=12_000)
    parser.add_argument("--interval-ms", type=int, default=1000)
    parser.add_argument("--max-samples", type=int, default=MAX_SAMPLES)
    parser.add_argument("--segment-id", help="declared single camera segment for a candidate manifest; no roles assumed")
    parser.add_argument("--conf", type=float, default=.05)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", choices=("cpu", "dml"), default="cpu")
    parser.add_argument(UNKNOWN_SAR_FLAG, action="store_true",
                        help="allow uncalibrated decoded-raster boxes when SAR is unknown, without ROI handoff")
    args = parser.parse_args(argv)
    try:
        _config(args.start_ms, args.duration_ms, args.interval_ms, args.max_samples,
                args.stream_index, args.segment_id)
        _need(not str(args.output).startswith(("\\\\", "//"))
              and not str(args.output.parent.resolve(strict=True)).startswith(("\\\\", "//")),
              "Choose a new local output path.")
        if args.output.exists() or args.output.is_symlink():
            raise FileExistsError
        detector = _LocalOnnx(args.model, args.expected_model_sha256, args.device, args.conf, args.imgsz)
        report = capture(
            args.video, ffmpeg=args.ffmpeg, ffprobe=args.ffprobe, predict=detector,
            stream_index=args.stream_index, start_ms=args.start_ms, duration_ms=args.duration_ms,
            interval_ms=args.interval_ms, max_samples=args.max_samples, segment_id=args.segment_id,
            hoop_name=hoop_name, allow_unknown_sar=args.allow_unknown_sar_coded_pixels,
        )
        encoded = json.dumps(report, ensure_ascii=True, sort_keys=True, indent=2, allow_nan=False)
        with args.output.open("x", encoding="utf-8", newline="\n") as f:
            f.write(encoded + "\n")
    except CaptureError as exc:
        print(f"Experimental capture unavailable: {exc}", file=sys.stderr)
        return 2
    except (ValueError, RecursionError):
        print("Experimental capture unavailable: invalid local metadata.", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"Experimental local I/O error: {type(exc).__name__}", file=sys.stderr)
        return 3
    print(f"Experimental capture saved: {len(report['frames'])} PTS-bound frames.")
    return 0
