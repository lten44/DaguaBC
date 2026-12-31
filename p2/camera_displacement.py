"""Opt-in P2 evidence for small local camera translations; never assigns hoop roles."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math

import cv2
import numpy as np

from p2.hoop_timeline import MAX_SHIFT_FRAC, MAX_TICKS

SCHEMA = "daguabc.camera_displacement.report.v1"
WORK_LONG_SIDE = 448
MIN_SOURCE_EDGE = 64
MAX_SOURCE_PIXELS = 4096 * 2304
MAX_DELTA_MS = 400
GRID_ROWS = 4
GRID_COLS = 5
CELL_TRACK_LIMIT = 12
MIN_TRACKS = 24
FB_ERR_PX = 1.0
VOTE_RADIUS = 1.35
PATCH_HALF = 5
MIN_PATCH_STD = 5.
MIN_PATCH_NCC = .72
MIN_VALID_CELLS = 8
MIN_EDGE_CELLS = 6
SCALE_CHANGE = .006
ROTATION_CHANGE_DEG = .45
SIZE_RATIO = 3.5
EDGE_NCC = .58
EDGE_NCC_FRACTION = .65

SIDE_TOP, SIDE_BOTTOM, SIDE_LEFT, SIDE_RIGHT = 1, 2, 4, 8


def _cell_sides(i):
    r, c = divmod(i, GRID_COLS)
    return ((SIDE_TOP if r == 0 else SIDE_BOTTOM if r == GRID_ROWS - 1 else 0)
            | (SIDE_LEFT if c == 0 else SIDE_RIGHT if c == GRID_COLS - 1 else 0))


SIDES = np.array([_cell_sides(i) for i in range(GRID_ROWS * GRID_COLS)])
EDGE = SIDES != 0
QUADRANTS = np.array([
    (r >= GRID_ROWS / 2) * 2 + (c >= GRID_COLS / 2)
    for r in range(GRID_ROWS) for c in range(GRID_COLS)
])


class DisplacementError(ValueError):
    """Invalid raster or timestamp arguments, rather than inconclusive evidence."""


def _require(condition, message):
    if not condition:
        raise DisplacementError(message)


def _validate_frame(frame):
    _require(isinstance(frame, np.ndarray) and frame.ndim == 3 and frame.shape[2] == 3
             and frame.dtype == np.uint8, "Expected a uint8 BGR H×W×3 raster.")
    h, w = frame.shape[:2]
    _require(MIN_SOURCE_EDGE <= min(h, w) and w * h <= MAX_SOURCE_PIXELS
             and max(w, h) <= 4096 and max(w, h) <= SIZE_RATIO * min(w, h),
             "Raster is outside this bounded experiment's size or aspect range.")
    return w, h


def _interval(previous_pts, current_pts, time_base):
    _require(type(previous_pts) is int and type(current_pts) is int
             and -MAX_TICKS <= previous_pts < current_pts <= MAX_TICKS,
             "Expected strictly increasing integer source PTS.")
    _require(isinstance(time_base, (tuple, list)) and len(time_base) == 2
             and all(type(n) is int and 0 < n <= 10**9 for n in time_base),
             "Expected [num, den] time base in seconds per source tick.")
    return Fraction((current_pts - previous_pts) * 1000 * time_base[0], time_base[1])


def _gray(frame, width, height):
    if tuple(frame.shape[1::-1]) != (width, height):
        frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def _cells(w, h):
    """Disjoint grid slices in the resized reference frame."""
    xs = [i * w // GRID_COLS for i in range(GRID_COLS + 1)]
    ys = [i * h // GRID_ROWS for i in range(GRID_ROWS + 1)]
    return [(xs[c], ys[r], xs[c + 1], ys[r + 1])
            for r in range(GRID_ROWS) for c in range(GRID_COLS)]


def _patch_similarity(a, b):
    x, y = a.astype(np.float32).ravel(), b.astype(np.float32).ravel()
    x -= x.mean()
    y -= y.mean()
    nx, ny = float(np.linalg.norm(x)), float(np.linalg.norm(y))
    if min(nx, ny) < MIN_PATCH_STD * math.sqrt(x.size):
        return None
    return max(-1., min(1., float(np.dot(x, y)) / (nx * ny)))


def _points(gray, rects):
    out, cell_index = [], []
    for i, (x0, y0, x1, y1) in enumerate(rects):
        crop = gray[y0:y1, x0:x1]
        if float(crop.std()) < MIN_PATCH_STD:
            continue
        detected = cv2.goodFeaturesToTrack(
            crop, maxCorners=CELL_TRACK_LIMIT, qualityLevel=.025, minDistance=5, blockSize=5
        )
        if detected is not None:
            for (x, y), in detected:
                out.append((float(x + x0), float(y + y0)))
                cell_index.append(i)
    return np.asarray(out, dtype=np.float32).reshape(-1, 2), np.asarray(cell_index, dtype=np.int32)


@dataclass(frozen=True)
class _Tracks:
    previous: np.ndarray
    current: np.ndarray
    cell: np.ndarray
    proposed: int

    @property
    def size(self):
        return len(self.cell)

    @property
    def vectors(self):
        return self.current - self.previous


def _tracks(a, b, rects):
    p, cells = _points(a, rects)
    proposed = len(p)
    empty = _Tracks(p[:0], p[:0], cells[:0], proposed)
    if proposed < MIN_TRACKS:
        return empty
    options = dict(winSize=(23, 23), maxLevel=3,
                   criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 28, .015))
    q, fwd, _ = cv2.calcOpticalFlowPyrLK(a, b, p.reshape(-1, 1, 2), None, **options)
    if q is None or fwd is None:
        return empty
    q = q.reshape(-1, 2)
    ok = fwd.ravel().astype(bool) & np.isfinite(q).all(axis=1)
    q, p, cells = q[ok], p[ok], cells[ok]
    if not len(p):
        return empty
    back, rev, _ = cv2.calcOpticalFlowPyrLK(b, a, q.reshape(-1, 1, 2), None, **options)
    if back is None or rev is None:
        return empty
    back = back.reshape(-1, 2)
    keep = rev.ravel().astype(bool) & (np.linalg.norm(p - back, axis=1) <= FB_ERR_PX)
    h, w = a.shape
    # Require the entire correlation patch to exist in both images.
    for xy in (p, q):
        keep &= (xy[:, 0] >= PATCH_HALF + 1) & (xy[:, 0] <= w - PATCH_HALF - 2)
        keep &= (xy[:, 1] >= PATCH_HALF + 1) & (xy[:, 1] <= h - PATCH_HALF - 2)
    verified = []
    for i in np.flatnonzero(keep):
        pa = cv2.getRectSubPix(a, (2 * PATCH_HALF + 1,) * 2, tuple(float(v) for v in p[i]))
        pb = cv2.getRectSubPix(b, (2 * PATCH_HALF + 1,) * 2, tuple(float(v) for v in q[i]))
        ncc = _patch_similarity(pa, pb)
        if ncc is not None and ncc >= MIN_PATCH_NCC:
            verified.append(i)
    return _Tracks(p[verified], q[verified], cells[verified], proposed)


@dataclass(frozen=True)
class _Support:
    inliers: np.ndarray
    cells: np.ndarray
    edge_cells: int
    quadrants: int
    sides: int
    span_x: float
    span_y: float

    @property
    def qualified(self):
        return (len(self.cells) >= MIN_VALID_CELLS and self.edge_cells >= MIN_EDGE_CELLS
                and self.quadrants == 4 and self.sides == 15
                and self.span_x >= .56 and self.span_y >= .55 and len(self.inliers) >= MIN_TRACKS)

    @property
    def rank(self):
        return (self.qualified, self.quadrants, self.sides.bit_count(),
                self.edge_cells, len(self.cells), len(self.inliers))

    def as_dict(self):
        return {
            "support_tracks": len(self.inliers), "support_cells": len(self.cells),
            "perimeter_cells": self.edge_cells, "perimeter_quadrants": self.quadrants,
            "span_x_fraction": round(self.span_x, 4), "span_y_fraction": round(self.span_y, 4),
        }


def _support(tracks, mask, totals, w, h):
    group = np.bincount(tracks.cell[mask], minlength=len(SIDES))
    enough = (group >= 2) & (group >= .40 * totals)
    cells = np.flatnonzero(enough)
    edge = cells[EDGE[cells]]
    idx = np.flatnonzero(mask & enough[tracks.cell])
    if len(idx):
        span_x, span_y = np.ptp(tracks.previous[idx], axis=0) / [w, h]
    else:
        span_x = span_y = 0.
    return _Support(idx, cells, len(edge), len(set(QUADRANTS[edge])),
                    int(np.bitwise_or.reduce(SIDES[edge], initial=0)), float(span_x), float(span_y))


def _modes(tracks, w, h):
    vectors = tracks.vectors
    deltas = vectors[:, None, :] - vectors[None, :, :]
    neighborhoods = (deltas * deltas).sum(axis=2) <= VOTE_RADIUS**2
    totals = np.bincount(tracks.cell, minlength=len(SIDES))
    support = [_support(tracks, row, totals, w, h) for row in neighborhoods]
    ordering = max(range(len(support)), key=lambda i: support[i].rank)
    best = support[ordering]
    chosen = vectors[ordering]
    if len(best.inliers):
        # One median vector per accepted cell avoids letting dense texture on
        # a single moving object outweigh independent image areas.
        chosen = np.median(np.stack([
            np.median(vectors[best.inliers[tracks.cell[best.inliers] == i]], axis=0)
            for i in best.cells
        ]), axis=0)
        best = _support(tracks, np.linalg.norm(vectors - chosen, axis=1) <= VOTE_RADIUS,
                        totals, w, h)
    rival = any(other.qualified and np.linalg.norm(v - chosen) > 2.2 * VOTE_RADIUS
                and other.edge_cells >= max(MIN_EDGE_CELLS, .7 * best.edge_cells)
                for v, other in zip(vectors, support))
    return chosen, best, rival


def _geometry_change(tracks, w, h):
    """Only veto translation if a broad peripheral similarity transform is better supported."""
    edge_ids = np.flatnonzero(EDGE[tracks.cell])
    if len(edge_ids) < MIN_TRACKS:
        return []
    source, destination = tracks.previous[edge_ids], tracks.current[edge_ids]
    matrix, mask = cv2.estimateAffinePartial2D(
        source, destination, method=cv2.RANSAC, ransacReprojThreshold=1.15,
        maxIters=500, confidence=.98, refineIters=8
    )
    if matrix is None or mask is None or not np.isfinite(matrix).all():
        return []
    inliers = edge_ids[mask.ravel().astype(bool)]
    cells = np.unique(tracks.cell[inliers])
    if (len(inliers) < MIN_TRACKS or len(cells) < MIN_EDGE_CELLS
            or len(set(QUADRANTS[cells])) != 4
            or int(np.bitwise_or.reduce(SIDES[cells], initial=0)) != 15):
        return []
    span_x, span_y = np.ptp(tracks.previous[inliers], axis=0) / [w, h]
    if span_x < .60 or span_y < .60:
        return []
    src = tracks.previous[inliers]
    dst = tracks.current[inliers]
    similarity_error = np.median(np.linalg.norm(dst - (src @ matrix[:, :2].T + matrix[:, 2]), axis=1))
    translation_error = np.median(np.linalg.norm(
        (dst - src) - np.median(dst - src, axis=0), axis=1))
    if translation_error - similarity_error < .30:
        return []
    scale = math.hypot(matrix[0, 0], matrix[1, 0])
    angle = math.degrees(math.atan2(matrix[1, 0], matrix[0, 0]))
    return [name for name, found in (
        ("scale_change_suspected", abs(scale - 1.) > SCALE_CHANGE),
        ("rotation_suspected", abs(angle) > ROTATION_CHANGE_DEG),
    ) if found]


def _photo_support(a, b, rects, support, dx, dy):
    """Independent whole-cell agreement, not only small LK templates."""
    h, w = a.shape
    warped = cv2.warpAffine(
        b, np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float32), (w, h),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT
    )
    vals = []
    top, bottom = max(2, math.ceil(-dy) + 2), min(h - 2, math.floor(h - dy) - 2)
    left, right = max(2, math.ceil(-dx) + 2), min(w - 2, math.floor(w - dx) - 2)
    for cell in support.cells:
        if not EDGE[cell]:
            continue
        x0, y0, x1, y1 = rects[cell]
        sl = np.s_[max(y0, top):min(y1, bottom), max(x0, left):min(x1, right)]
        if min(a[sl].shape) < 8:
            continue
        agreement = _patch_similarity(a[sl], warped[sl])
        if agreement is not None:
            vals.append(agreement)
    strong = sum(v >= EDGE_NCC for v in vals)
    return len(vals), strong


def _alias_check(a, b, dx, dy):
    """Bracket competing whole-image shifts; a periodic pattern cannot lock motion."""
    h, w = a.shape
    mx = min(w // 3, max(8, math.ceil(w * MAX_SHIFT_FRAC) + 5))
    my = min(h // 3, max(8, math.ceil(h * MAX_SHIFT_FRAC) + 5))
    template = a[my:h - my, mx:w - mx]
    if min(template.shape) < 15 or float(template.std()) < MIN_PATCH_STD:
        return None, None, False
    peak = cv2.matchTemplate(b, template, cv2.TM_CCOEFF_NORMED)
    ys, xs = np.ogrid[0:peak.shape[0], 0:peak.shape[1]]
    dist2 = (xs - mx - dx)**2 + (ys - my - dy)**2
    near, alternate = peak[dist2 <= 1.6**2], peak[dist2 >= 5.**2]
    if not len(near) or not len(alternate):
        return None, None, False
    reference_score = float(near.max())
    other_score = float(alternate.max())
    ambiguous = reference_score >= .80 and other_score >= max(.78, reference_score - .035)
    return round(reference_score, 4), round(other_score, 4), ambiguous


def _cut_like(a, b, rects, tracks):
    if tracks.proposed < 40 or tracks.size > max(12, .22 * tracks.proposed):
        return False
    cells = []
    for x0, y0, x1, y1 in rects:
        score = _patch_similarity(a[y0:y1, x0:x1], b[y0:y1, x0:x1])
        if score is not None:
            cells.append(score)
    return len(cells) >= 12 and sum(v < .18 for v in cells) >= .78 * len(cells)


def _base_report(w, h, w2, h2, a, b, time_base, delta):
    return {
        "schema": SCHEMA, "scope": "experimental_supplied_frames", "independently_verified": False,
        "input_size": [w, h], "current_input_size": [w2, h2],
        "previous_source_pts": a, "current_source_pts": b, "time_base": list(time_base),
        "delta_ms": {"numerator": delta.numerator, "denominator": delta.denominator},
        "status": "unreliable", "reason": None, "geometry_flags": [],
        "timeline_fields": {"motion": {"reliable": False}, "cut": False},
        "quality": {"working_size": None, "sampled_features": 0, "checked_tracks": 0,
                    "support_tracks": 0, "support_cells": 0, "perimeter_cells": 0,
                    "perimeter_quadrants": 0, "span_x_fraction": 0., "span_y_fraction": 0.,
                    "photometric_perimeter_tested": 0, "photometric_perimeter_agreeing": 0,
                    "overlap_fraction": None, "reprojection_median_work_px": None,
                    "appearance_vote_ncc": None, "appearance_alternate_ncc": None},
        "warning": "Local registration hypothesis only. Does not establish hoop roles, source identity or game outcomes.",
    }


def estimate(previous_bgr, current_bgr, *, previous_pts, current_pts, time_base=(1, 1000)):
    """Estimate image displacement of current pixels relative to previous pixels.

    Only a small, spatially corroborated translation returns a usable motion
    field. Insufficient/mixed evidence or cut-like discontinuity clears it.
    Inputs are never modified, persisted or linked to a media path.
    """
    w, h = _validate_frame(previous_bgr)
    w2, h2 = _validate_frame(current_bgr)
    delta = _interval(previous_pts, current_pts, time_base)
    report = _base_report(w, h, w2, h2, previous_pts, current_pts, time_base, delta)

    def reject(reason, cut=False):
        report["reason"] = reason
        if cut:
            report["status"] = "cut_suspected"
            report["timeline_fields"]["cut"] = True
        return report

    if (w, h) != (w2, h2):
        return reject("raster_changed")
    if delta > MAX_DELTA_MS:
        return reject("pts_gap")
    scale = min(1, WORK_LONG_SIDE / max(w, h))
    ww, hh = round(scale * w), round(scale * h)
    quality = report["quality"]
    quality["working_size"] = [ww, hh]
    try:
        a, b = _gray(previous_bgr, ww, hh), _gray(current_bgr, ww, hh)
        if min(float(a.std()), float(b.std())) < MIN_PATCH_STD:
            return reject("insufficient_texture")
        rectangles = _cells(ww, hh)
        tracks = _tracks(a, b, rectangles)
        quality.update(sampled_features=tracks.proposed, checked_tracks=tracks.size)
        if tracks.proposed < MIN_TRACKS:
            return reject("insufficient_distributed_features")
        if tracks.size < MIN_TRACKS:
            return (reject("broad_appearance_discontinuity", cut=True)
                    if _cut_like(a, b, rectangles, tracks) else reject("insufficient_checked_tracks"))
        motion, vote, rival = _modes(tracks, ww, hh)
        quality.update(vote.as_dict())
        flags = _geometry_change(tracks, ww, hh)
        report["geometry_flags"] = flags
        if flags:
            return reject("non_translation_geometry")
        if not vote.qualified:
            return (reject("broad_appearance_discontinuity", cut=True)
                    if _cut_like(a, b, rectangles, tracks) else reject("not_spatially_corroborated"))
        if rival:
            return reject("competing_displacements")
        dx, dy = (float(v) for v in motion)
        scaled_x, scaled_y = round(dx * w / ww, 3), round(dy * h / hh, 3)
        overlap = max(0., 1 - abs(dx) / ww) * max(0., 1 - abs(dy) / hh)
        residual = np.linalg.norm(tracks.vectors[vote.inliers] - motion, axis=1)
        quality.update(overlap_fraction=round(overlap, 5),
                       reprojection_median_work_px=round(float(np.median(residual)), 4))
        if abs(scaled_x) > w * MAX_SHIFT_FRAC or abs(scaled_y) > h * MAX_SHIFT_FRAC or overlap < .88:
            return reject("large_or_out_of_frame_motion")
        tested, agreeing = _photo_support(a, b, rectangles, vote, dx, dy)
        quality.update(photometric_perimeter_tested=tested, photometric_perimeter_agreeing=agreeing)
        if tested < MIN_EDGE_CELLS or agreeing < max(MIN_EDGE_CELLS - 1, EDGE_NCC_FRACTION * tested):
            return reject("weak_perimeter_reprojection")
        reference_score, other_score, alias = _alias_check(a, b, dx, dy)
        quality.update(appearance_vote_ncc=reference_score, appearance_alternate_ncc=other_score)
        if alias:
            return reject("repetitive_or_aliased_geometry")
        stable = math.hypot(dx, dy) <= .20
        report["status"] = "stable" if stable else "translation"
        report["reason"] = "corroborated_small_translation"
        report["timeline_fields"]["motion"] = {
            "reliable": True, "dx": 0. if stable else scaled_x, "dy": 0. if stable else scaled_y,
        }
        return report
    except cv2.error:
        return reject("opencv_registration_unavailable")
