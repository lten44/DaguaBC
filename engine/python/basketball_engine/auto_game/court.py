"""Camera continuity and multi-scale hoop proposals for real, local presentation frames."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from math import atan2, degrees, hypot
from statistics import median

import cv2
import numpy as np

from basketball_highlight.rim_check import MIN_RIM_WIDTH_PX
from p2 import camera_displacement as grid
from .board import Board
from .rim_structure import Check, check_extra
from .media import Frame, InputError
from .vision import Box, Detector, tiles


@dataclass(frozen=True)
class Motion:
    kind: str
    matrix: np.ndarray | None = None
    support: int = 0

    def apply(self, box: Box) -> Box:
        if self.matrix is None:
            raise ValueError("Cannot use a previous coordinate after loss of registration")
        x, y = self.matrix @ [box.x, box.y, 1]
        scale = hypot(*self.matrix[0, :2])
        a, b = .5 * scale * box.w, .5 * scale * box.h
        return Box(float(x - a), float(y - b), float(x + a), float(y + b), box.conf)


def _fixed_background(a, b, support, dx, dy, scale, angle) -> bool:
    """Independent patch test for a still view with a textureless floor or a crowded edge."""
    h, w = a.shape
    if (w < 460 or h < 280 or len(support.inliers) < 80 or support.edge_cells < 6 or
            support.span_x < .7 or support.span_y < .44 or hypot(dx, dy) > .22 or
            abs(scale-1) > .0015 or abs(angle) > .1 or np.mean(cv2.absdiff(a, b) < 10) < .84):
        return False
    votes = []
    for j in range(6):
        for i in range(8):
            y, x = round(h*(j+.5)/6), round(w*(i+.5)/8)
            patch = a[y-15:y+15, x-21:x+21]
            if patch.std() < 6:
                continue
            heat = cv2.matchTemplate(b[y-22:y+22, x-28:x+28], patch, cv2.TM_CCOEFF_NORMED)
            center = heat[6:9, 6:9].max()
            heat[4:11, 4:11] = -1
            if center > .90 and center-heat.max() > .055:
                votes.append((j, i))
    return (len(votes) >= 22 and sum(1 <= i <= 6 and 1 <= j <= 4 for j, i in votes) >= 9
            and len({j for j, _ in votes}) >= 4 and len({i for _, i in votes}) >= 7)


def register(old: Frame, now: Frame, base: Fraction) -> Motion:
    """Estimate a small similarity transform. Do not quantize slow drift to zero."""
    if old.image.shape != now.image.shape or not 0 < (now.pts - old.pts) * base <= Fraction(2, 5):
        return Motion("gap")
    height, width = now.image.shape[:2]
    ratio = min(1., 576 / max(width, height))
    w, h = round(width * ratio), round(height * ratio)
    a, b = (grid._gray(x.image, w, h) for x in (old, now))
    cells = grid._cells(w, h)
    tracks = grid._tracks(a, b, cells)
    if tracks.size < grid.MIN_TRACKS:
        return Motion("cut" if grid._cut_like(a, b, cells, tracks) else "occluded")
    matrix, mask = cv2.estimateAffinePartial2D(tracks.previous, tracks.current,
                                              ransacReprojThreshold=1.65, maxIters=300)
    if matrix is None or mask is None or not np.isfinite(matrix).all():
        return Motion("no_consensus")
    counts = np.bincount(tracks.cell, minlength=len(grid.SIDES))
    inliers = mask.ravel().astype(bool)
    support = grid._support(tracks, inliers, counts, w, h)
    scale = hypot(*matrix[0, :2])
    angle = degrees(atan2(matrix[1, 0], matrix[0, 0]))
    dx, dy = matrix @ [w / 2, h / 2, 1.] - [w / 2, h / 2]
    if abs(dx) > .06 * w or abs(dy) > .06 * h or abs(scale - 1) > .025 or abs(angle) > 1.15:
        return Motion("jump_or_zoom")
    if grid._support(tracks, ~inliers, counts, w, h).qualified:
        return Motion("competing_motion")
    aligned = cv2.warpAffine(b, matrix, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    # Fixed borders or overlays must not camouflage a replaced centre.
    middle = np.s_[h//4:3*h//4, w//4:3*w//4]
    if (np.mean(cv2.absdiff(a[middle], aligned[middle]) > 12) > .35 and
            (grid._patch_similarity(a[middle], aligned[middle]) or 0.) < .18):
        # A dark moving shirt can lower the entire region's correlation.
        # Preserve a view when several disjoint interior patches still agree.
        stable = sum((grid._patch_similarity(a[y:v, x:u], aligned[y:v, x:u]) or 0.) >= .68
                     for x, y, u, v in cells if x >= w//5 and u <= 4*w//5 and y >= h//4 and v <= 3*h//4)
        if stable < 2:
            return Motion("interior_cut")
    votes, stationary = [], []
    for i in range(len(cells)):
        if grid.EDGE[i]:
            x, y, r, bot = cells[i]
            crop = np.s_[max(3, y, h // 14):min(bot, h - h // 14),
                         max(3, x, w // 14):min(r, w - w // 14)]
            score = grid._patch_similarity(a[crop], aligned[crop])
            if i in support.cells:
                votes.append(score is not None and score >= .53)
            if score is not None and score > .90:
                stationary.append(i)
    # A moving player can cover a whole corner. Require a second, dense
    # perimeter test for small motion when sparse support loses one quadrant.
    if not support.qualified:
        perimeter = (len(support.inliers) >= 18 and support.edge_cells >= 4 and
                support.span_x > .53 and support.span_y > .35 and len(stationary) >= 7 and
                len(set(grid.QUADRANTS[stationary])) >= 3 and
                int(np.bitwise_or.reduce(grid.SIDES[stationary], initial=0)).bit_count() >= 3 and
                hypot(dx, dy) < .008 * w and abs(scale - 1) < .003 and abs(angle) < .2)
        if not perimeter and not _fixed_background(a, b, support, dx, dy, scale, angle):
            return Motion("weak_background")
        votes = [True for _ in stationary]
    if sum(votes) < max(5, .6 * len(votes)):
        return Motion("poor_reprojection")
    _, _, aliases = grid._alias_check(a, b, dx, dy)
    if aliases:
        return Motion("ambiguous_texture")
    matrix[0, 2] *= width / w
    matrix[1, 2] *= height / h
    kind = ("zoom" if abs(scale - 1) > .004 else
            "shift" if hypot(dx, dy) > .2 or abs(angle) > .2 else "steady")
    return Motion(kind, matrix, len(support.cells))


def _compatible(one: Box, two: Box) -> bool:
    size = min(one.w, two.w)
    return (max(one.w, two.w) <= 1.78 * size and abs(one.x - two.x) <= .46 * size
            and abs(one.y - two.y) <= .59 * size and one.iou(two) >= .23)


def discover(model: Detector, image: np.ndarray, *, wide: bool) -> list[Box]:
    """Zoomed, overlapping tiles recover small hoops. Reject internal tile-edge truncation."""
    h, w = image.shape[:2]
    boxes = model.objects(image)[1] if wide else []
    for region in tiles(w, h):
        for box in model.objects(image, region)[1]:
            if (region[0] and box.l < region[0] + 2) or (region[2] < w and box.r > region[2] - 2):
                continue
            boxes.append(box)
    kept: list[Box] = []
    for b in sorted(boxes, key=lambda box: (-box.conf, box.x, box.y)):
        if b.conf < .16 or b.w < 5 or not .31 < b.w / b.h < 2.8 or b.w > .35 * w:
            continue
        if any(_compatible(b, p) or b.iou(p) > .48 for p in kept):
            continue
        kept.append(b)
    return kept


@dataclass
class Hoop:
    key: str
    epoch: int
    first: int
    seen: int
    box: Box
    samples: int = 1
    crowd: float = 0.
    visits: int = 0
    conflicts: int = 0
    # Keep raw detector coordinates as evidence, separate from filtered coordinates.
    observations: list[tuple[int, Box]] = field(default_factory=list)
    history: list[tuple[int, Box]] = field(default_factory=list)
    ambiguous: bool = False
    local_updates: list[int] = field(default_factory=list)
    reference: np.ndarray | None = field(default=None, repr=False, compare=False)
    board: Board | None = field(default=None, repr=False, compare=False)
    supports: list[dict] = field(default_factory=list)
    checks: list[Check] = field(default_factory=list)
    rescans: list[dict] = field(default_factory=list)
    first_conflict: tuple[int, tuple[Box, ...], dict[str, Box]] | None = None

    def __post_init__(self):
        self.observations.append((self.first, self.box))

    @property
    def reliable(self):
        return self.samples >= 2 and (self.reference is not None or
                                     max(b.conf for _, b in self.observations[:5]) >= .32)

    @property
    def verified(self):
        return max(self.seen, self.supports[-1]["pts"]) if self.supports else self.seen

    def patch(self, image):
        size = self.box.w / 32.
        transform = np.array([[size, 0, self.box.x-32*size], [0, size, self.box.y-32*size]], np.float32)
        area = cv2.warpAffine(image, transform, (64, 64), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        return cv2.cvtColor(area, cv2.COLOR_BGR2GRAY)

    def observe(self, pts: int, box: Box):
        if pts <= self.seen:
            raise ValueError("Duplicate support frame")
        self.samples += 1
        self.seen = pts
        self.observations.append((pts, box))
        # Re-anchor to observed geometry regularly. Never extend a lost track using velocity alone.
        self.box = Box(*(float(a * .56 + b * .44) for a, b in zip(self.box.xyxy, box.xyxy)), box.conf)

    def _rigid(self, frame):
        if self.board is None:
            return None
        current = Board.capture(frame.image, self.box, frame.pts)
        stamp = current and self.board.compare(current)
        if (stamp and stamp["similarity"] >= .96 and min(stamp["sides"]) >= .91
                and stamp["changed"] <= .07):
            return stamp
        return None

    def rescan(self, frame, local, model, base):
        """One weak local rim can request two new readings on this exact PTS."""
        if (self.ambiguous or self.conflicts or self.samples < 5 or self.reference is not None or
                self.verified != self.seen or (frame.pts-self.seen)*base > .56 or
                (self.rescans and self.rescans[-1]["confirmed"] is None) or
                median(b.conf for _, b in self.observations[-5:]) < .65):
            return None
        z = self.box

        def unique_near(boxes):
            nearby = [b for b in boxes if b.conf >= .14 and b.distance(z) < 1.65*z.w]
            if len(nearby) != 1:
                return None
            b, = nearby
            if (abs(b.x-z.x) <= .11*z.w and abs(b.t-z.t) <= .10*z.w
                    and .82 < b.w/z.w < 1.18 and b.iou(z) >= .58):
                return b
            return None

        weak = unique_near(local)
        if not weak or not .23 <= weak.conf < .42:
            return None
        stable = self._rigid(frame)
        if not stable:
            return None
        h, w = frame.image.shape[:2]
        reads = [weak]
        for size in (512, 640):
            seen = unique_near(model.objects(frame.image, z.focus(w, h), size=size)[1])
            if not seen or seen.conf < .67 or any(seen.iou(other) < .74 for other in reads):
                return None
            reads.append(seen)
        self.rescans.append(dict(pts=frame.pts, prior=self.seen, confirmed=None, stable=stable,
                                 readings=reads))
        return reads[1]

    def road_map(self, w: int, h: int, source_w: int, source_h: int) -> dict:
        best_pts, raw = max(self.observations, key=lambda item: item[1].conf)
        sx, sy = source_w / w, source_h / h
        def export(point: Box):
            return point.scale(sx, sy).rounded()
        box = raw.scale(sx, sy)
        conflict = None
        if self.first_conflict:
            t, detections, rivals = self.first_conflict
            conflict = dict(pts=t, detections=[[*export(b), round(b.conf, 4)] for b in detections],
                            rivals={key: [*export(b), round(b.conf, 4)] for key, b in rivals.items()})
        return dict(id=self.key, epoch=self.epoch, start=self.first, last=self.seen,
                    verified=self.verified, supports=self.supports,
                    rim_checks=[proof.export(sx, sy) for proof in self.checks],
                    rescans=[dict(proof, readings=[[size, *export(b), round(b.conf, 5)]
                                                  for size, b in zip((320, 512, 640), proof["readings"])])
                             for proof in self.rescans],
                    evidence_pts=best_pts, box=export(raw), search=box.search(source_w, source_h),
                    samples=self.samples, manual=self.reference is not None,
                    median_conf=round(median(b.conf for _, b in self.observations), 4),
                    source_pixels=round(box.w, 2), competition_ready=self.reliable and
                    box.w >= MIN_RIM_WIDTH_PX and box.l > 1 and box.r < source_w - 1,
                    conflicts=self.conflicts, first_conflict=conflict,
                    people_near=round(self.crowd / min(3, self.samples), 3),
                    visits=self.visits, local_updates=self.local_updates,
                    observations=[] if self.reference is not None else
                    [[p, *export(b), round(b.conf, 3)] for p, b in self.observations],
                    roi_updates=[[p, *export(b)] for p, b in self.history])


class Court:
    """Stable physical roles are deliberately outside this tracker. Every break creates new IDs."""
    def __init__(self, base: Fraction, hint: dict | None = None):
        self.base = base
        self.hint = hint
        self.epoch = 0
        self.keyframe: Frame | None = None
        self.previous_thumb = None
        self.detected_pts: int | None = None
        self.active: list[Hoop] = []
        self.all: list[Hoop] = []
        self.transitions: list[dict] = []
        self.idle_pairs: dict[int, int] = {}
        self.unchanged: list[dict] = []
        self.motions = Counter()
        self.motion_intervals: list[tuple[int, int, str]] = []
        self.moving: set[int] = set()
        self.zoom_frames = 0
        self.last: int | None = None

    def _break(self, pts: int, reason: str):
        self.epoch += 1
        self.active.clear()
        self.detected_pts = None
        self.transitions.append(dict(pts=pts, cause=reason, epoch=self.epoch))

    def _support(self, frame: Frame):
        """Verify at most one missed detection against a stationary, textured board."""
        t = frame.pts
        if self.epoch in self.moving:
            return
        for hoop in self.active:
            if (hoop.ambiguous or hoop.conflicts or hoop.reference is not None or
                    hoop.samples < 3 or any(o is not hoop and o.box.distance(hoop.box) <
                    1.5*max(o.box.w, hoop.box.w) for o in self.active)):
                continue
            if hoop.seen == t:
                if hoop.board is None:
                    hoop.board = Board.capture(frame.image, hoop.observations[-1][1], t)
                if hoop.rescans:
                    probe = hoop.rescans[-1]
                    if (probe["confirmed"] is None and .18 < (t-probe["pts"])*self.base <= .56
                            and t not in hoop.local_updates and hoop.observations[-1][1].conf >= .60
                            and hoop.observations[-1][1].iou(probe["readings"][1]) >= .65):
                        probe["confirmed"] = hoop._rigid(frame)
                continue
            if (hoop.board is None or hoop.samples < 5 or hoop.verified != hoop.seen or
                    (t-hoop.seen)*self.base > .56 or
                    median(b.conf for _, b in hoop.observations[-5:]) < .55):
                continue
            proof = hoop.board.support(frame.image, hoop.box, t)
            if proof:
                hoop.supports.append(proof)

    def _reconcile(self, pts: int, boxes: list[Box]):
        manual = [h for h in self.active if h.reference is not None]
        boxes = [b for b in boxes if not any(
            h.box.distance(b) <= .55*max(h.box.w, b.w) and h.box.iou(b) > .16 for h in manual)]
        prior = [h for h in self.active if h.reference is None]
        connections = [[b for b in boxes if _compatible(t.box, b)] for t in prior]
        for t, options in zip(prior, connections):
            contenders = [other for other in connections if options and options[0] in other]
            t.ambiguous = bool(options) and (len(options) > 1 or len(contenders) > 1)
            if t.ambiguous:
                t.conflicts += 1
                if t.conflicts == 1:
                    # Save source measurements, not a bidirectional graph of live tracks.
                    rivals = {o.key: o.box for o, seen in zip(prior, connections)
                              if o is not t and any(b in seen for b in options)}
                    t.first_conflict = pts, tuple(options), rivals
            elif options:
                t.observe(pts, options[0])
        for box in boxes:
            if not any(box in choices for choices in connections):
                new = Hoop(f"h{len(self.all) + 1}", self.epoch, pts, pts, box)
                self.active.append(new)
                self.all.append(new)

    def update(self, frame: Frame, model: Detector) -> tuple[list[Hoop], bool]:
        """Return currently registered proposals plus whether full detector evidence was refreshed."""
        t = frame.pts
        if self.last is not None and t <= self.last:
            raise ValueError("Video requires increasing PTS")
        if self.last is None and self.hint is not None:
            h, w = frame.image.shape[:2]
            hint = self.hint
            if (not isinstance(hint, dict) or hint.get("pts") != t or
                    not all(type(hint.get(k)) in (int, float) and 0 < hint[k] < 1
                            for k in ("x", "y", "width"))):
                raise InputError("起始画面已变化，请重新点选篮筐。")
            x, y, side = hint["x"]*w, hint["y"]*h, hint["width"]*w
            if not (7 <= side <= .32*w and side/2 < x < w-side/2 and .22*side < y < h-.78*side):
                raise InputError("请点选完整可见的篮圈，并调整篮圈宽度。")
            pinned = Hoop("h1", 0, t, t, Box(x-side/2, y-.22*side, x+side/2, y+.78*side, 0.))
            pinned.reference = pinned.patch(frame.image)
            self.active.append(pinned)
            self.all.append(pinned)
        self.last = t
        thumb = cv2.cvtColor(cv2.resize(frame.image, (96, 54), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        sudden = self.previous_thumb is not None and np.mean(cv2.absdiff(self.previous_thumb, thumb) > 35) > .25
        self.previous_thumb = thumb
        expired = [o for o in self.active if (t - o.verified) * self.base > .75]
        if expired:
            self.active = [o for o in self.active if o not in expired]
        key = self.keyframe
        refresh = key is None or (t - key.pts) * self.base >= .155 or sudden
        if key is not None and refresh:
            motion = register(key, frame, self.base)
            self.motions[motion.kind] += 1
            if motion.kind != "steady":
                self.motion_intervals.append((key.pts, t, motion.kind))
            if motion.matrix is None:
                if (motion.kind == "occluded" and not self.all and
                        np.array_equal(key.image, frame.image)):
                    self.idle_pairs[t] = key.pts
                self._break(t, motion.kind)
            else:
                if motion.kind != "steady":
                    self.moving.add(self.epoch)
                if motion.kind == "zoom":
                    self.zoom_frames += 1
                for o in self.active:
                    o.box = motion.apply(o.box)
                    if o.reference is not None:
                        match = grid._patch_similarity(o.reference, o.patch(frame.image))
                        if match is not None and match >= .58:
                            o.seen, o.samples = t, o.samples+1
        if refresh:
            self.keyframe = frame
        check = self.detected_pts is None or (t - self.detected_pts) * self.base >= .42
        if check:
            boxes = discover(model, frame.image, wide=self.detected_pts is None or not self.active)
            boxes = check_extra(frame, boxes, self.active, model, self.base, self.epoch in self.moving)
            self._reconcile(t, boxes)
            # The full view can lose a rim precisely when the ball covers its edge.
            # Only a fresh, uniquely compatible detection in this camera epoch can
            # extend a lock. Never count the prediction as detector evidence.
            for hoop in self.active:
                if hoop.seen == t or not hoop.reliable or hoop.reference is not None:
                    continue
                # A tile can split one rim into two boxes when the ball covers it.
                # A second *track* in reach is a different problem: never arbitrate
                # that collision on the basis of this single crop.
                if any(other is not hoop and other.box.distance(hoop.box) <
                       .95*max(hoop.box.w, other.box.w) for other in self.active):
                    continue
                h, w = frame.image.shape[:2]
                local = model.objects(frame.image, hoop.box.focus(w, h), size=320)[1]
                hits = [b for b in local if _compatible(hoop.box, b) and b.conf >= .42
                        and hoop.box.distance(b) < .31*min(hoop.box.w, b.w)]
                if len(hits) == 1 and (not hoop.ambiguous or
                                      any(_compatible(b, hits[0]) and b.conf >= .32 for b in boxes)):
                    hoop.ambiguous = False
                    hoop.observe(t, hits[0])
                    hoop.local_updates.append(t)
                elif (not hits and self.epoch not in self.moving and
                      not any(b.distance(hoop.box) < 1.65*max(b.w, hoop.box.w) for b in boxes) and
                      not any(o is not hoop and o.box.distance(hoop.box) < 1.65*max(o.box.w, hoop.box.w)
                              for o in self.active)):
                    seen = hoop.rescan(frame, local, model, self.base)
                    if seen is not None:
                        hoop.observe(t, seen)
                        hoop.local_updates.append(t)
            self._support(frame)
            self.detected_pts = t
            if boxes and model.people and any(o.samples <= 3 for o in self.active):
                people = model.persons(frame.image)
                for o in self.active:
                    if o.seen == t and o.samples <= 3:
                        o.crowd += sum(1 for p in people if p.conf >= .31 and
                                       abs(p.x - o.box.x) <= 8 * o.box.w and p.b > o.box.b)
        for o in self.active:
            if refresh or check:
                o.history.append((t, o.box))
        return [o for o in self.active if not o.ambiguous and (t - o.verified) * self.base <= .45], check


def suggest_roles(hoops: list[dict]) -> dict:
    """One unambiguous target is a suggestion. Competing targets always need a choice."""
    roles = {}
    for epoch in sorted({h["epoch"] for h in hoops}):
        group = [h for h in hoops if h["epoch"] == epoch]
        eligible = [h for h in group if h["competition_ready"] and h["samples"] >= 2]
        ranked = sorted(eligible, key=lambda h: (-min(h["visits"], 4), -h["people_near"], h["id"]))
        for h in group:
            clear = (len(eligible) == 1 and h in eligible and not h["conflicts"]
                     and h["median_conf"] >= .45 and h["samples"] >= 3)
            supported = (ranked and h is ranked[0] and h["visits"] >= 1 and h["people_near"] > 0
                         and all(h["visits"] > other["visits"] for other in ranked[1:]))
            roles[h["id"]] = "suggested" if clear or supported else "choose" if h in eligible else "uncertain"
    return roles
