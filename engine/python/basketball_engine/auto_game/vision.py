"""Pinned local detectors and common source-plane geometry for the development entry."""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite
from pathlib import Path

import cv2
import numpy as np

from basketball_highlight.onnx_detector import OnnxDetector
from basketball_highlight.roi import expand_hoop_bbox_to_roi, hoop_bbox_to_rim_roi
from p2 import auto_roi_capture as capture
from ..adapters.shooter_framing import PersonDetector
from .media import InputError

BALL_HASH = "ec5c9f7da3812726d1d8c60700d31b86fb2d66cf96ba9f60d84ec99e9ca89333"
PLAYER_HASH = "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d"


def is_repeat(last, image) -> bool:
    """Some transcodes insert re-encoded copies. A tiny moving ball still counts."""
    if cv2.norm(last, image, cv2.NORM_INF) > 13:
        return False
    delta = cv2.absdiff(last, image)
    if sum(cv2.mean(delta)[:3]) > 3.9:
        return False
    local = cv2.boxFilter(cv2.cvtColor(delta, cv2.COLOR_BGR2GRAY), cv2.CV_32F, (9, 9))
    return cv2.minMaxLoc(local)[1] < 2.5


@dataclass(frozen=True)
class Box:
    l: float
    t: float
    r: float
    b: float
    conf: float = 1.

    def __post_init__(self):
        if not (self.w > 0 and self.h > 0 and 0 <= self.conf <= 1 and
                all(isfinite(v) for v in (self.l, self.t, self.r, self.b))):
            raise ValueError("Invalid object bounds")

    @property
    def w(self):
        return self.r - self.l

    @property
    def h(self):
        return self.b - self.t

    @property
    def x(self):
        return (self.l + self.r) / 2.

    @property
    def y(self):
        return (self.t + self.b) / 2.

    @property
    def xyxy(self):
        return [self.l, self.t, self.r, self.b]

    def distance(self, other: Box) -> float:
        return hypot(self.x - other.x, self.y - other.y)

    def shift(self, dx: float, dy: float) -> Box:
        return Box(self.l + dx, self.t + dy, self.r + dx, self.b + dy, self.conf)

    def scale(self, sx: float, sy: float) -> Box:
        return Box(self.l * sx, self.t * sy, self.r * sx, self.b * sy, self.conf)

    def iou(self, other: Box) -> float:
        overlap = (max(0., min(self.r, other.r) - max(self.l, other.l)) *
                   max(0., min(self.b, other.b) - max(self.t, other.t)))
        return overlap / (self.w * self.h + other.w * other.h - overlap)

    def rounded(self):
        return [round(v, 3) for v in self.xyxy]

    def rim(self, w: int, h: int) -> tuple[float, float, float]:
        # Same annotated plane as the desktop ROI path. Never correct a second time.
        area = hoop_bbox_to_rim_roi(self.xyxy, w, h)
        return self.x, .5 * h * (area["top"] + area["bottom"]), self.w

    def search(self, w: int, h: int) -> tuple[int, int, int, int]:
        roi = expand_hoop_bbox_to_roi(self.xyxy, w, h)
        return tuple(roi[k] for k in ("x1", "y1", "x2", "y2"))

    def focus(self, width: int, height: int) -> tuple[int, int, int, int]:
        """Keep the apparent ball size consistent across near and far cameras."""
        x, y, w = self.rim(width, height)
        side = min(round(8.8*w), width, height)
        left = max(0, min(round(x-side/2), width-side))
        top = max(0, min(round(y-side/2), height-side))
        return left, top, left+side, top+side


def is_duplicate(a: Box, b: Box) -> bool:
    return a.iou(b) > .55 or (
        a.distance(b) < .19 * min(a.w, b.w) and
        abs(a.t - b.t) < .27 * min(a.h, b.h) and max(a.w, b.w) < 1.5 * min(a.w, b.w))


def unique(boxes: list[Box]) -> list[Box]:
    """Same image only. Never count overlapping scales as additional frames."""
    kept: list[Box] = []
    for box in sorted(boxes, key=lambda b: (-b.conf, b.l, b.t)):
        if not any(is_duplicate(box, other) for other in kept):
            kept.append(box)
    return kept


def _clean(raw, confidence: float, w: int, h: int, x: int, y: int) -> Box | None:
    l, t, r, b = map(float, raw)
    l, t, r, b = max(l, 0.), max(t, 0.), min(r, w), min(b, h)
    if not (r - l >= 2 and b - t >= 2 and 0 <= confidence <= 1):
        return None
    return Box(l + x, t + y, r + x, b + y, confidence)


class Detector:
    """No .pt, implicit weight download, external inference or concurrent session runs."""

    def __init__(self, runtime: Path, person_model: Path | None, *, device: str = "cpu",
                 ball_model: Path | None = None):
        import onnxruntime as ort
        if device not in {"cpu", "dml"}:
            raise InputError("不支持所选推理后端。")
        self.ball = capture._local_file(ball_model or runtime / "models" / "bball_model.onnx",
                                        max_bytes=32 << 20, absolute=True)
        if self.ball.sha256 != BALL_HASH:
            raise InputError("篮球模型校验失败，请重新选择 bball_model.onnx。")
        self.people = None
        if person_model is not None and person_model.is_file():
            self.people = capture._local_file(person_model, max_bytes=8 << 20, absolute=True)
            if self.people.sha256 != PLAYER_HASH:
                raise InputError("本地人物模型校验失败。")
        cv2.setNumThreads(1)
        self.requested = device
        self.net = self._open()
        self.fixed = {}
        self.bypassed = {}
        self.person = None
        self.opened = {"ball": self._provider(self.net)}
        self.version = ort.__version__
        self.ball_calls = self.person_calls = 0

    def _open(self, size=None):
        import onnxruntime as ort
        self.ball.verify_unchanged()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        if self.requested == "dml":
            opts.enable_mem_pattern = False
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        if size is not None:
            for name, value in (("batch", 1), ("height", size), ("width", size)):
                opts.add_free_dimension_override_by_name(name, value)
        return OnnxDetector(self.ball.path, device=self.requested, max_batch=1,
                            names={0: "ball", 1: "hoop"}, letterbox_mode="square",
                            session_options=opts)

    def _for_size(self, size):
        # DML specializes the first dynamic input. Subsequent non-matching
        # shapes can be recompiled on *every* frame. Keep rare sizes dynamic.
        if self.requested != "dml" or size not in (320, 512, 640) or size in self.bypassed:
            return self.net
        if size in self.fixed:
            return self.fixed[size]
        if self._provider(self.net) != "DmlExecutionProvider":
            return self.net
        if self.net.input_shape != ("batch", 3, "height", "width"):
            self.bypassed[size] = "dynamic_input"
            return self.net
        self.ball.verify_unchanged()
        try:
            session = self._open(size)
        except Exception as exc:
            self.ball.verify_unchanged()
            self.bypassed[size] = type(exc).__name__
            return self.net
        if session.input_shape != (1, 3, size, size):
            self.bypassed[size] = "effective_shape"
        elif self._provider(session) != "DmlExecutionProvider":
            self.bypassed[size] = "provider"
        else:
            self.fixed[size] = session
            return session
        return self.net

    @staticmethod
    def _provider(model):
        if model is None:
            return None
        providers = model.session.get_providers()
        if not providers:
            raise InputError("无法核实本机推理后端。")
        return providers[0]

    def fallbacks(self):
        # ORT can rebuild a session on CPU even after a successful DML startup.
        if self.requested == "cpu":
            return {}
        changed = {}
        for key, model in (("ball", self.net), ("person", self.person)):
            if model is not None and self._provider(model) != "DmlExecutionProvider":
                changed[key] = "run" if self.opened[key] == "DmlExecutionProvider" else "load"
        for size, model in self.fixed.items():
            if self._provider(model) != "DmlExecutionProvider":
                changed[f"ball_{size}"] = "run"
        return changed

    def report(self):
        self.ball.verify_unchanged()
        if self.people:
            self.people.verify_unchanged()
        return dict(ball_sha256=BALL_HASH, person_sha256=PLAYER_HASH if self.people else None,
                    requested=self.requested, provider=self._provider(self.net), runtime=self.version,
                    person_provider=self._provider(self.person), fallback=self.fallbacks(),
                    person_load_error=getattr(self.person, "load_error", None),
                    fixed_providers={str(n): self._provider(m) for n, m in self.fixed.items()},
                    dynamic_fallback={str(n): reason for n, reason in self.bypassed.items()},
                    ball_calls=self.ball_calls, person_calls=self.person_calls)

    def objects(self, image: np.ndarray, region=None, *, size: int = 640) -> tuple[list[Box], list[Box]]:
        x, y, right, bottom = region or (0, 0, image.shape[1], image.shape[0])
        cut = image[y:bottom, x:right]
        h, w = cut.shape[:2]
        if min(w, h) < 24:
            return [], []
        self.ball_calls += 1
        net = self._for_size(size)
        try:
            result = net.predict(cut, conf=.04, iou=.60, rect=False, imgsz=size)[0]
        except Exception as exc:
            if net is self.net:
                raise
            # Retry exactly the same pixels at the same scale once. Inference
            # errors on the normal path must still fail the entire operation.
            self.ball.verify_unchanged()
            self.bypassed[size] = "run_" + type(exc).__name__
            self.fixed.pop(size)
            result = self.net.predict(cut, conf=.04, iou=.60, rect=False, imgsz=size)[0]
        found = ([], [])
        for item in result.boxes:
            box = _clean(item.xyxy[0], float(item.conf[0]), w, h, x, y)
            if box is not None:
                found[int(item.cls[0])].append(box)
        return unique(found[0]), unique(found[1])

    def persons(self, image: np.ndarray, region=None) -> list[Box]:
        if self.people is None:
            return []
        if self.person is None:
            self.people.verify_unchanged()
            self.person = PersonDetector(self.people.path, device=self.requested)
            self.opened["person"] = self._provider(self.person)
        x, y, right, bottom = region or (0, 0, image.shape[1], image.shape[0])
        part = image[y:bottom, x:right]
        h, w = part.shape[:2]
        self.person_calls += 1
        boxes = []
        for raw, score in self.person.detect_scored(part, threshold=.105):
            box = _clean(raw, score, w, h, x, y)
            if box is not None and box.h >= 24 and .12 < box.w / box.h < 1.4:
                boxes.append(box)
        return unique(boxes)


def tiles(w: int, h: int):
    side = min(w, round(.94 * h))
    for x in sorted({0, (w - side) // 2, w - side}):
        yield x, 0, x + side, h
