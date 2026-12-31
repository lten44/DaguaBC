"""Serial local application service shared by the desktop and integration tests."""
from __future__ import annotations

import base64
from functools import lru_cache
import json
from pathlib import Path
import threading
from time import monotonic
from uuid import uuid4

import cv2

from ..adapters.analysis import PipelineCancelled
from . import contact_sheet, frame_notes
from .court import discover
from .decode import analysis_tools
from .highlights import plan, render, summary
from .media import Frame, InputError, Tools, Video, exact_frame, frames
from .players import shooters
from .preview import preview_hoops, resolve_selection
from .reel import basket_preview, playback_id
from .review import Archive, Review, SavePaused, require
from .scan import scan
from .vision import Box, Detector


def preview(frame: Frame, video: Video):
    ok, data = cv2.imencode(".jpg", frame.image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    require(ok, "此帧暂时无法显示。")
    return dict(pts=frame.pts, ms=video.relative_ms(frame.pts),
                jpeg=base64.b64encode(data).decode("ascii"))


def _frame_reader(tools):
    # Only immutable source previews. Never cache edits, overlays or failures.
    @lru_cache(maxsize=8)
    def read(video, lo, hi, unit, value):
        frame = (nearest(tools, video, value, lo, hi) if unit == "ms"
                 else exact_frame(tools, video, value))
        return preview(frame, video)

    return read


def first_frame(tools, v, lo, hi):
    stream = frames(tools, v, lo, min(hi, lo+v.ticks(1800)))
    try:
        return next(stream)
    finally:
        stream.close()


def nearest(tools, v, ms, lo, hi):
    require(type(ms) is int and v.relative_ms(lo) <= ms <= v.relative_ms(hi), "时刻超出分析范围。")
    t = v.start + v.ticks(ms)
    frames_at = frames(tools, v, max(lo, t-v.ticks(145)), min(hi, t+v.ticks(146)))
    return min(frames_at, key=lambda f: (abs(f.pts-t), f.pts))


def _phase_action(r: Review, item):
    """Normalize a hand-written range, preserving exact PTS from suggestions."""
    require(isinstance(item, dict) and item.get("type") == "phase", "比赛阶段操作无效。")

    def endpoint(name):
        ms = name + "Ms"
        require((name in item) != (ms in item), "阶段边界缺失或重复。")
        if name in item:
            return item[name]
        value = item[ms]
        low, high = r.video.relative_ms(r.lo), r.video.relative_ms(r.hi)
        require(type(value) is int and low <= value <= high, "请选择分析范围内的起止时间。")
        if value == low or value == high:
            return r.lo if value == low else r.hi
        return r.video.start + r.video.ticks(value)

    a, z = endpoint("start"), endpoint("end")
    require(type(a) is int and type(z) is int and r.lo <= a < z <= r.hi,
            "请选择分析范围内的起止时间。")
    return dict(type="phase", phase=item.get("phase"), start=a, end=z)


def kit_frame(tools: Tools, r: Review, d):
    """Decode an in-memory clothing crop at one trusted source PTS. Never persist a thumbnail."""
    e = d.event
    shot = e["shooter"]
    release = shot.get("release")
    if not release:
        return dict(id=e["id"])
    printed = set(shot.get("print_frames", []))
    allowed = set(shot.get("references", []))
    choices = [p for p in shot.get("appearance", []) if p["pts"] in allowed]
    if shot.get("edge"):
        entered = shot["edge"]["entered"]
        item = min((p for p in choices if entered <= p["pts"] <= release["pts"]+r.video.ticks(1250)),
                   key=lambda p: p["pts"], default=release)
    else:
        item = max((p for p in choices if p["pts"] <= release["pts"]),
                   key=lambda p: (p["pts"] in printed, p["pts"]), default=release)
    pts, box, v = item["pts"], Box(*item["box"]), r.video
    require(r.lo <= pts < r.hi, "出手画面不在已核实的范围内。")
    left, right = max(0, round(box.x-.41*box.w)), min(v.width, round(box.x+.41*box.w))
    top, bottom = max(0, round(box.t+.28*box.h)), min(v.height, round(box.t+.81*box.h))
    if min(right-left, bottom-top) < 32:
        return dict(id=e["id"])
    window = (left, top, right-left, bottom-top)
    data = list(frames(tools, v, pts, pts+1, width=160, crop=window))
    require(len(data) == 1 and data[0].pts == pts, "无法核实衣着画面的时间。")
    return dict(id=e["id"], **preview(data[0], v))


class Worker:
    def __init__(self, runtime: Path, storage: Path, person: Path | None, *, tools: Tools | None = None,
                 note_mode: str = "outcome", model_picker=None):
        self.runtime, self.person = runtime, person
        self.model_picker = model_picker
        self.ball = runtime / "models" / "bball_model.onnx"
        if model_picker is not None:
            paths = model_picker(runtime)
            self.ball, self.person = paths["ball"], paths["person"]
        self.note_mode = note_mode
        self.queue_spec = None
        self.additions = {}
        self.storage = storage if note_mode == "outcome" else storage / frame_notes.NOTE_FOLDERS[note_mode]
        self.primary_notes = self.storage
        self.tools = tools or Tools.trusted(runtime)
        self.read_frame = _frame_reader(self.tools)
        self.archive = Archive(storage) if note_mode == "outcome" else None
        self.model: Detector | None = None
        self.review: Review | None = None
        self.unsaved: tuple[Review, bool] | None = None
        self.source: Video | None = None
        self.notebook: frame_notes.Notebook | None = None
        self.fingerprints: dict[tuple, str] = {}
        self.opening: tuple | None = None
        self.reference = None
        self.choices: list[dict] = []
        self.last_message = 0.
        self.stage = ""
        self.sink = lambda message: None
        self.interrupted = threading.Event()

    def close(self):
        if self.archive is not None:
            self.archive.close()

    def progress(self, stage, amount):
        if self.interrupted.is_set():
            raise PipelineCancelled()
        if stage != self.stage or monotonic()-self.last_message >= .28 or amount == 1:
            self.last_message = monotonic()
            self.stage = stage
            self.sink(dict(stage=stage, progress=min(1., max(0., amount))))

    def detector(self, device):
        require(device in ("cpu", "dml"), "请选择 CPU 或 DirectML。")
        if self.model is None or self.model.requested != device or (device == "dml" and self.model.fallbacks()):
            self.progress("load", 0.)
            self.model = None
            ball = getattr(self, "ball", self.runtime / "models" / "bball_model.onnx")
            require(ball is not None, "请先选择并校验篮球模型 bball_model.onnx，再开始识别。")
            self.model = Detector(self.runtime, self.person, device=device, ball_model=ball)
            self.progress("load", 1.)
        return self.model

    def digest(self, v: Video):
        v.check()
        key = (v.path, v.stamp)
        if key not in self.fingerprints:
            self.fingerprints[key] = v.fingerprint(lambda f: self.progress("fingerprint", f))
        return self.fingerprints[key]

    def current(self, msg) -> Review:
        r = self.review
        require(r is not None and r.uid == msg.get("session"), "请重新打开对应的分析记录。")
        require(type(msg.get("revision")) is int and msg["revision"] == r.revision, "记录已变化，请重新打开。")
        r.video.check()
        self.archive.check(r.uid, r.revision)
        return r

    def _finish(self, draft: Review, unresolved: bool) -> dict:
        def waiting():
            if self.interrupted.is_set():
                return False
            self.sink(dict(stage="waitingToSave", progress=0.))
            return True

        try:
            self.archive.save(draft.video, draft.report, uid=draft.uid, waiting=waiting,
                              initial=draft.log[0] if draft.log else None)
        except SavePaused:
            self.unsaved = draft, unresolved
            return dict(unsaved=draft.uid, file=draft.video.path.name)
        self.unsaved = None
        self.review = None
        try:
            self.review = self.archive.open(draft.uid, draft.video, draft.report["source"]["revision_sha256"])
            return dict(self.review.view(), **({"selectionUnresolved": True} if unresolved else {}))
        except Exception as exc:
            return dict(saved=draft.uid, notice=f"分析已保存，暂时无法重开（{type(exc).__name__}）。请从最近记录查看。")

    def handle(self, msg: dict) -> dict:
        command = msg.get("command")
        self.stage = ""
        if self.note_mode != "outcome":
            require(command in ("note_queue", "note_close", "note_open", "note_mode", "note_frame", "note_save"),
                    "本窗口只接受逐帧标注。")
            if command == "note_open":
                require(self.queue_spec is not None and isinstance(msg.get("label"), str) and "event" not in msg,
                        "请先读取选段。")
            if command == "note_save":
                require(self.queue_spec == frame_notes.queue(self.storage, mode=self.note_mode)[0],
                        "选段已变化，未保存，请重开窗口。")
                if self.notebook and self.notebook.meta["label"] in self.additions:
                    label = self.notebook.meta["label"]
                    frame_notes.verify_extra(self.storage, self.queue_spec, self.additions[label])
        if self.unsaved:
            draft, unresolved = self.unsaved
            require(command in ("retry_save", "discard_save") and msg.get("unsaved") == draft.uid,
                    "上一次分析还没保存，请先重试保存或放弃本次结果。")
            if command == "discard_save":
                self.unsaved = None
                return dict(discarded=draft.uid)
            self.progress("saving", 0.)
            return self._finish(draft, unresolved)
        if command in ("retry_save", "discard_save"):
            return dict(noDraft=True, notice="当前进程没有待保存结果，请查看最近记录。")
        if command == "note_queue":
            require(msg.get("purpose", "outcome") == self.note_mode,
                    "标注入口和服务不匹配，请重开对应窗口。")
            extra = msg.get("supplement", False)
            require(type(extra) is bool and (not extra or self.note_mode == "challenge"), "选段组无效。")
            if self.note_mode != "outcome":
                self.notebook = None
                self.queue_spec = None
                self.additions = {}
                # Only two fixed local roots. A caller cannot choose a path or
                # point the supplemental journal at the primary recording.
                primary = self.primary_notes
                more = primary.parent / "supplement" / primary.name
                self.storage = more if extra else primary
                spec, labels = frame_notes.queue(self.storage, mode=self.note_mode)
                data = dict(labels=labels, purpose=self.note_mode)
                if self.note_mode == "challenge":
                    if extra:
                        first, names = frame_notes.queue(primary, mode="challenge")
                        require(first["sha256"] != spec["sha256"] and not set(names).intersection(labels),
                                "补充题和第一组重复，请核对选段。")
                        try:
                            additional = frame_notes.extra_clips(more, spec)
                            require(not set(names).intersection(c["label"] for c in additional),
                                    "增补题编号与第一组重复。")
                            self.additions = {c["label"]: c for c in additional}
                        except InputError as exc:
                            data["notice"] = f"{exc} 原有题目仍可使用。"
                    displayed = dict(spec, clips=spec["clips"] + list(self.additions.values()))
                    labels.extend(self.additions)
                    data.update(completed=frame_notes.completed(self.storage, displayed),
                                tasks={c["label"]: c["purpose"] for c in displayed["clips"]},
                                supplement=extra, hasSupplement=(more / "frame-queue-v1.json").is_file(),
                                digest=spec["sha256"],
                                file=Path(spec["source"]).name)
                self.queue_spec = spec
                return data
            _, labels = frame_notes.queue(self.storage)
            return dict(labels=labels)
        if command == "note_close":
            self.notebook = None
            return dict(closed=True)
        if command == "note_open":
            self.notebook = None
            if "label" in msg:
                book = frame_notes.from_queue(self.storage, self.tools, msg["label"], self.digest,
                                              expected=self.queue_spec, addition=self.additions.get(msg["label"]))
            else:
                book = frame_notes.for_event(self.storage, self.current(msg), msg.get("event"))
            zoom = bool(book.meta["focus"]) and not (
                self.note_mode == "challenge" and book.meta["purpose"] == "shooter")
            if book.meta["label"] in self.additions:
                # Verify both views and the full tick sequence on a new question.
                book.load(self.tools, not zoom, self.progress)
            info = book.load(self.tools, zoom, self.progress)
            marks = info["state"]["marks"]
            if marks and marks[-1]["zoom"] != zoom:
                zoom = marks[-1]["zoom"]
                info = book.load(self.tools, zoom, self.progress)
            self.notebook = book
            return dict(**info, zoom=zoom)
        if command in ("note_mode", "note_frame", "note_save"):
            book = self.notebook
            require(book and book.key == msg.get("clip"), "请重新打开标注片段。")
            if command == "note_mode":
                info = book.load(self.tools, msg.get("zoom"), self.progress)
                return dict(**info, zoom=msg["zoom"])
            return book.show(msg) if command == "note_frame" else book.change(msg)
        if command == "models":
            require(self.model_picker is not None, "当前入口不支持配置模型。")
            if msg.get("downloadBall") is True:
                paths = self.model_picker(self.runtime, download=True)
            else:
                paths = self.model_picker(self.runtime, msg.get("path"))
            if (paths["ball"], paths["person"]) != (self.ball, self.person) or msg.get("path") is not None:
                self.model = None
            self.ball, self.person = paths["ball"], paths["person"]
            return {key: value is not None for key, value in paths.items()}
        if command == "list":
            return dict(recent=self.archive.recent(), personAvailable=self.person is not None)
        if command == "inspect":
            path = msg.get("path")
            require(isinstance(path, str) and path, "请选择录像。")
            v = Video.open(path, self.tools)
            lo, hi = v.span(msg.get("start", 0), None)
            model = self.detector(msg.get("device", "cpu"))
            frame = first_frame(self.tools, v, lo, hi)
            boxes = discover(model, frame.image, wide=True)
            sx, sy = v.width/frame.image.shape[1], v.height/frame.image.shape[0]
            players = model.persons(frame.image) if boxes and model.people else []
            choices = preview_hoops([b.scale(sx, sy) for b in boxes], [p.scale(sx, sy) for p in players],
                                    v.width, v.height)
            data = dict(path=str(v.path), file=v.path.name, width=v.width, height=v.height,
                        sourceId=playback_id(v), sourceSize=v.stamp[2], sourceModified=v.stamp[3]//1_000_000,
                        duration=v.relative_ms(v.end), start=msg.get("start", 0), square=v.square,
                        boxes=[p["box"] for p in choices], choices=choices, image=preview(frame, v),
                        detector=model.report())
            self.source, self.review = v, None
            self.opening = (lo, frame.pts)
            self.reference = (lo, frame.pts, frame.digest())
            self.choices = choices
            return data
        if command == "analyze":
            v = self.source
            require(v is not None and msg.get("path") == str(v.path), "请先预览本次录像。")
            lo, hi = v.span(msg.get("start", 0), msg.get("end"))
            hint = msg.get("hint")
            if hint is not None:
                require(isinstance(hint, dict) and self.opening == (lo, hint.get("pts")),
                        "起点发生变化，请重新预览并点选。")
            choice = msg.get("selection")
            if choice is not None:
                require(hint is None and isinstance(choice, dict) and type(choice.get("pts")) is int
                        and self.opening == (lo, choice["pts"]), "预览起点已变化，请更新后再选主框。")
                ids = choice.get("indexes")
                require(isinstance(ids, list) and ids and all(type(i) is int and 0 <= i < len(self.choices)
                        and self.choices[i]["selectable"] for i in ids) and len(set(ids)) == len(ids),
                        "请重新选择预览中的完整篮筐。")
            def show(batch):
                if self.interrupted.is_set():
                    raise PipelineCancelled()
                self.sink(dict(preview=batch))

            v.check()
            model = self.detector(msg.get("device", "cpu"))
            def update(stage, amount):
                if stage != self.stage or monotonic()-self.last_message >= .28:
                    v.check()
                self.progress(stage, amount)

            def check_cancelled():
                if self.interrupted.is_set():
                    raise PipelineCancelled()

            io = analysis_tools(self.tools, v, msg.get("device", "cpu"), self.reference, check_cancelled)
            game = scan(model, io, v, lo, hi, lambda: self.digest(v),
                        progress=update, hint=hint,
                        preview=show if msg.get("firstLook") is True else None)
            actions = []
            if choice is not None:
                hoops = resolve_selection([self.choices[i] for i in ids], choice["pts"], game["hoops"])
                if hoops:
                    actions.append(dict(type="targets", epoch=0, hoops=hoops))
                else:
                    game["selection_unresolved"] = True
            if msg.get("basketPreview") is True:
                targets = {op["epoch"]: set(op["hoops"]) for op in actions}
                reel = basket_preview(v, game, targets)
                if reel:
                    v.check()
                    show(reel)
                    check_cancelled()
            shooters(model, io, v, game, progress=update)
            if io.full_reader is not None:
                game["detector"]["decode"] = io.full_reader.report()
            self.progress("saving", 0.)
            return self._finish(Review(uuid4().hex, v, game, actions), choice is not None and not actions)
        if command == "open":
            uid = msg.get("session")
            path, _ = self.archive.location(uid)
            v = Video.open(path, self.tools)
            r = self.archive.open(uid, v, self.digest(v))
            self.source, self.opening, self.review = v, None, r
            self.reference = None
            self.choices = []
            return r.view()
        # The worker can exit after SQLite COMMIT and before the view
        # reaches the desktop. Only an explicit retry of the same local
        # selection may take a receipt from the append-only journal.
        retry = command == "edit" and msg.get("checkSelection") is True
        if retry:
            uid, previous, action = msg.get("session"), msg.get("revision"), msg.get("action")
            require(type(previous) is int and previous >= 0 and isinstance(action, dict)
                    and action.get("type") in ("phase", "phases", "practice"),
                    "只能核对同一条比赛阶段或练习球记录。")
            require(self.review is None or self.review.uid == uid, "请重新打开对应的分析记录。")
            path, _ = self.archive.location(uid)
            v = self.review.video if self.review else Video.open(path, self.tools)
            r = self.archive.open(uid, v, self.digest(v))
            require(r.revision in (previous, previous+1), "记录已更新，请重新打开后再试。")
        else:
            r = self.current(msg)
        if command == "practice_preview":
            from .practice import motion, suggest
            state = r.view()

            def measure(event):
                self.progress("practice", 0.)
                return motion(self.tools.ffmpeg, state, event)

            suggestions = suggest(state, measure)
            self.current(msg)
            self.progress("practice", 1.)
            return dict(suggestions=suggestions)
        if command == "shot_cards":
            cards = contact_sheet.selection(r, msg.get("events"), reading=True)
            result = [contact_sheet.read(self.tools, r, card) for card in cards]
            self.current(msg)
            return dict(cards=result)
        if command == "compare":
            ids, group = msg.get("events"), msg.get("group")
            require(isinstance(group, str) and group and group not in r.disputed_groups(),
                    "请逐球确认有不同姓名的分组。")
            choices = {d.event["id"]: d for d in r.nameable(group)}
            require(isinstance(ids, list) and 1 <= len(ids) <= 6 and
                    all(isinstance(k, str) and k in choices for k in ids) and len(set(ids)) == len(ids),
                    "分组已变化，请重新查看待命名的片段。")
            return dict(frames=[kit_frame(self.tools, r, choices[k]) for k in ids])
        if command == "frame":
            # current() already checked the revision and source stamp, including on hits.
            unit = "ms" if "ms" in msg else "pts"
            value = msg.get(unit)
            require(type(value) is int and (unit == "ms" or r.lo <= value < r.hi),
                    "请选择已记录的画面。")
            return self.read_frame(r.video, r.lo, r.hi, unit, value).copy()
        if command == "edit":
            action = msg.get("action")
            require(isinstance(action, dict), "复核操作无效。")
            if action.get("type") == "manual":
                frame = nearest(self.tools, r.video, action.get("ms"), r.lo, r.hi)
                action = dict(type="manual", pts=frame.pts, name=action.get("name", ""),
                              hoop=action.get("hoop", "manual"))
            if action.get("type") == "phase":
                action = _phase_action(r, action)
            if action.get("type") == "phases":
                items = action.get("intervals")
                require(isinstance(items, list) and items, "请先划出一段比赛时间。")
                action = dict(type="phases", intervals=[_phase_action(r, item) for item in items])
            if retry:
                if r.revision != previous:
                    require(json.dumps(r.log[-1], sort_keys=True, allow_nan=False) ==
                            json.dumps(action, sort_keys=True, allow_nan=False),
                            "保存版本与本次修改不同。请核对原选择或重新打开记录。")
                    self.archive.check(r.uid, r.revision)
                else:
                    r = self.archive.change(r, previous, action)
                self.source, self.opening, self.review = v, None, r
                self.reference, self.choices = None, []
                return r.view()
            self.review = self.archive.change(r, r.revision, action)
            return self.review.view()
        opts = dict(vertical=msg.get("vertical", False), matches_only=msg.get("matchesOnly", False))
        if command == "plan":
            return dict(players=summary(plan(r, **opts)))
        if command == "export":
            destination = msg.get("destination")
            require(isinstance(destination, str) and destination, "请选择导出位置。")
            return render(r, self.tools, Path(destination), **opts, progress=self.progress,
                          cancelled=self.interrupted.is_set,
                          check_revision=lambda: self.archive.check(r.uid, r.revision))
        raise InputError("没有对应的本地功能。")
