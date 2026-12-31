"""Frame annotations from the local reviewer. Never consulted by the detector or export."""
from __future__ import annotations

import base64
from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sqlite3

import cv2

from .media import InputError, Video, frames
from .review import encode, require

APP_ID = 0x44424631
LIMIT = 156 << 20
DECISIONS = ("made", "missed", "unclear", "unmarked")
NOTE_FOLDERS = {"shooter": "shooters", "challenge": "challenges"}


def _key(data):
    return sha256(encode(data).encode("utf8")).hexdigest()


def _ints(data, n):
    return isinstance(data, list) and len(data) == n and all(type(x) is int for x in data)


def queue(directory, *, mode="outcome"):
    if mode != "outcome":
        require(directory.is_absolute() and directory.resolve() == directory
                and directory.name == NOTE_FOLDERS.get(mode), "标注目录无效。")
    path = directory / "frame-queue-v1.json"
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 65536,
            "没有待标注的本机选段，可从分析记录中选择一个球。")
    spec = json.loads(path.read_text("utf8"))
    require(isinstance(spec, dict) and spec.get("version") == 1 and isinstance(spec.get("clips"), list)
            and 1 <= len(spec["clips"]) <= 32, "选段清单无效。")
    names = [c.get("label") for c in spec["clips"] if isinstance(c, dict)]
    require(len(names) == len(spec["clips"]) and
            all(isinstance(x, str) and re.fullmatch(r"[A-Z0-9]{1,5}", x) for x in names)
            and len(set(names)) == len(names), "选段编号无效。")
    require(spec.get("purpose", "outcome") == mode and all("challenge" not in c and (
            c.get("purpose") in ("shooter", "outcome") if mode == "challenge" else "purpose" not in c)
            for c in spec["clips"]), "选段用途不符，请检查标注入口。")
    if mode != "outcome":
        require(all(isinstance(c.get("pixels"), dict) and c.get("focus") is not None
                    and isinstance(c.get("event"), str) and re.fullmatch(r"evt-[0-9a-f]{64}", c["event"])
                    and isinstance(c.get("record"), str) and re.fullmatch(r"[0-9a-f]{32}", c["record"])
                    for c in spec["clips"]) and len({c["event"] for c in spec["clips"]}) == len(names),
                "选段缺少原帧或事件校验。")
    return spec, names


def extra_clips(directory: Path, original: dict):
    """Append questions without changing a running review of the original clips.

    Inherit the entire recording identity from the byte-pinned supplemental
    manifest. Do not change the hash, journal keys or save guard of its clips.
    """
    require(directory.name == "challenges" and directory.parent.name == "supplement"
            and directory.resolve() == directory and original["purpose"] == "challenge",
            "增补题目录不符。")
    path = directory / "extra-queue-v1.json"
    try:
        if not path.is_symlink() and not path.exists():
            return []
        require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 65536,
                "增补清单无效。")
        data = json.loads(path.read_text("utf8"))
        base = (directory / "frame-queue-v1.json").read_bytes()
        require(isinstance(data, dict) and set(data) == {"version", "base", "clips"}
                and data["version"] == 1 and data["base"] == sha256(base).hexdigest()
                and json.loads(base.decode("utf8")) == original, "增补题与原清单不匹配。")
    except InputError:
        raise
    except (OSError, ValueError, RecursionError) as exc:
        raise InputError("无法核对增补题。") from exc
    clips = data["clips"]
    known = original["clips"].copy()
    require(isinstance(clips, list) and 0 < len(clips) <= 32 - len(known), "增补题数量无效。")

    def matches(s, pattern):
        return isinstance(s, str) and re.fullmatch(pattern, s)

    for c in clips:
        require(isinstance(c, dict) and set(c) == {"label", "start", "end", "anchor", "purpose",
                                                 "focus", "record", "event", "pixels"}
                and matches(c["label"], r"[A-Z0-9]{1,5}") and c["purpose"] in ("outcome", "shooter")
                and matches(c["record"], r"[0-9a-f]{32}") and matches(c["event"], r"evt-[0-9a-f]{64}")
                and _ints(c["focus"], 4) and _ints([c["start"], c["anchor"], c["end"]], 3)
                and c["start"] <= c["anchor"] < c["end"]
                and isinstance(c["pixels"], dict) and set(c["pixels"]) == {"wide", "focus"}
                and all(matches(d, r"[0-9a-f]{64}") for d in c["pixels"].values()), "增补选段无效。")
        require(not any(k["label"] == c["label"] or k["event"] == c["event"] or
                        (k["purpose"] == c["purpose"] and
                         max(k["start"], c["start"]) <= min(k["anchor"], c["anchor"]) and
                         max(k["anchor"], c["anchor"]) < min(k["end"], c["end"])) for k in known),
                "增补题重复。")
        known.append(c)
    return clips


def verify_extra(directory, original, clip):
    require(any(encode(c) == encode(clip) for c in extra_clips(directory, original)),
            "增补题已变化，请重新打开。")


def from_queue(directory, tools, label, fingerprint, *, expected=None, addition=None):
    mode = "outcome" if expected is None else expected["purpose"]
    spec, names = queue(directory, mode=mode)
    if expected is not None:
        require(spec == expected, "选段已变化，请重开窗口。")
    if addition is not None:
        require(mode == "challenge" and label == addition["label"], "增补题编号无效。")
        verify_extra(directory, spec, addition)
    else:
        require(label in names, "选段已变化，请重新打开。")
    v = Video.open(spec["source"], tools)
    # A prepared queue can attest both decoded views of each shot. Verify
    # the entire requested view before displaying it, including every PTS.
    # Otherwise take the same full-file digest as the main review.
    clip = addition if addition is not None else spec["clips"][names.index(label)]
    if mode == "shooter":
        clip = dict(clip, purpose="shooter")
    elif mode == "challenge":
        clip = dict(clip, challenge=True)
    signed = clip.get("pixels")
    if signed is not None:
        require(isinstance(signed, dict) and all(isinstance(signed.get(k), str)
                and re.fullmatch(r"[0-9a-f]{64}", signed[k]) for k in ("wide", "focus")),
                "原帧校验记录无效。")
    require(list(v.stamp) == spec.get("stamp") and
            [v.base.numerator, v.base.denominator] == spec.get("time_base")
            and (signed or fingerprint(v) == spec.get("sha256")), "选段对应的录像已更改。")
    return Notebook(directory, v, spec["sha256"], clip)


def chain_start(video, digest, clip, zoom):
    header = [digest, video.width, video.height, video.base.numerator, video.base.denominator,
              clip["anchor"], clip["start"], clip["end"], clip["focus"], zoom]
    # The original outcome queues must keep their existing frame checksums.
    if clip.get("challenge"):
        header.append("challenge")
    if "purpose" in clip:
        header.extend([clip["purpose"], clip["label"], clip["record"], clip["event"]])
    return sha256(encode(header).encode("utf8"))


def include_frame(chain, frame):
    chain.update(frame.pts.to_bytes(8, "big", signed=True))
    chain.update(frame.image)


def for_event(directory, review, event):
    v = review.video
    e = review.decision(event).event
    t = e["pts"]
    focus = None
    if e.get("box"):
        a, b, c, d = e["box"]
        w = min(v.width, max(240, round((c-a)*12)))
        h = min(v.height, max(144, round(w*9/16)))
        left = max(0, min(v.width-w, round((a+c-w)/2)))
        top = max(0, min(v.height-h, round((b+d-h)/2)))
        focus = [left, top, w, h]
    return Notebook(directory, v, review.report["source"]["revision_sha256"],
                    dict(label="片段", anchor=t, start=max(review.lo, t-v.ticks(3300)),
                         end=min(review.hi, t+v.ticks(1700)), focus=focus, event=event, record=review.uid))


def _text(value):
    require(isinstance(value, str) and len(value) <= 180 and
            all(c.isprintable() or c == "\n" for c in value), "标注请控制在 180 个字内。")
    return value.strip()


def _state(ops):
    active, reverted = [], []
    for op in ops:
        if op["type"] == "undo":
            require(active, "没有可撤销的标注。")
            reverted.append(active.pop())
        elif op["type"] == "redo":
            require(reverted, "没有可恢复的标注。")
            active.append(reverted.pop())
        else:
            active.append(op)
            reverted.clear()
    result = dict(revision=len(ops), verdict="unmarked", note="", marks=[],
                  canUndo=bool(active), canRedo=bool(reverted))
    for op in active:
        if op["type"] == "mark":
            result["marks"].append(op)
            result.pop("unclearPerson", None)
        elif op["type"] == "unclear_person":
            require(not result["marks"], "已有圈选，请先撤销或移除。")
            result["unclearPerson"] = True
        elif op["type"] == "judge":
            result.update(verdict=op["verdict"], note=op["text"], judgedAt=op["pts"])
        elif op["type"] == "remove":
            old = result["marks"]
            result["marks"] = [m for m in old if m["id"] != op["mark"]]
            require(len(result["marks"])+1 == len(old), "这个圈已移除。")
        else:
            raise InputError("未知标注。")
    return result


def _read(db, key, source):
    ops = []
    for rev, raw, digest in db.execute(
            "SELECT revision, action, checksum FROM notes WHERE clip=? ORDER BY revision", (key,)):
        require(rev == len(ops)+1 and _key([key, rev, raw]) == digest, "标注记录不完整，未改写。")
        op = json.loads(raw)
        if source.get("purpose") == "shooter":
            require(op.get("type") in ("mark", "remove", "undo", "redo", "unclear_person"),
                    "出手标注中有不支持的操作。")
        else:
            require(op.get("type") != "unclear_person", "进球标注中有不支持的操作。")
        ops.append(op)
    return ops


def _open(path, writing):
    require(path.resolve() == path.absolute() and not path.is_symlink()
            and (not path.exists() or path.is_file() and path.stat().st_nlink == 1),
            "标注文件位置无效。")
    fresh = not path.exists()
    db = sqlite3.connect(path.as_uri()+("?mode=rwc" if writing else "?mode=ro"), uri=True, timeout=3)
    try:
        db.execute("PRAGMA trusted_schema=OFF")
        if writing:
            db.execute("BEGIN IMMEDIATE")
        if fresh and writing and db.execute("PRAGMA application_id").fetchone()[0] == 0:
            require(not db.execute("SELECT 1 FROM sqlite_master").fetchone(), "已有其他记录，未改写。")
            db.execute(f"PRAGMA application_id={APP_ID}")
            db.execute("CREATE TABLE clips(id TEXT PRIMARY KEY, source TEXT NOT NULL)")
            db.execute("""CREATE TABLE notes(clip TEXT, revision INTEGER, created TEXT, action TEXT,
                        checksum TEXT, PRIMARY KEY(clip, revision))""")
        require(db.execute("PRAGMA application_id").fetchone()[0] == APP_ID, "标注文件格式不匹配。")
        return db
    except Exception:
        db.close()
        raise


def read_notes(path: Path):
    """Offline readback includes native ticks and original source-pixel circles, no frame data."""
    if not path.exists():
        return []
    with closing(_open(path, False)) as db:
        db.execute("BEGIN")
        out = []
        for key, raw in db.execute("SELECT id, source FROM clips ORDER BY rowid"):
            source = json.loads(raw)
            require(_key(source) == key, "标注来源校验失败。")
            out.append(dict(clip=key, source=source, state=_state(_read(db, key, source))))
        return out


def completed(directory, spec):
    """Only current answers for the exact clip, including its two frame checksums."""
    keys = {_key(dict(clip, challenge=True)) for clip in spec["clips"]}
    done = []
    for entry in read_notes(directory / "frame-notes-v1.sqlite"):
        m, state = entry["source"], entry["state"]
        if m.get("challenge") not in keys or m["sha256"] != spec["sha256"]:
            continue
        answered = (state["marks"] or state.get("unclearPerson") if m["purpose"] == "shooter"
                    else state["verdict"] != "unmarked")
        if answered:
            done.append(m["label"])
    return done


class Notebook:
    def __init__(self, directory, v, digest, clip):
        self.file = directory / "frame-notes-v1.sqlite"
        self.video = v
        self.checks = clip.get("pixels")
        require(isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest), "录像标识无效。")
        a, t, z = clip["start"], clip["anchor"], clip["end"]
        require(_ints([a, t, z], 3) and v.start <= a <= t < z <= v.end and (z-a)*v.base <= 6,
                "选段时刻无效。")
        area = clip["focus"]
        if area is not None:
            require(_ints(area, 4) and min(area[:2]) >= 0 and min(area[2:]) >= 32 and
                    area[0]+area[2] <= v.width and area[1]+area[3] <= v.height, "篮圈区域无效。")
        self.meta = dict(sha256=digest, base=[v.base.numerator, v.base.denominator], origin=v.start,
                         width=v.width, height=v.height, **{k: clip[k] for k in
                         ("label", "anchor", "start", "end", "focus", "event", "record")})
        if "purpose" in clip:
            self.meta["purpose"] = clip["purpose"]
        if clip.get("challenge"):
            self.meta["challenge"] = _key(clip)
        self.frames = {}
        self.times = []
        self.key = None
        self.display = None
        self.used = 0

    def load(self, tools, zoom, progress):
        self.video.check()
        m, v = self.meta, self.video
        require(type(zoom) is bool and (not zoom or m["focus"]), "此片段没有局部区域。")
        if zoom not in self.frames:
            crop = tuple(m["focus"]) if zoom else None
            chain = chain_start(v, m["sha256"], m, zoom)
            cache = {}
            cost = 0
            for f in frames(tools, v, m["start"], m["end"], width=1280, crop=crop):
                require(len(cache) < 480 and f.pts not in cache, "该段帧数超出限制。")
                if len(cache) % 10 == 0:
                    progress("frames", (f.pts-m["start"])/(m["end"]-m["start"]))
                if self.checks:
                    include_frame(chain, f)
                ok, image = cv2.imencode(".jpg", f.image, [cv2.IMWRITE_JPEG_QUALITY, 97 if zoom else 90])
                require(ok, "原始画面未能显示。")
                cost += image.nbytes
                require(cost <= LIMIT, "这段画面过大，请使用更短的范围。")
                cache[f.pts] = image.tobytes()
            times = list(cache)
            if self.checks:
                require(chain.hexdigest() == self.checks["focus" if zoom else "wide"],
                        "选段与原录像画面不一致，未开放标注。")
            require(m["anchor"] in cache and (not self.times or times == self.times), "画面时刻不一致。")
            if not self.times:
                self.times = times
                m["times"] = times
                self.key = _key(m)
            if cost + self.used > LIMIT:
                self.frames.clear()
                self.used = 0
            self.frames[zoom] = cache
            self.used += cost
            progress("frames", 1.)
        self.display = None
        state = _state([])
        if self.file.exists():
            with closing(_open(self.file, False)) as db:
                state = _state(_read(db, self.key, self.meta))
        return dict(clip=self.key, source=m, state=state)

    def show(self, msg):
        self.video.check()
        t, z, i = msg.get("pts"), msg.get("zoom"), msg.get("index")
        require(self.key and msg.get("clip") == self.key and type(z) is bool and z in self.frames and
                type(i) is int and 0 <= i < len(self.times) and type(t) is int and self.times[i] == t,
                "画面已变化，请重新定位。")
        image = self.frames[z][t]
        self.display = dict(clip=self.key, pts=t, index=i, zoom=z, image=sha256(image).hexdigest())
        return dict(**self.display, ms=self.video.relative_ms(t), jpeg=base64.b64encode(image).decode("ascii"))

    def change(self, msg):
        self.video.check()
        d = self.display
        require(d and all(type(msg.get(k)) is type(val) and msg[k] == val for k, val in d.items()),
                "请等待指定原帧显示后再标注。")
        op, rev = msg.get("action"), msg.get("revision")
        require(isinstance(op, dict) and type(rev) is int and rev >= 0, "标注操作无效。")
        kind = op.get("type")
        row = dict(type=kind, pts=d["pts"], index=d["index"], image=d["image"], zoom=d["zoom"])
        if kind == "mark":
            x, y, r = (op.get(k) for k in ("x", "y", "radius"))
            left, top, w, h = self.meta["focus"] if d["zoom"] else (0, 0, self.video.width, self.video.height)
            require(all(type(c) in (int, float) and abs(c) <= 16384 and math.isfinite(c) for c in (x, y, r))
                    and left <= x < left+w and top <= y < top+h and 1 <= r <= max(w, h), "画圈位置超出画面。")
            row.update(id=rev+1, x=x, y=y, radius=r, text=_text(op.get("text", "")))
        elif kind == "unclear_person":
            require(self.meta.get("purpose") == "shooter", "请使用进球判断。")
        elif kind == "judge":
            require(self.meta.get("purpose") != "shooter", "出手标注只保存圈和说明。")
            require(op.get("verdict") in DECISIONS, "请选择进球、没进或看不清。")
            row.update(verdict=op["verdict"], text=_text(op.get("text", "")))
        elif kind == "remove":
            require(type(op.get("mark")) is int, "请选择要移除的圈。")
            row.update(mark=op["mark"])
        else:
            require(kind in ("undo", "redo"), "不支持该标注。")
        try:
            with closing(_open(self.file, True)) as db:
                ops = _read(db, self.key, self.meta)
                if len(ops) == rev+1 and ops[-1] == row:
                    return _state(ops)
                require(len(ops) == rev, "另一窗口更新了标注，请重新载入该片段。")
                state = _state([*ops, row])
                require(len(state["marks"]) <= 96, "该选段的圈已达上限。")
                source = encode(self.meta)
                if not ops:
                    db.execute("INSERT INTO clips VALUES (?, ?)", (self.key, source))
                else:
                    require(db.execute("SELECT source FROM clips WHERE id=?", (self.key,)).fetchone()
                            == (source,), "标注来源不一致，已停止保存。")
                self.video.check()
                raw = encode(row)
                db.execute("INSERT INTO notes VALUES (?, ?, ?, ?, ?)",
                           (self.key, rev+1, datetime.now(timezone.utc).isoformat(), raw,
                            _key([self.key, rev+1, raw])))
                db.commit()
                return state
        except sqlite3.Error as exc:
            raise InputError("标注还没保存，请重试或先关闭另一个写入窗口。") from exc
