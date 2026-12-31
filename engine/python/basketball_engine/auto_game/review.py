"""Local review journal, isolated from existing DaguaBC databases and exports."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
from time import monotonic
from uuid import uuid4

from p3.event_ledger import physical_event_id
from . import ball_replay, contact_sheet
from .layout import choices
from .media import InputError, Video
from .ownership import screen_weak_contact
from .preview import side_suggestions
from .reel import (basket_preview, motion_companions, passage_span, playback_id, playback_span, player_ranges,
                   verified_aliases)
from .second_look import check_preview

APP_ID = 0x44424731
SAVE_WAIT = 5.
PHASES = frozenset({"unknown", "match", "warmup", "between_games", "pause", "unrelated"})
VERDICTS = frozenset({"pending", "keep", "skip"})


def require(ok: bool, message: str) -> None:
    if not ok:
        raise InputError(message)


def player(value) -> str:
    require(isinstance(value, str), "球员名称无效。")
    value = value.strip()
    require(len(value) <= 32 and all(c.isprintable() for c in value) and
            not re.search(r'[\\/:*?"<>|]', value), "姓名限 32 个字符，不能有文件名保留符号。")
    return value


def encode(obj) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _digest(raw: str) -> str:
    return sha256(raw.encode("utf8")).hexdigest()


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class SavePaused(InputError):
    """An uncommitted analysis can be retried without running inference again."""


def _busy(exc):
    code = getattr(exc, "sqlite_errorcode", None)
    return code is not None and code & 255 == sqlite3.SQLITE_BUSY


class Archive:
    """One append-only decision log per immutable analysis. SQLite serializes competing editors."""
    def __init__(self, directory: Path):
        if not directory.is_absolute() or directory.resolve() != directory.absolute():
            raise InputError("开发记录目录无效。")
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "review-v1.sqlite"
        if path.is_symlink() or (path.exists() and (not path.is_file() or path.stat().st_nlink != 1)):
            raise InputError("记录路径被占用。")
        fresh = not path.exists()
        self.db = sqlite3.connect(path, timeout=5)
        try:
            self.db.execute("PRAGMA trusted_schema=OFF")
            if not fresh:
                require(self.db.execute("PRAGMA application_id").fetchone()[0] == APP_ID,
                        "开发记录格式不匹配，原文件未更改。")
            else:
                with self.db:
                    self.db.execute("BEGIN IMMEDIATE")
                    self.db.execute(f"PRAGMA application_id={APP_ID}")
                    self.db.execute("""CREATE TABLE analysis (
                        id TEXT PRIMARY KEY, created TEXT, path TEXT, digest TEXT,
                        start_ms INTEGER, end_ms INTEGER, payload TEXT NOT NULL, checksum TEXT NOT NULL)""")
                    self.db.execute("""CREATE TABLE decisions (
                        session TEXT, rev INTEGER, created TEXT, action TEXT, checksum TEXT,
                        PRIMARY KEY (session,rev))""")
            self.path = path
            target = path.stat()
            self.identity = target.st_dev, target.st_ino
        except Exception:
            self.db.close()
            raise

    def close(self):
        self.db.close()

    def recent(self) -> list[dict]:
        return [dict(session=uid, created=date, file=Path(path).name, start=a, end=z)
                for uid, date, path, a, z in self.db.execute(
                    "SELECT id,created,path,start_ms,end_ms FROM analysis ORDER BY rowid DESC LIMIT 80")]

    def _same_target(self):
        require(self.path.is_file() and self.path.resolve() == self.path, "记录库位置已变化，已停止保存。")
        state = self.path.stat()
        require(state.st_nlink == 1 and (state.st_dev, state.st_ino) == self.identity,
                "记录库已更换，已停止保存。")

    def save(self, video: Video, report: dict, *, uid=None, initial=None, waiting=None) -> str:
        """Write the analysis and any verified preview selection in one transaction.

        A reader can block the last commit even after several hours of analysis.
        Retry only the blocked statement. Never re-insert on an ambiguous outcome.
        """
        video.check()
        self._same_target()
        source = report["source"]
        uid, raw = uid or uuid4().hex, encode(report)
        action = encode(initial) if initial is not None else None
        deadline = monotonic()+SAVE_WAIT
        require(not self.db.in_transaction, "已有记录正在保存。")

        def execute(sql, writing):
            while True:
                try:
                    self.db.execute(sql)
                    return
                except sqlite3.OperationalError as exc:
                    if not _busy(exc) or self.db.in_transaction != writing:
                        raise
                    if (waiting and not waiting()) or monotonic() >= deadline:
                        raise SavePaused("开发记录库正忙，分析结果尚未写入。") from exc
                    video.check()
                    self._same_target()

        timeout, = self.db.execute("PRAGMA busy_timeout").fetchone()
        self.db.execute("PRAGMA busy_timeout=200")
        try:
            execute("BEGIN IMMEDIATE", False)
            self.db.execute("INSERT INTO analysis VALUES(?,?,?,?,?,?,?,?)", (
                uid, _now(), str(video.path), source["revision_sha256"], video.relative_ms(source["analysis_start"]),
                video.relative_ms(source["analysis_end"]), raw, _digest(raw)))
            if action is not None:
                self.db.execute("INSERT INTO decisions VALUES(?,?,?,?,?)", (uid, 1, _now(), action, _digest(action)))
            video.check()
            self._same_target()
            execute("COMMIT", True)
        except BaseException as exc:
            active = self.db.in_transaction
            if active:
                self.db.rollback()
            if isinstance(exc, sqlite3.OperationalError) and active and _busy(exc):
                raise SavePaused("开发记录库正忙，分析结果尚未写入。") from exc
            raise
        finally:
            self.db.execute(f"PRAGMA busy_timeout={timeout}")
        return uid

    def location(self, uid) -> tuple[str, str]:
        require(isinstance(uid, str), "请选择本机开发记录。")
        row = self.db.execute("SELECT path,digest FROM analysis WHERE id=?", (uid,)).fetchone()
        require(bool(row), "没有找到本机开发记录。")
        return row

    def open(self, uid, video: Video, fingerprint: str):
        path, digest = self.location(uid)
        require(video.path == Path(path) and fingerprint == digest, "录像已更换，保留原记录，请重新分析。")
        raw, checksum = self.db.execute("SELECT payload,checksum FROM analysis WHERE id=?", (uid,)).fetchone()
        require(_digest(raw) == checksum, "识别记录校验失败，已停止读取。")
        report = json.loads(raw)
        src = report["source"]
        require(src["revision_sha256"] == digest and src["stream_index"] == video.stream and
                src["time_base"] == [video.base.numerator, video.base.denominator] and
                (src["start_pts"], src["end_pts"], src["width"], src["height"]) ==
                (video.start, video.end, video.width, video.height), "录像时钟或画幅与原记录不一致。")
        log = []
        for rev, payload, stamp in self.db.execute(
                "SELECT rev,action,checksum FROM decisions WHERE session=? ORDER BY rev", (uid,)):
            require(rev == len(log)+1 and _digest(payload) == stamp, "人工记录不完整，已停止读取。")
            log.append(json.loads(payload))
        return Review(uid, video, report, log)

    def check(self, uid, revision):
        current, = self.db.execute("SELECT COUNT(*) FROM decisions WHERE session=?", (uid,)).fetchone()
        require(type(revision) is int and current == revision, "记录已更新，请重新打开后再试。")

    def change(self, review, revision: int, action: dict):
        review.video.check()
        require(type(revision) is int and revision == review.revision, "记录已更新，请重新打开后再试。")
        if isinstance(action, dict) and action.get("type") == "name_group":
            require(not review.legacy_groups, "旧分组缺少出手者复核，请逐球指定或重新分析。")
            require(isinstance(action.get("group"), str) and action["group"] not in review.disputed_groups(),
                    "组内已有不同姓名，请逐球确认。")
        if isinstance(action, dict) and action.get("type") == "name_shots":
            contact_sheet.selection(review, action.get("events"))
        updated = Review(review.uid, review.video, review.report, [*review.log, action])
        raw = encode(action)
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            self.check(review.uid, revision)
            self.db.execute("INSERT INTO decisions VALUES(?,?,?,?,?)",
                            (review.uid, revision+1, _now(), raw, _digest(raw)))
        return updated


@dataclass
class Decision:
    event: dict
    verdict: str = "pending"
    name: str = ""
    corrected: bool = False
    aim: float | None = None
    legacy_group: bool = False
    practice: str = ""


def event_phase(review, event) -> str:
    """A passage cannot bridge a user phase cut, even during export."""
    first, last = passage_span(event)
    at = review.phase(event["pts"])
    if first == last:
        return at
    starts = {first}
    starts.update(t for r in review.intervals for t in (r["start"], r["end"]) if first < t <= last)
    phases = {review.phase(t) for t in starts}
    if "unrelated" in phases:
        return "unrelated"
    return at if len(phases) == 1 else "unknown"


def _without_practice(playlist, marked, spans):
    """Trim once, after constructing both queues. Never demote a neighbouring basket."""
    if not playlist or not marked:
        return playlist
    cues = []
    for cue in playlist["cues"]:
        if cue["id"] in marked:
            continue
        t, a, b = cue["ms"], cue["start"], cue["end"]
        first, last = spans.get(cue["id"], (t, t))
        for start, stop in marked.values():
            if a <= stop < first:
                a = max(a, stop+1, (stop+first)//2)
            if last < start < b:
                b = min(b, max(last+1, (last+start)//2), start)
        # Adjacent or overlapping shots can share a short piece of footage.
        # Keep the real anchor visible, even if a clean cut is impossible.
        if b-a >= 250 and a <= first <= t <= last < b:
            cue = dict(cue, start=a, end=b)
        cues.append(cue)
    return dict(playlist, cues=cues) if cues else None


class Review:
    """Replay decisions against untouched detector evidence. No inferred fact becomes a human action."""
    def __init__(self, uid: str, video: Video, report: dict, log: list):
        self.uid, self.video, self.report, self.log = uid, video, report, log
        self.revision = len(log)
        self.lo, self.hi = report["source"]["analysis_start"], report["source"]["analysis_end"]
        self.hoops = {h["id"]: h for h in report["hoops"]}
        # Reapply explicit historical edits against the original grouping, but
        # don't offer these suggestions to a new user after the split-box fix.
        old = re.fullmatch(r"auto-game-([0-9]{1,2})", report.get("version", ""))
        legacy = bool(old and int(old[1]) < 17)
        self.decisions = {
            e["id"]: Decision(screen_weak_contact(e, video.base),
                              legacy_group=legacy and bool(e["identity"].get("group")))
            for e in report["events"]
        }
        # Same-basket motion and outlet records are part of one physical
        # shot. Preserve each raw record for inspection in the full list.
        self.supports = {uid: master for uid, master in verified_aliases(report["events"]).items()
                         if self.decisions[uid].event["hoop"] == self.decisions[master].event["hoop"]}
        self.legacy_groups = any(d.legacy_group for d in self.decisions.values())
        self.targets: dict[int, set[str]] = {}
        self.intervals: list[dict] = []
        active, reverted = [], []
        for op in log:
            require(isinstance(op, dict) and isinstance(op.get("type"), str), "复核指令无效。")
            if op["type"] == "undo":
                require(bool(active), "没有可撤销的操作。")
                reverted.append(active.pop())
            elif op["type"] == "redo":
                require(bool(reverted), "没有可恢复的操作。")
                active.append(reverted.pop())
            else:
                active.append(op)
                reverted.clear()
        self.can_undo, self.can_redo = bool(active), bool(reverted)
        # Replay in input order, not shot order or alphabetical order. Clearing
        # the last assigned shot must not remap the next player's shortcut.
        roster = {}
        for op in active:
            self._apply(op)
            if op["type"] in {"review", "name_group", "name_shots", "manual"} and op.get("name"):
                label = player(op["name"])
                if label:
                    roster[label] = None
        self.player_keys = list(roster)[:19]

    def decision(self, uid) -> Decision:
        require(isinstance(uid, str) and uid in self.decisions, "请重新选择一个进球。")
        return self.decisions[uid]

    def disputed_groups(self):
        names = defaultdict(set)
        for d in self.decisions.values():
            key = d.event["identity"].get("group")
            if key and d.name:
                names[key].add(d.name)
        return sorted(k for k, players in names.items() if len(players) > 1)

    def nameable(self, group: str, *, replay=False):
        if self.legacy_groups and not replay:
            return []
        return [d for d in self.decisions.values() if d.event["identity"]["group"] == group
                and not d.corrected and not d.name and not d.practice
                and d.verdict != "skip" and self.scope(d) != "side"]

    def _apply(self, op):
        kind = op["type"]
        if kind == "targets":
            epoch, ids = op.get("epoch"), op.get("hoops")
            require(type(epoch) is int and isinstance(ids, list) and
                    any(h["epoch"] == epoch for h in self.hoops.values()) and
                    all(isinstance(h, str) and h in self.hoops and self.hoops[h]["epoch"] == epoch
                        for h in ids), "请选择当前机位中的篮筐。")
            self.targets[epoch] = set(ids)
        elif kind in ("phase", "phases"):
            entries = [op] if kind == "phase" else op.get("intervals")
            require(isinstance(entries, list) and entries, "请先划出一段比赛时间。")
            for item in entries:
                require(isinstance(item, dict) and item.get("type") == "phase", "比赛阶段操作无效。")
                a, z, phase = item.get("start"), item.get("end"), item.get("phase")
                require(type(a) is int and type(z) is int and self.lo <= a < z <= self.hi and
                        isinstance(phase, str) and phase in PHASES, "比赛阶段或起止时间无效。")
                self.intervals.append(dict(start=a, end=z, phase=phase))
        elif kind == "practice":
            changes = op.get("changes")
            require(isinstance(changes, dict) and changes and len(changes) <= len(self.decisions),
                    "请先选择要标记的进球。")
            for uid, tag in changes.items():
                d = self.decision(uid)
                require(isinstance(tag, str) and tag in {"warmup", "between_games", ""},
                        "请选择开赛前、换队或移除练习标记。")
                if tag:
                    require(d.verdict != "skip" and self.scope(d) != "side"
                            and (d.verdict == "keep" or d.event["result"] == "likely")
                            and event_phase(self, d.event) != "unrelated",
                            "只可标记当前的疑似进球或已保留进球。")
                else:
                    require(bool(d.practice), "没有可移除的练习标记。")
                d.practice = tag
        elif kind == "review":
            d = self.decision(op.get("event"))
            require(any(k in op for k in ("verdict", "name", "aim")), "请选择复核操作。")
            if "verdict" in op:
                v = op["verdict"]
                require(isinstance(v, str) and v in VERDICTS, "请选择保留、排除或待确认。")
                if v == "keep":
                    require(d.event["id"] not in self.supports, "这是同一球的辅助记录，请在对应进球上确认。")
                    require(not any(self.decision(c).verdict == "keep" for c in d.event["conflicts"]),
                            "这段球路可能被多个篮筐重复识别，请先核实已保留的记录。")
                d.verdict = v
            if "name" in op:
                d.name, d.corrected = player(op["name"]), True
            if "aim" in op:
                x = op["aim"]
                require(x is None or (type(x) in (int, float) and 0 <= x <= 1), "请在画面中指定出手者。")
                d.aim = x
        elif kind == "name_shots":
            # Admission to the sheet is checked on write. Do not recalculate
            # historical selections from new detector or playback rules.
            name = player(op.get("name"))
            ids = op.get("events")
            require(name and set(op) == {"type", "name", "events"} and isinstance(ids, list)
                    and 1 <= len(ids) <= 256 and all(isinstance(i, str) for i in ids)
                    and len(set(ids)) == len(ids), "请勾选同一位球员的出手并填写姓名。")
            chosen = [self.decision(i) for i in ids]
            require(all(not d.name and not d.corrected and d.aim is None and d.verdict == "pending"
                        for d in chosen), "此操作只填写尚未处理的空白姓名。")
            for d in chosen:
                d.name, d.corrected = name, True
        elif kind == "name_group":
            group = op.get("group")
            name = player(op.get("name"))
            require(bool(name) and isinstance(group, str) and bool(group), "请先选中球员组并输入姓名。")
            dest = self.nameable(group, replay=True)
            ids = op.get("events")
            require(dest and isinstance(ids, list) and all(isinstance(s, str) for s in ids)
                    and sorted(ids) == sorted(d.event["id"] for d in dest),
                    "分组已变化，请重新查看待命名的片段。")
            # Retain the full snapshot check even for a partial naming action.
            # Records saved before partial naming had no explicit selection.
            selected = op.get("selected", ids)
            require(isinstance(selected, list) and selected and all(isinstance(k, str) for k in selected)
                    and len(set(selected)) == len(selected) and set(selected) <= set(ids),
                    "请勾选当前组内需要命名的片段。")
            for d in dest:
                if d.event["id"] in selected:
                    d.name = name
        elif kind == "manual":
            self._manual(op)
        else:
            raise InputError("不支持的复核操作。")

    def _manual(self, op):
        pts, key = op.get("pts"), op.get("hoop")
        require(type(pts) is int and self.lo <= pts < self.hi, "补球时刻超出分析范围。")
        require(isinstance(key, str) and (key in self.hoops or key == "manual"), "请选择篮筐。")
        epoch = sum(c["pts"] <= pts for c in self.report["transitions"])
        require(key == "manual" or self.hoops[key]["epoch"] == epoch, "该时刻属于另一机位。")
        require(not any(d.event["pts"] == pts and (d.event["hoop"] == key or key == "manual")
                        for d in self.decisions.values()), "此帧已有记录，请直接复核。")
        src = self.report["source"]
        uid = physical_event_id(src["source_id"], src, camera_epoch_id=f"c{epoch}",
                                hoop_id=key, cluster_id=f"manual-{pts}")
        box = []
        if key in self.hoops:
            known = [b for p, *b in self.hoops[key]["roi_updates"] if p <= pts]
            if known and pts <= self.hoops[key]["last"] + self.video.ticks(450):
                box = known[-1]
        e = dict(id=uid, pts=pts, ms=self.video.relative_ms(pts), epoch=epoch, hoop=key, box=box,
                 result="manual", reason="manual", channels=[], path=[], conflicts=[], pixels=[],
                 identity=dict(group=None, reason="manual"), shooter=dict(reason="manual", release=None))
        self.decisions[uid] = Decision(e, "keep", player(op.get("name", "")), True)

    def scope(self, d: Decision):
        e = d.event
        if e["hoop"] == "manual":
            return "manual"
        if e["epoch"] not in self.targets:
            return self.report["roles"].get(e["hoop"], "choose")
        return "target" if e["hoop"] in self.targets[e["epoch"]] else "side"

    def phase(self, t: int) -> str:
        return next((r["phase"] for r in reversed(self.intervals) if r["start"] <= t < r["end"]), "unknown")

    def phase_suggestions(self):
        for row in self.report.get("phase_suggestions", []):
            selected = self.targets.get(row["epoch"], set())
            if row["hoop"] not in selected:
                continue
            a, z = row["start"], row["end"]
            if any(self.hoops[key]["start"] < z and self.hoops[key].get(
                    "verified", self.hoops[key]["last"]) >= a for key in selected-{row["hoop"]}):
                continue
            if any(r["start"] < z and r["end"] > a for r in self.intervals):
                continue
            yield dict(row, startMs=self.video.relative_ms(a), endMs=self.video.relative_ms(z))

    def _playback_intervals(self):
        # Preserve the full journal. A later correction can entirely cover
        # an earlier interval, whose obsolete edges must not cut a passage.
        edges = sorted({t for r in self.intervals for t in (r["start"], r["end"])})
        effective = []
        for a, b in zip(edges, edges[1:]):
            phase = self.phase(a)
            if phase == "unknown":
                continue
            if effective and effective[-1]["end"] == a and effective[-1]["phase"] == phase:
                effective[-1]["end"] = b
            else:
                effective.append(dict(start=a, end=b, phase=phase))
        return effective

    def eligible(self, d: Decision) -> bool:
        return bool(not d.practice and d.verdict == "keep" and d.name and self.scope(d) in {"target", "manual"}
                    and event_phase(self, d.event) != "unrelated")

    def view(self) -> dict:
        """Thin desktop projection. No track vectors, private DB keys or inferred denominators."""
        roles = {k: "target" if k in self.targets.get(h["epoch"], set()) else
                 "side" if h["epoch"] in self.targets else self.report["roles"][k] for k, h in self.hoops.items()}
        provisional = side_suggestions(list(self.hoops.values()), roles)
        provisional.update(k for k in self.report.get("side_advice", []) if roles.get(k) == "choose")
        areas = self.report.get("areas", {})
        slots = choices(self.hoops.values(), areas, self.report.get("fixtures", {}))
        hoops = [dict(id=k, epoch=h["epoch"], pts=h["evidence_pts"], ms=self.video.relative_ms(h["evidence_pts"]),
                      sideAdvice=k in provisional, fixture=slots[k], area=k in areas,
                      activeWindows=h.get("role_evidence", {}).get("active_windows", 0),
                      supportCount=len(h.get("supports", [])),
                      box=h["box"], search=h["search"], samples=h["samples"], role=roles[k],
                      start=self.video.relative_ms(h["start"]), last=self.video.relative_ms(h["last"]))
                 for k, h in self.hoops.items()]
        rows = []
        rapid = {pair[k] for pair in self.report.get("rapid", []) for k in ("first", "second")}
        ordered = sorted(self.decisions.values(), key=lambda d: (d.event["pts"], d.event["id"]))
        names = Counter(d.name for d in ordered if d.name)
        for d in ordered:
            e = d.event
            shot, identity = e["shooter"], e["identity"]
            if d.legacy_group:
                shot = {"reason": "insufficient_event"}
                identity = {"group": None, "reason": "unchecked_group"}
            release = shot.get("release")
            result, reason = e["result"], e["reason"]
            if e.get("projection") and (self.scope(d) == "side" or
                    any(self.decision(c).verdict == "keep" for c in e["conflicts"])):
                # The immutable detection stays in the archive. Honour a
                # different human choice until the edit is undone.
                shot, release = {"reason": "insufficient_event"}, None
                result, reason = "review", "competing_hoop"
            contact = shot.get("review_pts")
            if (release or type(contact) is not int or not self.lo <= contact < self.hi or
                    not -2540 <= (contact-e["pts"])*self.video.base*1000 <= 215):
                contact = None
            rows.append(dict(id=e["id"], pts=e["pts"], ms=e["ms"], epoch=e["epoch"], hoop=e["hoop"],
                             box=e["box"], result=result, reason=reason, scope=self.scope(d),
                             phase=event_phase(self, e), rapid=e["id"] in rapid,
                             channels=e["channels"], conflicts=e["conflicts"],
                             pathCount=len(e["path"]), pixel=[p["direction"] for p in e.get("pixels", [])],
                             shooter=shot["reason"], group=identity.get("group"), identity=identity["reason"],
                             printConflict=bool(shot.get("print_conflict")),
                             reviewPts=contact,
                             release=None if not release else dict(pts=release["pts"], box=release["box"],
                                ms=self.video.relative_ms(release["pts"]), held=len(release["coupled"])),
                             verdict=d.verdict, name=d.name, corrected=d.corrected, aim=d.aim,
                             exportable=self.eligible(d)))
            if e["id"] in self.supports:
                rows[-1]["evidenceFor"] = self.supports[e["id"]]
            if d.practice:
                rows[-1]["practice"] = d.practice
            roll = e.get("net_weave", {}).get("roll")
            if (result == "likely" and roll and roll["descent"] == e["pts"]
                    and self.lo <= roll["turns"][0] < e["pts"]):
                rows[-1]["firstRimMs"] = self.video.relative_ms(roll["turns"][0])
            if (result == "likely" and not e["conflicts"] and not release and contact is None
                    and not identity.get("group") and "ball_replay" in shot):
                cue = ball_replay.display(shot["ball_replay"], self.video, self.lo, e["pts"])
                if cue:
                    rows[-1]["ballReplay"] = cue
        sampled = [r for r in self.report["coverage"] if r["state"] == "sampled"]
        total = self.hi-self.lo
        # A partially observed long game must never round up to complete.
        observed = 1000*sum(r["end"]-r["start"] for r in sampled)//total/10
        targeted = 1000*sum(r["end"]-r["start"] for r in sampled if
                            self.targets.get(r["epoch"], set()).intersection(r["hoops"]))//total/10
        disputed = [] if self.legacy_groups else self.disputed_groups()
        intervals = self._playback_intervals()
        edges = {self.lo, self.hi}
        edges.update(t for item in intervals for t in (item["start"], item["end"]))
        edges.update(item["pts"] for item in self.report["transitions"] if self.lo < item["pts"] < self.hi)
        spans = {d.event["id"]: playback_span(self.video, d.event) for d in ordered
                 if d.event.get("net_fold") or d.event.get("net_weave") or d.event.get("passage")}
        aliases = verified_aliases(self.report["events"])
        # A manually chosen projection vetoes its automatic counterpart by
        # ID, independently of the padding of the two playback intervals.
        skipped = [d.event["pts"] for d in ordered if d.verdict == "skip" and d.event["id"] not in aliases]
        skipped.extend(self.decisions[main].event["pts"] for alias, main in aliases.items()
                       if self.decisions[alias].verdict == "keep")
        baskets = basket_preview(self.video, self.report, self.targets, intervals=intervals,
                                 skipped=skipped)
        checks = check_preview(self.video, self.report, self.targets, rows, intervals, baskets)
        marked = {d.event["id"]: playback_span(self.video, d.event) for d in ordered if d.practice}
        baskets = _without_practice(baskets, marked, spans)
        checks = _without_practice(checks, marked, spans)
        companions = motion_companions(rows, {d.event["id"]: d.event for d in ordered}, baskets, self.video.base)
        ranges = player_ranges(rows, [self.video.relative_ms(t) for t in edges], set(disputed),
                               self.legacy_groups, spans=spans, companions=companions)
        kit_sets = self.report.get("kit_comparisons") or ()
        kit_views = {k: contact_sheet.kit_view(self.video, self.decisions[k].event)
                     for cluster in kit_sets for k in cluster if k in self.decisions}
        return dict(session=self.uid, revision=self.revision, canUndo=self.can_undo, canRedo=self.can_redo,
                    file=self.video.path.name, path=str(self.video.path), width=self.video.width,
                    height=self.video.height, start=self.video.relative_ms(self.lo), end=self.video.relative_ms(self.hi),
                    startPts=self.lo, endPts=self.hi, square=self.video.square, seconds=self.report["seconds"],
                    sourceId=playback_id(self.video),
                    sourceSize=self.video.stamp[2], sourceModified=self.video.stamp[3]//1_000_000,
                    detector=dict(self.report["detector"]),
                    playerModel=bool(self.report["detector"].get("person_sha256")), hoops=hoops, events=rows,
                    transitions=len(self.report["transitions"]), names=sorted(names), playerKeys=self.player_keys,
                    legacyGroups=self.legacy_groups,
                    disputedGroups=disputed, reelRanges=ranges, basketPreview=baskets,
                    checkPreview=checks, rotationHints=self.report.get("rotations", []),
                    playerCards=contact_sheet.cards(rows, baskets, set(disputed), self.legacy_groups,
                                                   prefixes=self.report.get("basket_prefixes"),
                                                   neighbors=self.report.get("shot_neighbors"),
                                                   kit_sets=kit_sets, kit_views=kit_views,
                                                   spans=spans, companions=companions),
                    phaseSuggestions=sorted(self.phase_suggestions(), key=lambda v: v["start"]),
                    intervals=[dict(**interval, startMs=self.video.relative_ms(interval["start"]),
                                    endMs=self.video.relative_ms(interval["end"])) for interval in self.intervals],
                    coverage=observed, targetCoverage=targeted if any(self.targets.values()) else None,
                    confirmed=sum(d.verdict == "keep" for d in ordered),
                    matchGoals=sum(not d.practice and d.verdict == "keep" and event_phase(self, d.event) == "match"
                                   and self.scope(d) in {"target", "manual"} for d in ordered),
                    exportable=sum(self.eligible(d) for d in ordered))
