"""One reviewed plan drives playback ranges, portrait framing, file membership and export."""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
from itertools import groupby
from math import floor
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from uuid import uuid4

from ..adapters.analysis import PipelineCancelled
from ..adapters.export import export_goal_clips, merge_overlapping_candidates, safe_file_stem
from ..adapters.export_settings import ExportSettings
from ..adapters.hdr import HDR_TRANSFERS
from ..adapters.shooter_framing import SAMPLE_FPS, profile_path, subject_centers
from ..media_tools import resolve_media_tool
from . import clip_clock
from .media import InputError, Tools, Video, local_path
from .rebound_view import contain_rebound
from .reel import passage_span, playback_span
from .review import Decision, Review, encode, event_phase, require
from .runup import contain_runup
from .vision import Box


def portrait(r: Review, d: Decision, start: int, end: int) -> dict:
    v, e = r.video, d.event
    release = None if d.legacy_group else e["shooter"].get("release")
    rim = Box(*e["box"]).x if e["box"] else None
    require(d.aim is not None or release is not None, "有片段缺少出手位置，请在出手画面点选人物，或改用原画幅。")
    position = d.aim*v.width if d.aim is not None else Box(*release["box"]).x
    arrival = e["ms"]
    departure = v.relative_ms(release["pts"]) if release else arrival-1100
    count = len(range(start, end, 1000//SAMPLE_FPS))
    goal = min(count-1, max(0, round((arrival-start)*SAMPLE_FPS/1000)))
    first = min(goal, max(0, round((departure-start)*SAMPLE_FPS/1000)))
    base = [position if j < first else rim if rim is not None else position for j in range(count)]
    centers = subject_centers(base, v.width, v.height, goal, (first, [], position), rim_x=rim)
    return dict(width=v.width, height=v.height, start_ms=start, end_ms=end, event_ms=arrival, centers=centers)


def _cuts(r: Review, matches_only: bool):
    """Respect later edits within an earlier user interval, and all camera boundaries."""
    edges = {r.lo, r.hi}
    edges.update(t for row in r.intervals for t in (row["start"], row["end"]))
    edges.update(c["pts"] for c in r.report["transitions"] if r.lo < c["pts"] < r.hi)
    edges = sorted(edges)
    blocked = [(a, b) for a, b in zip(edges, edges[1:])
               if (r.phase(a) != "match" if matches_only else r.phase(a) == "unrelated")]
    return blocked + [(c["pts"], c["pts"]) for c in r.report["transitions"]]


def _montage(items):
    """Compute each media union once. Preserve every anchor even for nested ranges."""
    # A shared rounded endpoint must not merge two different camera epochs.
    groups = [clip for _, rows in groupby(items, lambda item: item["source_from_pts"])
              for clip in merge_overlapping_candidates(list(rows))]
    offset = 0
    for clip in groups:
        anchors = []
        while offset < len(items) and items[offset]["event_time_ms"] < clip["review_end_ms"]:
            it = items[offset]
            require(clip["review_start_ms"] <= it["event_time_ms"], "剪辑区间缺少进球，请核对所选片段。")
            anchors.append(dict(id=it["id"], pts=it["pts"], ms=it["event_time_ms"], phase=it["phase"]))
            offset += 1
        require(anchors, "剪辑区间内没有进球。")
        clip["anchors"] = anchors
        if len({e["phase"] for e in anchors}) > 1:
            clip["phase"] = "mixed"
    require(offset == len(items), "剪辑区间缺少进球，请核对所选片段。")
    return groups


def plan(r: Review, *, vertical=False, matches_only=False) -> list[dict]:
    """Never coalesce the physical anchors. Prevent a second player's play entering the cut."""
    require(type(vertical) is bool and type(matches_only) is bool, "请先选择集锦格式。")
    require(r.video.stream == 0 and r.video.start == 0,
            "此录像需要额外的音画时间校准，已保留复核结果。")
    chosen = [d for d in r.decisions.values() if r.eligible(d)
              and (not matches_only or event_phase(r, d.event) == "match")]
    guards = [d for d in r.decisions.values() if d.verdict == "keep" or getattr(d, "practice", "") or
              (d.verdict != "skip" and r.scope(d) != "side" and d.event["result"] != "outside"
               and (d.event["path"] or d.event["reason"] in {"central_motion", "net_fold"}))]
    cuts = _cuts(r, matches_only)
    chosen_ids = {d.event["id"] for d in chosen}
    grouped = defaultdict(list)
    for d in sorted(chosen, key=lambda x: x.event["pts"]):
        e, tag = d.event, d.name
        ms = e["ms"]
        first, last = playback_span(r.video, e)
        lower, upper = r.lo, r.hi
        for start, end in cuts:
            if end <= e["pts"]:
                lower = max(lower, end)
            elif start > e["pts"]:
                upper = min(upper, start)
        # Floor the exclusive stop so it can never admit the next scene.
        # Also carry the precise lower bound for media with sub-ms spacing.
        lo = max(floor(lower*r.video.base*1000), ms-3500)
        hi = min(floor(upper*r.video.base*1000), ms+1400)
        for other in guards:
            if other is d or (other.name == tag and other.event["id"] in chosen_ids):
                continue
            # A user boundary can split a different player's shot. Guard its
            # visible tail or first contact even when its anchor is outside.
            left, right = passage_span(other.event)
            if right < lower or left >= upper:
                continue
            t = other.event["ms"]
            if abs(t-ms) < 160:
                raise InputError("两个不同归属的进球时刻过近，请复核重复记录后再导出。")
            start, stop = playback_span(r.video, other.event)
            if t < ms:
                lo = max(lo, stop+1, (stop+first)//2)
            else:
                hi = min(hi, max(last+1, (last+start)//2), start)
        require(lo <= first <= ms <= last < hi and hi-lo >= 250,
                "片段过短或相邻进球重叠，请扩大分析范围或核对相邻进球。")
        item = dict(id=e["id"], player_name=tag, player_id=sha256(tag.encode()).hexdigest(),
                    source_path=str(r.video.path), source_from_pts=lower, width=r.video.width, height=r.video.height,
                    event_time_ms=ms, review_start_ms=lo, review_end_ms=hi, pts=e["pts"],
                    has_audio=r.video.has_audio, tonemap=r.video.transfer in HDR_TRANSFERS,
                    phase=event_phase(r, e))
        if vertical:
            item["portrait_profiles"] = [portrait(r, d, lo, hi)]
        grouped[tag].append(item)
    groups = [dict(player=tag, items=_montage(items)) for tag, items in grouped.items()]
    if vertical:
        for group in groups:
            for item in group["items"]:
                contain_rebound(r, item)
                contain_runup(r, item)
    return groups


def summary(plans):
    return [dict(player=p["player"], clips=[
        dict(id=item["id"], pts=item["pts"], start=item["review_start_ms"], end=item["review_end_ms"],
             phase=item["phase"], events=item["anchors"],
             centers=profile_path(item) if item.get("portrait_profiles") else None)
        for item in p["items"]]) for p in plans]


def render(r: Review, tools: Tools, destination: Path, *, vertical=False, matches_only=False,
           progress=lambda stage, f: None, cancelled=lambda: False, check_revision=lambda: None):
    groups = plan(r, vertical=vertical, matches_only=matches_only)
    require(bool(groups), "请确认目标篮筐，并给要保留的进球指定球员。")
    require(all(Path(resolve_media_tool(name)).resolve() == getattr(tools, name)
                for name in ("ffmpeg", "ffprobe")), "导出工具与预览工具不一致。")
    destination = local_path(destination)
    require(destination.is_dir(), "请选择本机导出文件夹。")
    estimate_ms = sum(item["review_end_ms"]-item["review_start_ms"] for g in groups for item in g["items"])
    require(shutil.disk_usage(destination).free > (256 << 20)+estimate_ms*3200, "导出位置空间不足。")
    check_revision()
    r.video.check()
    # Exclusive job directory. We never replace the original or a previous render.
    folder = destination / ("DaguaBC-"+uuid4().hex[:12])
    folder.mkdir(exist_ok=False)
    settings = ExportSettings(remove_overlap=False, max_height=0 if vertical else 1080)
    manifest = dict(session=r.uid, revision=r.revision, source=r.report["source"]["revision_sha256"],
                    time_base=r.report["source"]["time_base"], vertical=vertical, matches_only=matches_only,
                    players=summary(groups))
    files = []
    # Validate all players before any MP4 appears as a finished result.
    with TemporaryDirectory(dir=folder, prefix="check-") as pending:
        for i, group in enumerate(groups):
            check_revision()
            r.video.check()
            output = folder / f"{i+1:02d}-{safe_file_stem(group['player']) or 'player'}.mp4"
            staged = Path(pending) / output.name
            def step(stage, fraction):
                progress("export", (i+fraction)/len(groups))
            cuts = clip_clock.cuts(tools, r.video, group["items"], cancelled)
            with TemporaryDirectory(dir=folder, prefix="encode-") as scratch:
                result = export_goal_clips(group["items"], Path(scratch), "merge", output_path=staged,
                                           progress_callback=step, cancel_check=cancelled, settings=settings,
                                           continuous_audio=r.video.has_audio, source_cuts=cuts,
                                           framing="portrait_shooter_trial" if vertical else "original")
            require(result["files"] == [str(staged)] and staged.is_file(), "导出文件不完整。")
            stream = Video.open(staged, tools)
            clip_clock.verify(tools, stream, cuts)
            require(stream.has_audio == r.video.has_audio and
                    (not vertical or stream.width*16 == stream.height*9) and
                    abs(stream.relative_ms(stream.end) - result["duration_ms"]) <= 100,
                    "导出结果的画幅、时长或音轨校验失败。")
            manifest["players"][i].update(file=output.name, duration=stream.relative_ms(stream.end),
                                          timeline=[cut.record() for cut in cuts])
            files.append(str(output))
        r.video.check()
        check_revision()
        if cancelled():
            raise PipelineCancelled
        for name in files:
            require(not Path(name).exists(), "导出位置已有同名文件。")
            (Path(pending) / Path(name).name).rename(name)
    with (folder/"review.json").open("x", encoding="utf8") as stream:
        stream.write(encode(manifest))
    progress("export", 1.)
    return dict(folder=str(folder), files=files, players=manifest["players"])
