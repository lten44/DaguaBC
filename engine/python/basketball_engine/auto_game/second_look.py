"""Short, read-only review of promising events not in the main basket reel.

Keep the detector, action journal, player cards and export plan independent.
An uncertain hoop or a moving net is a reason to look, never a made basket.
"""
from __future__ import annotations

from bisect import bisect_right

from .reel import playback_id


def _reason(event, *, preferred, lost):
    if event.get("projection"):
        return None
    if event["result"] == "likely":
        # Strong event on a hoop the automatic view didn't select. Never
        # silently promote the hoop, or put it in the primary playlist.
        return "other_hoop" if not preferred else None
    if event["result"] != "review":
        return None
    if lost and event.get("seeds"):
        return "relock"
    if event.get("clear_net"):
        return None
    if not preferred:
        return None
    why = event["reason"]
    if why in {"no_crossing", "front_of_rim", "pixel_conflict", "unverified_interval"}:
        return None
    if why in {"motion_only", "central_motion", "net_unlinked", "no_exit", "net_disagreement"}:
        return "net"
    directions = {p["direction"] for p in event.get("pixels", ())}
    x = event.get("cross_x")
    if "center" in directions:
        return "center"
    if x is None:
        return None
    # Coordinates are in rim widths. Keep competing tracks separate, even
    # when the player only needs to watch the overlap once.
    if why in {"competing_hoop", "competing_ball", "gap_or_reversal"} and abs(x) <= .35:
        return "crossing"
    if (why == "edge_or_side" and abs(x) <= .2 and "motion" in event["channels"]
            and not directions.intersection({"edge", "side"})):
        return "crossing"
    if why == "edge_or_side" and event.get("edge_net_review") and not lost:
        return "net"
    return None


def check_preview(video, report, targets, rows, intervals, primary):
    """Build only the extra cues, from original PTS and the current review."""
    if not targets and report.get("selection_unresolved"):
        return None
    lo, hi = report["source"]["analysis_start"], report["source"]["analysis_end"]
    edges = {lo, hi}
    edges.update(c["pts"] for c in report["transitions"] if lo < c["pts"] < hi)
    edges.update(t for r in intervals for t in (r["start"], r["end"]))
    blocked = [(a, b) for a, b, *_ in report.get("motion_intervals", ())]
    blocked.extend((r["start"], r["end"]) for r in report["coverage"] if r["state"] == "unassessed")
    pad = video.ticks(250)
    reviewed = {row["id"] for row in rows if row["verdict"] != "pending"}
    visible = {c["id"] for c in (primary or {}).get("cues", ())}
    by_id = {row["id"]: row for row in rows}
    # Explicit choices apply globally, including an empty set for an epoch.
    prefixes = {} if targets else report.get("basket_prefixes", {})
    for row in rows:
        if (row["id"] in reviewed or row["id"] in visible
                or targets and row["hoop"] not in targets.get(row["epoch"], ())):
            blocked.append((row["pts"]-pad, row["pts"]+pad))

    barriers = []
    for a, b in sorted(blocked):
        if a >= hi or b <= lo or b <= a:
            continue
        if barriers and a <= barriers[-1][1]:
            barriers[-1] = barriers[-1][0], max(b, barriers[-1][1])
        else:
            barriers.append((a, b))
    starts = [a for a, _ in barriers]
    edges.update(t for span in barriers for t in span if lo < t < hi)
    edges = sorted(edges)
    cues = []
    for e in report["events"]:
        row = by_id[e["id"]]
        t, key = e["pts"], e["hoop"]
        if (not lo <= t < hi or e["id"] in reviewed or e["id"] in visible
                or row.get("evidenceFor")
                or row["phase"] not in {"unknown", "match"} or row["scope"] == "side"
                or reviewed.intersection(e["conflicts"])):
            continue
        if targets and key not in targets.get(e["epoch"], ()):
            continue
        part = prefixes.get(key)
        preferred = row["scope"] in {"target", "suggested"} or (
            part and part["start"] <= t < part["end"])
        why = _reason(e, preferred=preferred, lost=part and part["end"] <= t < part["resume"])
        if not why:
            continue
        i = bisect_right(starts, t)
        if i and t < barriers[i-1][1]:
            continue
        j = bisect_right(edges, t)
        # A lock loss may leave only the approach, well before a rolling
        # ball finally exits the net. Show the original aftermath as well.
        tail = 1800 if why == "relock" else 1200
        start = video.relative_ms(max(edges[j-1], t-video.ticks(1000)))
        end = video.relative_ms(min(edges[j], t+video.ticks(tail)))
        ms = video.relative_ms(t)
        if start <= ms < end and end-start >= 250:
            cues.append(dict(id=e["id"], pts=t, ms=ms, hoop=key, start=start, end=end, why=why))
    if not cues:
        return None
    cues.sort(key=lambda c: (c["pts"], c["id"]))
    return dict(kind="checks", scope="target" if targets else "suggested", cues=cues,
                timeBase=[video.base.numerator, video.base.denominator], origin=video.start,
                size=video.stamp[2], modified=video.stamp[3]//1_000_000, sourceId=playback_id(video))
