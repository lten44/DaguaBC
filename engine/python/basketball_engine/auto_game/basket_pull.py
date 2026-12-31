"""A second optical test for isolated, still-unresolved net motion.

Measure in source pixels. No inferred display aspect, jersey or player contact
is used to supply a missing ball. Failure leaves the original review intact.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right

import numpy as np

from . import occlusion
from .media import frames
from .vision import Box


def _white(a):
    # Neutral bright strands, excluding the painted rim and backboard.
    return (a.min(2) > 103) & (np.ptp(a, 2) < 46)


def measure(series, center, width, anchor, base):
    """Require a moving shadow, correct depth order, net bunching and release."""
    if not series or width < 44:
        return None
    stamps = list(series)
    if (float((stamps[0]-anchor)*base) > -.72 or float((stamps[-1]-anchor)*base) < .60
            or any(not 0 < (b-a)*base <= .04 for a, b in zip(stamps, stamps[1:]))):
        return None
    offsets = {t: round(float((t-anchor)*base)*1000) for t in stamps}
    refs = []
    spans = []
    for lo, hi in [(-740, -550), (-550, -360)]:
        group = [p for p in stamps if lo <= offsets[p] < hi]
        if len(group) < 4:
            return None
        spans.append([group[0], group[-1]])
        refs.append(np.median([series[p] for p in group], axis=0).astype(np.uint8))
    planes = [occlusion.projection(ref, center, width) for ref in refs]
    if not all(planes) or abs(planes[0].lip-planes[1].lip) > 1:
        return None
    x, _ = center
    plane = planes[0]
    dx, dy = (plane.cols-x)/width, (plane.rows-plane.lip)/width
    above = (abs(dx) < .34) & (dy > -.31) & (dy < -.06)
    throat = (abs(dx) < .28) & (dy > .14) & (dy < .57)
    hem = (abs(dx) < .29) & (dy > .71) & (dy < .91)
    flank = (abs(dx) > .53) & (abs(dx) < .78) & (abs(dy) < .34)
    if not all(m.any() for m in (above, throat, hem, flank)):
        return None
    ref = refs[0].astype(np.float32)
    strands = _white(ref)
    white_hem = hem & strands
    if white_hem.sum() < .015*width*width or not .08 < strands[throat].mean() < .7:
        return None
    if np.abs(ref-refs[1])[flank].mean() > 12:
        return None
    # Use the same lip and contiguous columns in two independent backgrounds.
    iron = []
    for t, img in series.items():
        if -360 <= offsets[t] <= 220:
            pair = [occlusion._columns(img, r, p, center, width) for r, p in zip(refs, planes)]
            if all(pair) and len(set(pair[0]["columns"]) & set(pair[1]["columns"])) >= .15*width:
                iron.append(t)
    if not iron or (iron[-1]-iron[0])*base > .12 or any(
            (b-a)*base > .04 for a, b in zip(iron, iron[1:])):
        return None
    contact = iron[0]
    approach, inside, gather, pull, recovery = [], [], [], [], []
    for t, img in series.items():
        dt = float((t-contact)*base)
        if not -.16 <= dt <= .90:
            continue
        a = img.astype(np.float32)
        diff = np.abs(ref-a).mean(2)
        if dt <= .35 and np.mean(diff[flank] > 35) > .33:
            return None
        if dt <= 0:
            shadow = (ref[:, :, 1]-a[:, :, 1] > 44) & (a[:, :, 2]-a[:, :, 0] > -8) & (a.mean(2) < 125)
            approach.append((float(shadow[above].mean()), t))
        if dt < 0:
            continue
        if dt <= .17:
            dark = (a[:, :, 1] < 98) & (diff > 23)
            inside.append((float(dark[throat].mean()), t))
        if .04 <= dt <= .38:
            lit = _white(a)
            gain = float(lit[throat].mean()-strands[throat].mean())
            if gain >= .18:
                gather.append((gain, t))
            loss = float((a.mean(2)[white_hem] < 91).mean())
            shift = float(diff[hem].mean())
            if shift >= 48 and loss >= .60 and lit[hem].mean() < .45*strands[hem].mean():
                pull.append((shift, t, loss))
        if dt >= .36:
            recovery.append((float(diff[hem].mean()), t))
    if not (approach and inside and gather and len(pull) >= 3 and recovery):
        return None
    shade, before = max(approach)
    dark, during = max(inside)
    gain, lifted = max(gather)
    move, peak, loss = max(pull)
    quiet, end = min(recovery)
    # A single clean rail exposure can occur on fast entries. It then
    # needs a longer, uninterrupted response of the net. Never splice
    # separate swings or borrow a net reaction that preceded entry.
    first, last = pull[0][1], pull[-1][1]
    if (first <= during or gather[0][1] < during
            or (last-first)*base < (.08 if len(iron) == 1 else .04)
            or stamps.index(last)-stamps.index(first)+1 != len(pull)):
        return None
    if (shade < .18 or dark < .12 or before >= during or during >= peak
            or abs(peak-lifted)*base > .16 or quiet > .48*move or (end-peak)*base < .06):
        return None
    return dict(background=spans, lip=plane.lip, iron=iron, shade=[before, round(shade, 3)],
                inside=[during, round(dark, 3)], lift=[lifted, round(gain, 3)],
                pull=[peak, round(move, 2), round(loss, 3)], recovery=[end, round(quiet, 2)])


def _eligible(e):
    if (e["result"] != "review" or e.get("projection") or e.get("conflicts")
            or e.get("front_of_rim") or e.get("launch_probe")
            or any(p["direction"] not in {"unknown", "center"} for p in e.get("pixels", ()))):
        return False
    if e["reason"] in {"central_motion", "motion_only"}:
        return not e["path"]
    if e["reason"] == "net_unlinked":
        return bool(e.get("passage", {}).get("exit")) and e["channels"] == ["passage"]
    if e["reason"] == "no_exit":
        return bool(e["path"]) and e.get("cross_x") is not None and abs(e["cross_x"]) < .24
    return False


def _window(event, video, info, report):
    t = event["pts"]
    lo, hi = t-video.ticks(760), t+video.ticks(660)
    if (not info["competition_ready"] or info.get("conflicts") or info.get("rim_checks")
            or lo < report["source"]["analysis_start"] or hi > report["source"]["analysis_end"]
            or any(lo <= cut["pts"] < hi for cut in report["transitions"])
            or any(a < hi and lo < b for a, b, *_ in report.get("motion_intervals") or ())):
        return None
    cursor = lo
    for row in report["coverage"]:
        if row["start"] >= hi or row["end"] <= lo:
            continue
        if (row["start"] > cursor or row["state"] != "sampled"
                or event["hoop"] not in row["hoops"]):
            return None
        cursor = max(cursor, row["end"])
    if cursor < hi:
        return None
    x, y, w = Box(*event["box"]).rim(video.width, video.height)
    # Keep source pixels intact. Bound memory independently of resolution.
    if not 44 <= w <= 144:
        return None
    a, b = int(x-w*.93)//2*2, int(y-w*.92)//2*2
    side = int(w*2.16)//2*2
    if a < 0 or b < 0 or a+side > video.width or b+side > video.height:
        return None
    return lo, hi, (a, b, side, side), (x-a, y-b), w


def _probe(tools, video, event, window, check):
    lo, hi, crop, center, w = window
    series = {}
    for f in frames(tools, video, lo, hi, crop=crop, width=crop[2]):
        if len(series) % 24 == 0:
            check()
        if len(series) >= 180 or f.pts in series:
            return None
        series[f.pts] = f.image
    proof = measure(series, center, w, event["pts"], video.base)
    if proof:
        proof["crop"] = list(crop)
        proof["center"] = list(center)
        proof["width"] = w
    return proof


def recover(events, maps, report, video, tools, check):
    """Only one cue per physical pull. Keep the original IDs and all raw tracks."""
    times = [e["pts"] for e in events]
    margin = video.ticks(700)
    evidence = {}
    for e in events:
        if not _eligible(e):
            continue
        t = e["pts"]
        nearby = events[bisect_left(times, t-margin):bisect_right(times, t+margin)]
        if any(p["hoop"] != e["hoop"] or p["epoch"] != e["epoch"] or p["conflicts"]
               or p.get("projection") or p["result"] != "review"
               or not (_eligible(p) or (p["reason"] == "no_crossing" and not p["path"]))
               for p in nearby):
            continue
        area = _window(e, video, maps[e["hoop"]], report)
        if area:
            proof = _probe(tools, video, e, area, check)
            if proof:
                evidence[e["id"]] = (proof, [p for p in nearby if _eligible(p)])
    for e in events:
        if e["id"] not in evidence:
            continue
        proof, peers = evidence[e["id"]]
        if len(peers) > 2 or sum(bool(p["path"]) for p in peers) > 1:
            continue
        # Never merge by time alone. Require the same measured rail occlusion
        # and lower-net peak, also when the trigger was motion alone.
        if any(p["id"] not in evidence or evidence[p["id"]][1] != peers
               or not set(evidence[p["id"]][0]["iron"]).intersection(proof["iron"])
               or abs(evidence[p["id"]][0]["pull"][0]-proof["pull"][0])*video.base > .06
               for p in peers):
            continue
        contact = min(evidence[p["id"]][0]["iron"][0] for p in peers)
        best = min(peers, key=lambda p: (not p["path"], abs(p["pts"]-contact), p["id"]))
        if e is best:
            e["basket_pull"] = dict(proof, previous=e["reason"], support=[p["id"] for p in peers])
            e.update(reason="rim_net_pull", result="likely")
