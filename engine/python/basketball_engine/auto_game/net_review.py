"""Second look at a single unresolved passage. Only run before user review."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from copy import deepcopy
from math import hypot
from statistics import median

from p3.event_ledger import physical_event_id

from . import net_fold, net_glass, net_weave
from .media import frames
from .vision import Box


def _project(event, hoop, video):
    updates = hoop["roi_updates"]
    points = {}
    for t, x, y, d, _ in event["path"]:
        i = bisect_right(updates, t, key=lambda row: row[0])-1
        if i < 0 or t in points:
            return {}
        cx, cy, w = Box(*updates[i][1:]).rim(video.width, video.height)
        points[t] = (cx+x*w, cy+y*w, d*w)
    return points


def _alias(e, other, h, side, video):
    """A one-frame partial rim box must project *the same* measured disk."""
    if (not video.square or h["samples"] < 7 or side["samples"] != 1 or side["competition_ready"]
            or side["median_conf"] >= .45 or h["manual"] or side["manual"] or side["conflicts"]
            or e["conflicts"] != [other["id"]] or other["conflicts"] != [e["id"]]
            or other["reason"] != "competing_hoop" or other["result"] != "review"
            or other["epoch"] != e["epoch"] or other["hoop"] == e["hoop"]
            or abs(e["pts"]-other["pts"])*video.base > .09 or not other["path"]
            or any(p["direction"] in {"multiple", "side"} for p in other.get("pixels", ()))):
        return None
    big, small = Box(*e["box"]), Box(*other["box"])
    if (not .38 < small.w/big.w < .77 or big.distance(small) > .41*big.w
            or median(p[3] for p in other["path"]) < .76):
        return None
    a, b = _project(e, h, video), _project(other, side, video)
    shared = sorted(a.keys() & b.keys())
    if (len(shared) < max(7, .80*max(len(a), len(b))) or (shared[-1]-shared[0])*video.base < .20
            or not shared[0] < e["pts"] < shared[-1]
            or any((v-u)*video.base > .085 for u, v in zip(shared, shared[1:]))):
        return None
    offsets = []
    for u in shared:
        x, y, size = a[u]
        i, j, diameter = b[u]
        gap = hypot(x-i, y-j)
        if gap > .20*size or abs(diameter-size) > .18*size:
            return None
        offsets.append([u, round(gap, 2), round(size, 2), round(diameter, 2)])
    if median(p[1] for p in offsets) > .065*big.w:
        return None
    return dict(alias=other["id"], shared=offsets)


def _window(e, h, report, video, alias=False, *, tail=None, clipped=False, final_sample=None,
            local_start=None):
    t = e["pts"]
    lo, hi = t-video.ticks(850), t+video.ticks(970)
    if clipped:
        hi = min(hi, report["source"]["analysis_end"])
    if final_sample is not None:
        # Include precisely the frame at the leading edge, never a later PTS.
        hi = final_sample + 1
    if (not h["competition_ready"] or (h.get("conflicts") and local_start is None)
            or h.get("rim_checks")
            or lo < report["source"]["analysis_start"] or hi > report["source"]["analysis_end"]
            or any(lo <= c["pts"] < hi for c in report["transitions"])
            or any(a < hi and b > lo and not (a == final_sample and reason == ["weak_background"])
                   for a, b, *reason in report.get("motion_intervals") or ())):
        return None
    cursor = lo
    for row in report["coverage"]:
        if row["start"] >= hi or row["end"] <= lo:
            continue
        # A momentary duplicate detection may interrupt the *later* hoop
        # lock. Still require assessed frames and an independent pixel exit.
        if row["start"] > cursor or row.get("epoch", e["epoch"]) != e["epoch"]:
            return None
        if tail is not None and row["start"] >= tail:
            if row["state"] not in {"sampled", "no_lock"}:
                return None
        elif (row["state"] != "sampled"
              or ((local_start is None or row["end"] > local_start) and
                  (not alias or row["start"] <= t) and e["hoop"] not in row["hoops"])):
            return None
        cursor = max(cursor, row["end"])
    x, y, w = Box(*e["box"]).rim(video.width, video.height)
    if cursor < hi or not 44 <= w <= 144:
        return None
    left, top = int(x-1.48*w)//2*2, int(y-w)//2*2
    size = int(2.96*w)//2*2
    if left < 0 or top < 0 or left+size > video.width or top+size > video.height:
        return None
    return lo, hi, (left, top, size, size), (x-left, y-top, w)


def _read(tools, video, window, check):
    lo, hi, crop, _ = window
    series = {}
    for f in frames(tools, video, lo, hi, width=crop[2], crop=crop):
        if len(series) % 20 == 0:
            check()
        if f.pts in series or len(series) >= 180:
            return {}
        series[f.pts] = f.image
    return series


def _incoming(e, base):
    if (e.get("cross_x") is None or abs(e["cross_x"]) > .34 or len(e["path"]) < 6
            or any(p["direction"] not in ("center", "unknown") for p in e.get("pixels", ()))):
        return False
    line = [p for p in e["path"] if -.35 <= (p[0]-e["pts"])*base <= .16]
    if not line or not .36 <= median(p[3] for p in line) <= .67:
        return False
    above = [p for p in line if p[2] < -.20 and p[4] > .4]
    return (len(above) >= 2 and min(p[2] for p in above) < -.32 and line[-1][2] > .20
            and any(abs(p[1]) < .34 and -.15 < p[2] <= .35 for p in line)
            and all(0 < (b[0]-a[0])*base <= .15 and b[2]-a[2] >= -.16
                    and hypot(a[1]-b[1], a[2]-b[2]) < .95 for a, b in zip(line, line[1:])))


def _response(event, other, proof, base):
    # Match the lower motion to a measured body, including an observation
    # shared by the original trajectory. Time proximity alone is insufficient.
    if (other["reason"] != "motion_only" or other["channels"] != ["motion"]
            or other["path"] or len(other["seeds"]) != 1
            or other["pts"] not in {p[0] for p in event["path"]}):
        return False
    line = proof["outlet"].get("body", ())
    pulse = other["seeds"][0]["evidence"]
    return (len(pulse) == 3 and pulse[1][0] == other["pts"] and pulse[1][2] >= .065
            and pulse[0][0] >= proof["mesh"][0][0] and pulse[-1][0] > other["pts"]
            and any(t == other["pts"] and y >= .75 for t, x, y, size in line)
            and .10 < (other["pts"]-event["pts"])*base < .60)


def _attach_roll(early, made, proof, roll):
    # A roll is a single shot with two genuinely different times. Keep
    # the original descent, ID and release input. In particular user phase
    # cuts and exports must not move earlier to an empty approach trigger.
    proof.update(roll=roll, supporting_records=[deepcopy(early)])
    made["net_weave"] = proof


def _fold_eligible(e):
    if (e["result"] != "review" or e["conflicts"] or e.get("passage") or e.get("projection")
            or e.get("launch_probe") or e.get("front_of_rim")
            or any(p["direction"] not in ("center", "unknown") for p in e.get("pixels", ()))):
        return False
    if e["reason"] in {"motion_only", "central_motion"}:
        return not e["path"]
    if any(b[2] < a[2]-.18 for a, b in zip(e["path"], e["path"][1:])):
        return False
    return (e["reason"] in {"edge_or_side", "unknown_geometry"} and bool(e["path"])
            and ("motion" in e["channels"] or e["channels"] == ["gap"])
            and e.get("cross_x") is not None and abs(e["cross_x"]) < .34
            and .32 <= median(p[3] for p in e["path"]) <= .68)


def _fold(e, other, series, rim, base):
    if other:
        if (other["reason"] != "no_crossing" or other["channels"] != ["ball"]
                or len(other["seeds"]) != 1 or other["pts"] >= e["pts"]):
            return None
    proof = net_fold.measure(series, rim, e["pts"], base, tracked=e if e["path"] else None)
    if not proof:
        return None
    t = proof["iron"][0]
    if other:
        # The same pre-contact disk must still be visible at the detector
        # instant and continue to the measured lip shadow. A nearby approach
        # without that optical link could be a different shot.
        seed = other["seeds"][0]
        head = seed["evidence"]
        if (len(head) != 2 or seed.get("track") is None or seed.get("hold")
                or not head[0][0] < head[-1][0] == other["pts"] or not 0 < (t-other["pts"])*base <= .25
                or head[-1][2] >= -.14 or abs(head[-1][1]) > .62 or head[-1][4] < .45
                or not .34 <= head[-1][3] <= .72 or head[0][2] >= head[-1][2]):
            return None
        upper = [p for p in proof["above"] if other["pts"] <= p[0] <= proof["shade"][0]]
        if (len(upper) < 2 or upper[0][0] != other["pts"] or upper[-1][0] != proof["shade"][0]
                or [p[0] for p in upper] != [u for u in series if other["pts"] <= u <= proof["shade"][0]]
                or abs(upper[-1][1]-proof["shade"][1]) > .12
                or hypot(upper[0][1]-head[-1][1], upper[0][2]+(proof["lip"]-rim[1])/rim[2]-head[-1][2]) > .18
                or any((b[0]-a[0])*base > .043 or b[2] < a[2]-.05 or abs(b[1]-a[1]) > .30
                       for a, b in zip(upper, upper[1:]))):
            return None
        proof["supporting_records"] = [deepcopy(other)]
    if e["path"]:
        # A returning ball or unrelated pulse cannot benefit from this proof.
        route = {p[0]: p[1:] for p in e["path"]}
        offset = (proof["lip"]-rim[1])/rim[2]
        joined = [hypot(route[q][0]-x, route[q][1]-y-offset)
                  for q, x, y, _ in proof["exit"] if q in route]
        if len(joined) < 2 or max(joined) > .23:
            return None
        if e["channels"] == ["gap"] or e["reason"] == "edge_or_side":
            seen = [hypot(route[q][0]-x, route[q][1]-y-offset)
                    for q, x, y in proof["above"] if q in route and q < t]
            if len(joined) < 4 or len(seen) < 3 or max(seen) > .18:
                return None
    return proof


def _shared_drop(e, pulse, proof, rim, base):
    """A motion pulse during a prolonged net passage is part of the same
    play only when *two independent exits* share the measured lower ball.
    """
    if (pulse["reason"] != "motion_only" or pulse["channels"] != ["motion"]
            or len(pulse.get("seeds", ())) != 1 or pulse["pts"] <= e["pts"]):
        return False
    passage = e["passage"]
    trace = pulse["seeds"][0]["evidence"]
    if (len(trace) != 3 or trace[1][0] != pulse["pts"] or trace[1][2] < .12
            or abs(passage["contact"]-proof["iron"][0])*base > .045
            or not proof["fold"][0][0] <= trace[0][0] < pulse["pts"] < proof["exit"][0][0]
            or (pulse["pts"]-proof["fold"][-1][0])*base > .055):
        return False
    shared = {p[0]: p[1:] for p in passage["exit"]}
    offset = (proof["lip"]-rim[1])/rim[2]
    matches = [hypot(x-shared[u][0], y+offset-shared[u][1])
               for u, x, y, _ in proof["exit"] if u in shared]
    return (len(matches) >= 4 and max(matches) < .18 and trace[-1][0] in shared
            and trace[-1][0] in {p[0] for p in proof["exit"]})


def _preceding(e, early, proof, rim, base):
    """The earlier trigger must remain visible up to the tracked approach."""
    if (early["channels"] != ["ball"] or len(early["seeds"]) != 1
            or early["pts"] >= e["path"][0][0]):
        return None
    seed, = early["seeds"]
    head = seed["evidence"]
    if (seed.get("track") is None or seed.get("hold") or len(head) != 2
            or not head[0][0] < head[-1][0] == early["pts"] or head[0][2] >= head[-1][2]
            or head[-1][2] >= -.20 or head[-1][4] < .45 or not .34 < head[-1][3] < .72
            or any(s["track"] != seed["track"] for s in e["seeds"] if s["channel"] == "ball")):
        return None
    line = [p for p in proof["above"] if early["pts"] <= p[0] <= proof["shade"][0]]
    if not line or line[0][0] != early["pts"] or line[-1][0] != proof["shade"][0]:
        return None
    points = {p[0]: p[1:] for p in [head[-1], *e["path"]]}
    bias = (proof["lip"]-rim[1])/rim[2]
    same = [u for u, x, y in line if u in points and hypot(x-points[u][0], y+bias-points[u][1]) < .19]
    if (len(same) < 6 or same[0] != early["pts"] or same[-1] != line[-1][0]
            or any((b[0]-a[0])*base > .043 or hypot(b[1]-a[1], b[2]-a[2]) > .21
                   for a, b in zip(line, line[1:]))):
        return None
    return same


def _track_extension(e, other, base):
    if (e["conflicts"] or not e["path"] or len(e["path"]) < 8 or e.get("passage")
            or e.get("cross_x") is None or abs(e["cross_x"]) > .30
            or any(p["direction"] not in {"center", "unknown"} for p in e.get("pixels", ()))
            or not .34 < median(p[3] for p in e["path"]) < .68):
        return False
    if e["reason"] == "edge_or_side":
        return not other and e["channels"] == ["ball"] and e["path"][-1][2] > .40
    if not other:
        return False
    if e["reason"] == "gap_or_reversal":
        return (e["channels"] == ["ball", "motion"] and other["reason"] == "no_crossing"
                and any(p["direction"] == "center" for p in e.get("pixels", ())))
    if e["reason"] != "no_exit" or e["channels"] != ["motion"]:
        return False
    if other["reason"] == "no_crossing":
        return _incoming(e, base)
    if (other["reason"] != "motion_only" or other["channels"] != ["motion"]
            or len(other["seeds"]) != 1):
        return False
    trace = other["seeds"][0]["evidence"]
    return (len(trace) == 3 and trace[0][0] < trace[1][0] == other["pts"] < trace[2][0]
            and trace[1][2] > .065 and .25 < (other["pts"]-e["pts"])*base < .66)


def _follow(e, other, h, report, video, tools, check):
    """Finish an incomplete track only with a measured optical connection."""
    base, t = video.base, e["pts"]
    if not _track_extension(e, other, base):
        return None
    tail = None
    if not other:
        tail = next((row["start"] for row in report["coverage"] if row["state"] == "no_lock"
                     and t+video.ticks(120) <= row["start"] < t+video.ticks(600)), None)
        if not tail:
            return None
    window = _window(e, h, report, video, tail=tail)
    if not window:
        return None
    late = None
    if other and other["reason"] == "motion_only":
        later = _window(other, h, report, video)
        a, b = Box(*e["box"]), Box(*other["box"])
        if not later or a.distance(b) > .12*a.w or abs(a.w-b.w) > .10*a.w:
            return None
        late = other["pts"]
        window = (window[0], *later[1:])
    _, _, crop, rim = window
    series = _read(tools, video, window, check)
    proof = net_fold.measure(series, rim, t, base, tracked=e, late=late)
    if not proof:
        return None
    if tail or late:
        if tail:
            path = e["path"]
            above = {p[0]: p[1:] for p in proof["above"]}
            common = [abs(x-above[u][0]) for u, x, *_ in path if u in above]
            end, x, y, *_ = path[-1]
            start, a, b, _ = proof["exit"][0]
            if (not proof.get("pull") or len(common) < 3 or max(common) > .12
                    or not end < tail <= proof["exit"][-1][0] or not 0 < (start-end)*base <= .065
                    or hypot(x-a, y-b-(proof["lip"]-rim[1])/rim[2]) > .17):
                return None
            proof["lock_end"] = tail
        board = net_fold.held_board(series, rim, proof, base, since=tail)
        if not board:
            return None
        proof["registered"] = board
    else:
        shared = _preceding(e, other, proof, rim, base)
        if not shared:
            return None
        proof["shared"] = shared
    if other:
        proof["supporting_records"] = [deepcopy(other)]
    proof.update(crop=list(crop), rim=list(rim), previous=e["reason"])
    return proof


def _interrupted(e, h, report, video, tools, check):
    """The last *sampled* exposure can still show the outlet before a foreground wipe."""
    if (h["manual"] or not video.square or set(e["channels"]) != {"ball", "motion"}
            or not _incoming(e, video.base) or len(e["seeds"]) != 2
            or e.get("passage") or e.get("net_weave")):
        return None
    t = e["pts"]
    bounds = [(a, b) for a, b, reason in report.get("motion_intervals") or ()
              if reason == "weak_background" and .05 <= (a-t)*video.base <= .16]
    if len(bounds) != 1:
        return None
    stop, end = bounds[0]
    if (end <= stop or (end-stop)*video.base > .25 or not any(
            p["pts"] == end and p["cause"] == "weak_background" for p in report["transitions"])):
        return None
    window = _window(e, h, report, video, final_sample=stop)
    if not window:
        return None
    series = _read(tools, video, window, check)
    if not _steady_clock(series):
        return None
    proof = net_glass.interrupted(series, window[-1], e, video.base, stop)
    if proof:
        proof.update(crop=list(window[-2]), rim=list(window[-1]), previous=e["reason"])
    return proof


def recover(events, maps, report, video, tools, check):
    """Only unreviewed scan evidence. Do not add to the list on a failed test."""
    times = [p["pts"] for p in events]
    margin = video.ticks(720)
    absorbed = set()
    for e in events:
        reason = e["reason"]
        descent = reason == "observed_descent" and e["result"] == "likely"
        extended = (reason == "raw_net_passage" and e["result"] == "likely"
                    and bool(e.get("passage", {}).get("exit")) and e["passage"].get("contact") is not None)
        fold = _fold_eligible(e)
        if not descent and not fold and not extended and (e["result"] != "review" or reason not in {
                "competing_hoop", "edge_or_side", "gap_or_reversal", "unknown_geometry", "no_exit"}):
            continue
        if (e.get("projection") or e.get("front_of_rim") or e.get("shot_anchor") or e.get("launch_probe")
                or e.get("shooter") or e.get("identity") or e["id"] in absorbed):
            continue
        incoming = _incoming(e, video.base)
        t, h = e["pts"], maps[e["hoop"]]
        near = events[bisect_left(times, t-margin):bisect_right(times, t+margin)]
        if len(near) > 2:
            continue
        other = next((p for p in near if p is not e), None)
        alias = None
        if reason == "competing_hoop":
            if not other:
                continue
            alias = _alias(e, other, h, maps[other["hoop"]], video)
            if not alias:
                continue
        elif (e["conflicts"] or other and (other["hoop"] != e["hoop"] or other["epoch"] != e["epoch"]
                or other["conflicts"] or other["path"] or other["result"] != "review"
                or other["reason"] not in {"no_crossing", "motion_only"} or other.get("launch_probe")
                or other.get("projection") or other.get("shooter") or other.get("identity"))):
            continue
        if e["result"] == "review" and reason in {"edge_or_side", "no_exit", "gap_or_reversal"}:
            extra = _follow(e, other, h, report, video, tools, check)
            if not extra and not other and reason == "no_exit":
                extra = _interrupted(e, h, report, video, tools, check)
                if extra:
                    e.update(result="likely", reason="net_weave", net_weave=extra)
                    continue
            if extra:
                if extra.get("mesh"):
                    extra["outlet"] = dict(body=extra["exit"])
                    e.update(result="likely", reason="net_weave", net_weave=extra)
                else:
                    e.update(result="likely", reason="net_fold", net_fold=extra)
                if other:
                    absorbed.add(other["id"])
                continue
        if reason == "no_exit" or not incoming and (reason == "edge_or_side" or not fold and not extended):
            continue
        if extended and (not other or other["reason"] != "motion_only" or other["pts"] <= t):
            continue
        if other and other["reason"] == "no_crossing" and not descent and not fold:
            continue
        front = (descent and not e.get("passage") and video.square
                 and (not h["manual"] or abs(e["cross_x"])+.5*median(p[3] for p in e["path"]) > .55))
        if descent and not front:
            if (not other or other["reason"] != "no_crossing" or other["channels"] != ["ball"]
                    or len(other["seeds"]) != 1 or not other["pts"] < t
                    or e.get("passage", {}).get("contact") != t or e["passage"].get("supporting_records")
                    or bisect_left(times, other["pts"]-margin) != bisect_left(times, t-margin)):
                continue
        tail = None
        if fold and not other and e["channels"] == ["gap"]:
            tail = next((p["start"] for p in report["coverage"] if p["state"] == "no_lock"
                         and t+video.ticks(120) <= p["start"] < t+video.ticks(970)), None)
        window = _window(e, h, report, video, bool(alias), tail=tail)
        if not window:
            continue
        _, _, crop, rim = window
        series = _read(tools, video, window, check)
        if extended:
            folded = net_fold.measure(series, rim, t, video.base)
            if folded and _shared_drop(e, other, folded, rim, video.base):
                folded.update(crop=list(crop), rim=list(rim), previous=reason,
                              supporting_records=[deepcopy(other)])
                e["net_fold"] = folded
                absorbed.add(other["id"])
            continue
        if front:
            overhang = abs(e["cross_x"])+.5*median(p[3] for p in e["path"]) > .55
            outside = net_weave.foreground(series, rim, e, video.base) if overhang else None
            if not outside and not h["manual"] and _steady_clock(series):
                outside = net_glass.in_front(series, rim, e, video.base)
            if outside:
                outside.update(crop=list(crop), rim=list(rim))
                opposed = net_glass.discharge(series, rim, t, video.base)
                if opposed or outside.get("disputed"):
                    e.update(result="review", reason="net_disagreement",
                             net_disagreement=dict(inside=opposed, outside=outside))
                else:
                    e.update(result="review", reason="front_of_rim", front_of_rim=outside)
            continue
        adjacent = other and other["reason"] == "no_crossing" and not descent
        proof = (net_weave.measure(series, rim, e, video.base)
                 if incoming and not adjacent and tail is None else None)
        if not proof:
            if fold:
                folded = _fold(e, other, series, rim, video.base)
                if folded:
                    if tail is not None:
                        if folded["exit"][-1][0] >= tail:
                            continue
                        board = net_fold.held_board(series, rim, folded, video.base)
                        if not board:
                            continue
                        folded.update(registered=board, lock_end=tail)
                    folded.update(crop=list(crop), rim=list(rim), previous=reason)
                    e.update(result="likely", reason="net_fold", net_fold=folded)
                    if other:
                        absorbed.add(other["id"])
            detached = (not other or other["reason"] == "no_crossing" and other["channels"] == ["ball"]
                        and e["path"] and (e["path"][0][0]-other["pts"])*video.base >= .20)
            if (detached and reason == "unknown_geometry" and e["result"] == "review"
                    and "motion" in e["channels"] and abs(e["cross_x"]) < .18
                    and any(p["direction"] == "center" for p in e.get("pixels", ()))):
                outside = net_weave.screen(series, rim, e, video.base)
                if outside:
                    outside.update(crop=list(crop), rim=list(rim))
                    e.update(reason="front_of_rim", front_of_rim=outside)
            continue
        proof.update(crop=list(crop), rim=list(rim), previous=reason)
        if descent:
            roll = net_weave.first_impact(series, rim, e, other, proof, video.base)
            if roll:
                _attach_roll(other, e, proof, roll)
                absorbed.add(other["id"])
            continue
        if alias:
            iron = net_weave.stationary_rail(series, rim, e["pts"], video.base)
            if "body" not in proof["outlet"] or not iron:
                continue
            alias["rail"] = iron
            e["projection"] = alias
            other.update(reason="possible_projection", net_alias_of=e["id"])
        elif other and other["reason"] == "motion_only":
            if not _response(e, other, proof, video.base):
                continue
            # Preserve the complete raw pulse under its measured passage.
            # There is only one reviewable/exportable object for this shot.
            proof["supporting_records"] = [deepcopy(other)]
            absorbed.add(other["id"])
        e.update(result="likely", reason="net_weave", net_weave=proof)
    return [e for e in events if e["id"] not in absorbed]


def _empty_target(h, maps, t, video, *, gap=False):
    key, margin = h["id"], video.ticks(1000)
    updates = h["roi_updates"]
    i = bisect_right(updates, t, key=lambda row: row[0])-1
    if i < 0:
        return None
    box = Box(*updates[i][1:])
    if any(other["id"] != key and other["epoch"] == h["epoch"]
           and other["start"] <= (t if gap else t+margin) and other["last"] >= t-margin
           and box.distance(Box(*other["box"])) < 1.65*box.w for other in maps.values()):
        return None
    return dict(pts=t, ms=video.relative_ms(t), box=updates[i][1:], hoop=key, epoch=h["epoch"])



def _add_fold(events, src, event, trace, proof, video):
    # A new identity is minted only now, after native pixel verification.
    key, t = event["hoop"], event["pts"]
    uid = physical_event_id(src["source_id"], src, camera_epoch_id=f'c{event["epoch"]}',
                            hoop_id=key, cluster_id=f"t{t}-fold")
    proof["trigger"] = t
    contact = proof["iron"][0]
    event.update(pts=contact, ms=video.relative_ms(contact))
    event.update(id=uid, result="likely", reason="net_fold", phase="unknown", path=[],
                 cross_x=None, conflicts=[], pixels=[], channels=["motion"], net_fold=proof,
                 seeds=[dict(pts=t, channel="motion", evidence=trace, track=None, hold=None)])
    events.append(event)


def probe_empty(events, maps, lanes, report, video, tools, check):
    """Search only where no existing proposal can represent this motion."""
    candidates = []
    for key, h in maps.items():
        if not h["competition_ready"] or h.get("conflicts") or h.get("rim_checks"):
            continue
        signal = lanes[key].motion
        for t, trace in net_fold.pulses(signal.history, signal.resets, video.base):
            candidates.append((t, key, trace))
    times = sorted([e["pts"] for e in events]+[p[0] for p in candidates])
    margin = video.ticks(1000)
    probes = []
    for t, key, trace in candidates:
        if bisect_right(times, t+margin)-bisect_left(times, t-margin) != 1:
            continue
        h = maps[key]
        event = _empty_target(h, maps, t, video)
        if not event:
            continue
        window = _window(event, h, report, video)
        if not window:
            continue
        _, _, crop, rim = window
        proof = net_fold.measure(_read(tools, video, window, check), rim, t, video.base)
        probes.append(dict(hoop=key, pts=t, trace=trace, confirmed=bool(proof)))
        if not proof:
            continue
        proof.update(crop=list(crop), rim=list(rim), previous="unproposed")
        _add_fold(events, report["source"], event, trace, proof, video)
    events.sort(key=lambda e: (e["pts"], e["hoop"], e["id"]))
    return probes


def _steady_clock(series):
    stamps = list(series)
    steps = [v-u for u, v in zip(stamps, stamps[1:])]
    return bool(steps) and min(steps) > 0 and max(steps)-min(steps) <= 1


def _same_approach(path, proof, rim, base):
    measured = {u: (a, b) for u, a, b in proof["above"]}
    offset = (proof["lip"]-rim[1])/rim[2]
    contact = proof["iron"][0]
    shared = []
    for u, x, y, diameter, conf in path:
        if conf < .4 or u not in measured:
            continue
        a, b = measured[u]
        if not .25 <= diameter <= .78 or hypot(x-a, y-b-offset) > .18:
            return None
        if 0 <= (contact-u)*base <= .18:
            shared.append(u)
    if (len(shared) < 3 or (contact-shared[-1])*base > .065
            or any(not 0 < (b-a)*base <= .044 for a, b in zip(shared, shared[1:]))
            or not net_fold._same_outlet(path, contact, proof["exit"], offset, base)):
        return None
    return shared


def _oblique_exit(event, proof, rim, base):
    """A measured central crossing can leave the net diagonally.

    An edge vote by itself opposes a goal. Resolve it only if the exact
    earlier and later observations belong to this entry and this outlet.
    """
    if (event["channels"] != ["motion"] or len(event["pixels"]) != 1
            or event["reason"] != "edge_or_side" or abs(event["cross_x"]) > .15
            or not proof.get("sustained") or len(proof["exit"]) < 5):
        return False
    offset = (proof["lip"]-rim[1])/rim[2]
    outlet = {u: (x, y+offset) for u, x, y, _ in proof["exit"]}
    first, xout, *_ = proof["exit"][0]
    if not .26 < abs(xout) < .55:
        return False
    converged = []
    for u, x, y, d, conf in event["path"]:
        if u not in outlet:
            continue
        a, b = outlet[u]
        if not .32 < d < .78 or hypot(a-x, b-y) > .16:
            return False
        if conf >= .40:
            converged.append(u)
    if (len(converged) < 3 or first != converged[0]
            or any(not 0 < (b-a)*base <= .043 for a, b in zip(converged, converged[1:]))):
        return False
    signal = event["pixels"][0]
    if signal["direction"] == "edge":
        evidence = signal.get("evidence", {})
        edge = evidence.get("edge", ())
        if (set(evidence) != {"edge"} or len(edge) != 3
                or edge[0][0] != proof["shade"][0] or edge[1][0] != proof["iron"][0]
                or abs(edge[0][1]-proof["shade"][1]) > .15 or abs(edge[1][1]) > .15
                or edge[2][0] not in outlet
                or hypot(edge[2][1]-outlet[edge[2][0]][0], edge[2][2]-outlet[edge[2][0]][1]) > .15):
            return False
    elif signal["direction"] != "unknown":
        return False
    proof["oblique_exit"] = converged
    return True


def _finish_approach(event, series, rim, base, gap):
    path = event["path"]
    t = event["pts"]
    if (not path or event["cross_x"] is None or abs(event["cross_x"]) >= .35
            or any(a["direction"] not in {"unknown", "center"}
                   and not (gap and a["direction"] == "edge" and event["reason"] == "edge_or_side")
                   for a in event.get("pixels", ()))
            or event["reason"] not in {"unknown_geometry", "no_exit", "weak_observation", "edge_or_side"}):
        return None
    if not gap and event["reason"] == "unknown_geometry":
        # The primary trigger can be a ball only when the detector skipped
        # the net, then actually measured the outlet on the far side.
        if event["channels"] != ["ball"] or abs(event["cross_x"]) > .20:
            return None
        proof = _fold(event, None, series, rim, base)
        if proof:
            matched = {p[0] for p in proof["exit"]} & {p[0] for p in path if p[-1] >= .40}
            if len(matched) < 3:
                return None
    elif gap:
        proof = net_fold.measure(series, rim, t, base, sustained=True)
    elif event["reason"] == "no_exit":
        proof = net_fold.measure(series, rim, t, base, tracked=event)
        if proof:
            # Weak extrapolations cannot shorten a real gap. Use the last
            # confident location and still veto contradictions in every row.
            last = next((p for p in reversed(path) if p[-1] >= .40), None)
            first = proof["exit"][0][0]
            if (not last or not 0 < (first-last[0])*base <= .15
                    or path[-1][0] >= first or not .24 <= last[2] <= .85):
                return None
    else:
        return None
    if not proof:
        return None
    shared = _same_approach(path, proof, rim, base)
    if not shared:
        return None
    if gap and event["reason"] == "edge_or_side":
        # A contrary edge signal is binding unless this one trajectory
        # accounts for the ball, the rail and the moving net.
        if _oblique_exit(event, proof, rim, base):
            if not net_fold.single_diagonal(series, rim, proof, base):
                return None
        elif any(p["direction"] == "edge" for p in event["pixels"]):
            return None
    proof["approach_pts"] = shared
    return proof


def _end_of_lock(signal, hoop, base):
    # A second option for a rising pulse at the very end of a lock.
    # This can request pixels but must never prove the shot or extend coverage.
    obs = signal.history[-9:]
    if (len(obs) < 9 or not .30 <= (obs[-1][0]-hoop["verified"])*base <= .45
            or any(row[0] in signal.resets for row in obs)
            or any(not 0 < (b[0]-a[0])*base <= .10 for a, b in zip(obs, obs[1:]))
            or sum(max(row[2:]) < .06 for row in obs[:5]) < 3
            or max(p[1] for p in obs[3:-1]) < .025
            or max(p[2] for p in obs[-3:]) < .16):
        return None
    return obs[-1][0], [[u, *(round(float(x), 4) for x in bands)] for u, *bands in obs]


def _register_gap(proof, tail, hoop, maps, report, video, tools, check):
    from . import relock
    diagonal = bool(proof.get("oblique_exit"))
    last = proof["recovery"][-1] if diagonal else proof["exit"][-1][0]
    if not (hoop["last"] <= proof["iron"][0] < tail <= last):
        return False
    registration = relock.at_gap(hoop, maps, report, video, tools, check, fine=diagonal)
    if not registration or registration["end"] < max(last, proof["exit"][-1][0]):
        return False
    proof.update(lock_end=tail, registered_tiles=registration)
    return True


def complete_lifts(events, maps, lanes, report, video, tools, check):
    """Revisit an isolated approach or a sustained contraction between sampling phases."""
    margin = video.ticks(1000)
    times = [e["pts"] for e in events]
    def isolated(t, count):
        return bisect_right(times, t+margin)-bisect_left(times, t-margin) == count

    tasks = []
    for e in events:
        if (e["result"] != "review" or e["conflicts"] or not e["path"]
                or e.get("passage") or e.get("launch_probe") or e.get("projection")
                or e.get("front_of_rim") or e.get("shooter") or e.get("identity")
                or e["reason"] not in {"no_exit", "unknown_geometry", "edge_or_side", "weak_observation"}
                or not isolated(e["pts"], 1)):
            continue
        if e["reason"] == "unknown_geometry" and e["channels"] != ["ball"]:
            continue
        tasks.append((e["pts"], e["hoop"], e, None))
    fresh = []
    for key, h in maps.items():
        if not h["competition_ready"] or h["manual"] or h.get("conflicts") or h.get("rim_checks"):
            continue
        signal = lanes[key].motion
        pulses = list(net_fold.sustained(signal.history, signal.resets, video.base))
        edge = _end_of_lock(signal, h, video.base)
        if edge and not any(abs(edge[0]-t) <= margin for t, _ in pulses):
            pulses.append(edge)
        for t, trace in pulses:
            if isolated(t, 0):
                fresh.append((t, key, None, trace))
    times = sorted(t for t, *_ in fresh)
    tasks.extend(row for row in fresh if isolated(row[0], 1))
    probes = []
    for t, key, e, trace in tasks:
        h = maps[key]
        if h["manual"] or not h["competition_ready"] or h["conflicts"] or h.get("rim_checks"):
            continue
        tail = next((row["start"] for row in report["coverage"] if row["state"] == "no_lock"
                     and t < row["start"] <= t+video.ticks(520)), None)
        if not tail and e and e["reason"] in {"edge_or_side", "weak_observation"}:
            continue
        if not e and not tail and len(trace) == 9:
            continue
        target = e or _empty_target(h, maps, t, video, gap=bool(tail))
        if not target:
            continue
        window = _window(target, h, report, video, tail=tail)
        if not window:
            continue
        _, _, crop, rim = window
        series = _read(tools, video, window, check)
        if len(series) < 3 or not _steady_clock(series):
            continue
        if e:
            proof = _finish_approach(e, series, rim, video.base, tail)
        else:
            proof = net_fold.measure(series, rim, t, video.base, sustained=True)
        if proof and tail and not _register_gap(proof, tail, h, maps, report, video, tools, check):
            proof = None
        if not e:
            probes.append(dict(hoop=key, pts=t, trace=trace, confirmed=bool(proof)))
        if not proof:
            continue
        proof.update(crop=list(crop), rim=list(rim), previous=e["reason"] if e else "unproposed")
        if e:
            e.update(result="likely", reason="net_fold", net_fold=proof)
        else:
            _add_fold(events, report["source"], target, trace, proof, video)
    events.sort(key=lambda e: (e["pts"], e["hoop"], e["id"]))
    probes.extend(_late_passages(events, maps, lanes, report, video, tools, check))
    events.sort(key=lambda e: (e["pts"], e["hoop"], e["id"]))
    return probes


def screen_fronts(events, maps, report, video, tools, check):
    """Retain the detector record, but spare a supplemental review when it is screened."""
    margin = video.ticks(1000)
    times = [e["pts"] for e in events]
    for e in events:
        _single_signal(e, times, maps, report, video, tools, check)
        # As for the other native fold tests, do not infer a missing
        # display ratio. Compare the same net and board in sensor pixels.
        if e["result"] == "review" and "motion" in e["channels"]:
            t = e["pts"]
            near = events[bisect_left(times, t-margin):bisect_right(times, t+margin)]
            _check_pull(e, near, maps[e["hoop"]], report, video, tools, check)
        if (e["result"] != "review" or e["reason"] not in {"unknown_geometry", "edge_or_side"}
                or e["conflicts"] or "ball" not in e["channels"] or len(e["path"]) < 8
                or e.get("passage") or e.get("projection") or e.get("front_of_rim")
                or e.get("shooter") or e.get("identity") or e.get("launch_probe") or e.get("shot_anchor")
                or e["cross_x"] is None or abs(e["cross_x"]) > .32):
            continue
        t = e["pts"]
        h = maps[e["hoop"]]
        neighbors = events[bisect_left(times, t-margin):bisect_right(times, t+margin)]
        if (h["manual"] or len(neighbors) > 2 or
                any(o["hoop"] != e["hoop"] or o["epoch"] != e["epoch"] or o["conflicts"]
                    or o["path"] or o["result"] != "review" or o["reason"] != "no_crossing"
                    or o["channels"] != ["ball"] or len(o["seeds"]) != 1
                    or o.get("projection") or o.get("launch_probe") or o["pts"] >= e["path"][0][0]
                    for o in neighbors if o is not e)):
            continue
        window = _window(e, h, report, video)
        if not window:
            continue
        _, _, crop, rim = window
        series = _read(tools, video, window, check)
        if not _steady_clock(series):
            continue
        proof = net_weave.still_mesh(series, rim, e, video.base)
        if proof:
            proof.update(crop=list(crop), rim=list(rim))
            e.update(reason="front_of_rim", front_of_rim=proof)
            continue
        mask = net_glass.screened_glass(series, rim, e, video.base)
        if mask:
            e["clear_net"] = dict(mask, crop=list(crop), rim=list(rim), previous=e["reason"])


def agree_at_net(pair, proof, rim, base):
    """Resolve only overlapping boxes inside one net, never a separate ball.

    Two rescan sizes share a source. Require actual frame correspondences
    to the independently measured approach and outlet and check every
    detection for a competing observation, including low confidence ones.
    """
    if not pair or len(pair) != 2:
        return None
    contact, first = proof["iron"][0], proof["exit"][0][0]
    bias = (proof["lip"]-rim[1])/rim[2]
    approach = {u: (a, b+bias) for u, a, b in proof["above"] if 0 < (contact-u)*base <= .18}
    exit_path = {u: (a, b+bias) for u, a, b, _ in proof["exit"]}
    if len(approach) < 4 or len(exit_path) < 5:
        return None
    collected, details = {}, []
    for rows in pair:
        observed = {u: boxes for u, boxes in rows if min(approach) <= u <= max(exit_path)}
        if (not set(approach).issubset(observed) or not set(exit_path).issubset(observed)
                or contact not in observed or not _steady_clock(observed)):
            return None
        entry, leave = [], []
        for u, boxes in observed.items():
            if len(boxes) > 2 or len(boxes) > 1 and not -.043 <= (u-contact)*base < (first-contact)*base:
                return None
            for p in boxes:
                if p.pts != u or not .20 <= p.d <= 1.02:
                    return None
                if u in exit_path:
                    a, b = exit_path[u]
                    if hypot(a-p.x, b-p.y) > .17:
                        return None
                    if p.conf >= .13:
                        leave.append(p)
                elif u in approach:
                    a, b = approach[u]
                    if hypot(a-p.x, b-p.y) > .23:
                        return None
                    if p.conf >= .55 and hypot(a-p.x, b-p.y) <= .14:
                        entry.append(p)
                elif not (contact <= u < first and abs(p.x) <= .55 and -.46 <= p.y <= .78):
                    return None
                collected.setdefault(u, []).append(p)
        if (len({p.pts for p in entry}) < 4 or (contact-entry[-1].pts)*base > .043
                or len(leave) < 2 or leave[-1].y <= leave[0].y):
            return None
        details.append(dict(above=[p.compact() for p in entry], exit=[p.compact() for p in leave]))
    # A pair of separate centres is a veto even if one box scores poorly.
    for boxes in collected.values():
        if any(hypot(p.x-q.x, p.y-q.y) > min(.33, .60*min(p.d, q.d))
               for i, p in enumerate(boxes) for q in boxes[i+1:]):
            return None
    # During contact one scale can briefly see only a second ball. A
    # same-frame check alone cannot reject a rising or disconnected track.
    ordered = sorted(collected)
    for i, u in enumerate(ordered):
        for v in ordered[i+1:]:
            dt = (v-u)*base
            for p in collected[u]:
                for q in collected[v]:
                    if p.y-q.y > .22 or hypot(q.x-p.x, q.y-p.y) > .22+9*dt:
                        return None
    # A sustained, strong interior track found only by one scan is
    # ambiguous, even if its direction would fit the first ball.
    for j, rows in enumerate(pair):
        side = {u: boxes for u, boxes in pair[1-j]}
        unpaired = [u for u, boxes in rows if contact < u < first and not side.get(u)
                    and any(p.conf >= .55 for p in boxes)]
        if len(unpaired) >= 3:
            return None
    high = [{p[0] for p in d["above"]} for d in details]
    low = [{p[0] for p in d["exit"]} for d in details]
    if len(high[0] & high[1]) < 4 or len(low[0] & low[1]) < 2:
        return None
    if max(sum(p[-1] >= .55 for p in d["exit"]) for d in details) < 3:
        return None
    return details


def _attached_motion(event, pulse, proof, base):
    if (pulse["result"] != "review" or pulse["reason"] not in {"motion_only", "central_motion"}
            or pulse["channels"] != ["motion"] or pulse["path"] or len(pulse["seeds"]) != 1
            or pulse.get("passage") or pulse.get("projection") or pulse.get("launch_probe")
            or pulse.get("identity") or pulse.get("shooter") or pulse.get("front_of_rim")):
        return False
    for point in pulse.get("pixels", ()):
        if point["direction"] == "unknown":
            continue
        if point["direction"] != "center" or set(point.get("evidence", {})) != {"center"}:
            return False
        centers = point["evidence"]["center"]
        if len(centers) != 3:
            return False
        entry = dict((u, x) for u, x, _ in proof["above"])
        outlet = dict((u, x) for u, x, *_ in proof["exit"])
        a, b, c = centers
        if (a[0] not in entry or c[0] not in outlet or not a[0] < b[0] < c[0]
                or abs(a[1]-entry[a[0]]) > .17 or abs(c[1]-outlet[c[0]]) > .17
                or abs(b[0]-proof["iron"][0])*base > .065):
            return False
    rows = pulse["seeds"][0]["evidence"]
    if (len(rows) != 3 or not rows[0][0] < rows[1][0] == pulse["pts"] < rows[2][0]
            or rows[1][2] < .10 or rows[-1][3] < .15):
        return False
    if event["reason"] == "competing_ball":
        times = {u for u, *_ in proof["exit"]}
        return rows[1][0] in times and rows[2][0] in times and rows[0][0] >= proof["fold"][0][0]
    # The independent net witness must cover this motion onset and the
    # raised mesh must still be moving at the last sample of the pulse.
    t = proof["iron"][0]
    response = {u for u, *_ in proof["fold"] + proof["exit"][:2]}
    return (abs(rows[0][0]-t)*base <= .10 and t <= rows[1][0] < proof["exit"][0][0]
            and rows[2][0] in response
            and rows[1][2] >= .18 and rows[0][1] >= .18)


def confirm_pairs(events, maps, readings, report, video, tools, check):
    """Verify ambiguous boxes and motion-only duplicates before player analysis."""
    times = [e["pts"] for e in events]
    margin = video.ticks(1000)
    absorbed = set()
    for e in events:
        pair = readings.get(e["id"])
        if (not pair or e["result"] != "review" or e["reason"] not in {"competing_ball", "net_unlinked"}
                or not e["path"] or e.get("projection") or e.get("launch_probe") or e.get("front_of_rim")
                or e.get("identity") or e.get("shooter") or e.get("shot_anchor")
                or any(p["direction"] != "unknown" for p in e.get("pixels", ()))):
            continue
        t = e["pts"]
        near = events[bisect_left(times, t-margin):bisect_right(times, t+margin)]
        if any(a["hoop"] != e["hoop"] or a["epoch"] != e["epoch"] or a["conflicts"] for a in near):
            continue
        unlinked = e["reason"] == "net_unlinked"
        if unlinked:
            if (not e.get("passage") or e["channels"] != ["passage"]
                    or e["passage"].get("supporting_records") or e["passage"].get("alternate")):
                continue
        elif (e["channels"] != ["ball", "motion"] or e["cross_x"] is None or abs(e["cross_x"]) > .20
              or e.get("passage") or len(e["seeds"]) != 2):
            continue
        other = [a for a in near if a is not e]
        if unlinked:
            other = [a for a in other if not (
                a["reason"] == "no_crossing" and a["channels"] == ["ball"] and not a["path"]
                and (e["path"][0][0]-a["pts"])*video.base >= .25)]
        if len(other) > 1 or unlinked and not other or any(a["id"] in absorbed for a in other):
            continue
        h = maps[e["hoop"]]
        if h["manual"]:
            continue
        window = _window(e, h, report, video)
        if not window:
            continue
        _, _, crop, rim = window
        series = _read(tools, video, window, check)
        if not _steady_clock(series):
            continue
        proof = net_fold.measure(series, rim, t, video.base, tracked=e, sustained=True)
        if not proof:
            continue
        approach = _same_approach(e["path"], proof, rim, video.base)
        matches = agree_at_net(pair, proof, rim, video.base)
        if not approach or not matches or other and not _attached_motion(e, other[0], proof, video.base):
            continue
        if other:
            proof["supporting_records"] = [deepcopy(other[0])]
            absorbed.add(other[0]["id"])
        proof.update(crop=list(crop), rim=list(rim), previous=e["reason"],
                     scale_matches=matches, approach_pts=approach)
        e.update(reason="net_fold", result="likely", net_fold=proof)
    return [e for e in events if e["id"] not in absorbed]


def _single_signal(e, times, maps, report, video, tools, check):
    rebound = e["reason"] == "central_motion" and e["channels"] == ["ball"]
    if not rebound and (e["reason"] != "motion_only" or e["channels"] != ["motion"]):
        return
    if (e["result"] != "review" or e["path"] or e["conflicts"] or len(e["seeds"]) != 1
            or e.get("cross_x") is not None or e.get("passage") or e.get("projection")
            or e.get("front_of_rim") or e.get("launch_probe") or e.get("net_fold")
            or e.get("shooter") or e.get("identity") or e.get("shot_anchor") or e.get("clear_net")):
        return
    h = maps[e["hoop"]]
    t, margin = e["pts"], video.ticks(700)
    if (h["manual"] or bisect_right(times, t+margin)-bisect_left(times, t-margin) != 1
            or any(p["direction"] != ("center" if rebound else "unknown") for p in e.get("pixels", ()))):
        return
    window = _window(e, h, report, video)
    if not window:
        return
    _, _, crop, rim = window
    series = _read(tools, video, window, check)
    if not _steady_clock(series):
        return
    proof = net_weave.uninterrupted(series, rim, t, video.base, rebound=rebound)
    if proof:
        e["clear_net"] = dict(proof, crop=list(crop), rim=list(rim), previous=e["reason"])


def confirm_threads(events, maps, report, video, tools, check):
    """A local net can remain registered after the detector loses the hoop."""
    times = [e["pts"] for e in events]
    margin = video.ticks(1000)
    counts = {"no_exit": 1, "motion_only": 3, "competing_hoop": 2}
    for e in events:
        reason, key, t = e["reason"], e["hoop"], e["pts"]
        if (video.square and reason in {"edge_or_side", "no_crossing"}
                and bisect_right(times, t+margin)-bisect_left(times, t-margin) == 1):
            _review_split(e, maps, report, video, tools, check)
        if video.square and e["reason"] == "edge_or_side" and e["result"] == "review":
            nearby = events[bisect_left(times, t-margin):bisect_right(times, t+margin)]
            _check_side(e, nearby, maps[key], report, video, tools, check)
        if video.square and reason == "no_exit" and e["result"] == "review":
            near = events[bisect_left(times, t-margin):bisect_right(times, t+margin)]
            _check_relock(e, near, maps, report, video, tools, check)
            if e["result"] == "likely":
                continue
        if (video.square and reason in {"net_passage", "no_exit"}
                and bisect_right(times, t+margin)-bisect_left(times, t-margin) == 1):
            _settle_isolated(e, maps[key], report, video, tools, check)
        if (video.square and reason in {"no_exit", "competing_ball", "unverified_interval"}
                and e["result"] == "review"):
            nearby = events[bisect_left(times, t-margin):bisect_right(times, t+margin)]
            _check_carried(e, nearby, maps, report, video, tools, check)
        if (video.square and reason in {"edge_or_side", "competing_hoop"}
                and e["result"] == "review" and e.get("path")):
            nearby = events[bisect_left(times, t-margin):bisect_right(times, t+margin)]
            _check_delayed(e, nearby, maps, report, video, tools, check)
        if video.square and reason in {"edge_or_side", "no_crossing"} and e["result"] == "review":
            nearby = events[bisect_left(times, t-margin):bisect_right(times, t+margin)]
            _check_drawn(e, nearby, maps[key], report, video, tools, check)
        if reason not in counts or e["result"] != "review" or not video.square or maps[key]["manual"]:
            continue
        near = events[bisect_left(times, t-margin):bisect_right(times, t+margin)]
        if (len(near) != counts[reason] or any(a["epoch"] != e["epoch"] or a["result"] != "review"
                or a.get("projection") or a.get("front_of_rim") or a.get("launch_probe")
                or a.get("passage") or a.get("shot_anchor") or a.get("net_fold")
                or a.get("net_weave") or a.get("identity") or a.get("shooter") for a in near)):
            continue
        others = [a for a in near if a is not e]
        if reason != "motion_only" and (
                len(e["path"]) < 7 or e["cross_x"] is None or abs(e["cross_x"]) > .30
                or any(p["direction"] != "unknown" for a in near for p in a["pixels"])):
            continue
        if reason == "competing_hoop":
            if e["channels"] != ["ball", "motion"] or others[0]["path"]:
                continue
        elif (e["channels"] != (["motion"] if reason == "motion_only" else ["ball"])
              or any(a["hoop"] != key or a["conflicts"] for a in near)):
            continue
        tail = next((p["start"] for p in report["coverage"] if p["state"] == "no_lock"
                     and t+video.ticks(100) < p["start"] < t+video.ticks(970)), None)
        if tail and any(p["state"] == "sampled" and key not in p["hoops"]
                        and tail <= p["start"] <= t+video.ticks(820) for p in report["coverage"]):
            continue
        window = _window(e, maps[key], report, video, tail=tail)
        if not window:
            continue
        _, _, crop, rim = window
        series = _read(tools, video, window, check)
        if not _steady_clock(series):
            continue
        proof = net_glass.discharge(series, rim, t, video.base)
        # A quiet net and an apparent swing cannot both support a
        # promotion. This check must not depend on the detector tail.
        if not proof or proof["settled"]:
            continue
        confirmation = net_glass.corroborate(e, others, proof, maps, video)
        if not confirmation:
            continue
        if reason == "competing_hoop":
            e["projection"] = confirmation
            others[0]["net_alias_of"] = e["id"]
        proof.update(crop=list(crop), rim=list(rim), previous=reason, lock_end=tail)
        e.update(reason="net_weave", result="likely", net_weave=proof)


def _settle_isolated(event, hoop, report, video, tools, check):
    """Only unambiguous single-trace evidence may override an earlier disposition."""
    e, t = event, event["pts"]
    closing = (e["reason"] == "no_exit" and e["result"] == "review"
               and e["channels"] == ["gap", "motion"]
               and video.ticks(150) <= report["source"]["analysis_end"]-t <= video.ticks(320))
    front = e["channels"] == ["ball", "motion"] and net_glass._simple_passage(e)
    if (not (closing or front) or e["conflicts"] or hoop["manual"]
            or not _incoming(e, video.base) or any(p["direction"] != "unknown" for p in e["pixels"])
            or any(e.get(k) for k in ("projection", "front_of_rim", "net_fold", "net_weave",
                                      "shot_anchor", "shooter", "identity", "launch_probe", "net_alias_of"))
            or closing and e.get("passage")):
        return
    window = _window(e, hoop, report, video, clipped=closing)
    if not window:
        return
    _, _, crop, rim = window
    series = _read(tools, video, window, check)
    if not _steady_clock(series):
        return
    if closing:
        proof = net_glass.at_boundary(series, rim, e, video.base, report["source"]["analysis_end"])
        if proof:
            proof.update(crop=list(crop), rim=list(rim), previous=e["reason"])
            e.update(result="likely", reason="net_weave", net_weave=proof)
    else:
        proof = net_glass.in_front(series, rim, e, video.base, passage=True)
        if proof and not net_glass.discharge(series, rim, t, video.base):
            proof.update(crop=list(crop), rim=list(rim))
            e.update(result="review", reason="front_of_rim", front_of_rim=proof)


def probe_brief(events, maps, lanes, report, video, tools, check):
    """Discover brief arrivals between detector samples. No review on a failed probe."""
    if not video.square:
        return []
    candidates = []
    for key, hoop in maps.items():
        if (hoop["manual"] or not hoop["competition_ready"] or hoop.get("conflicts")
                or hoop.get("rim_checks")):
            continue
        signal = lanes[key].motion
        for t, trace in net_glass.brief_arrivals(signal.history, signal.resets, video.base):
            candidates.append((t, key, trace))
    times = sorted([e["pts"] for e in events]+[p[0] for p in candidates])
    margin = video.ticks(1000)
    probes = []
    for t, key, trace in candidates:
        if bisect_right(times, t+margin)-bisect_left(times, t-margin) != 1:
            continue
        hoop = maps[key]
        event = _empty_target(hoop, maps, t, video)
        window = _window(event, hoop, report, video) if event else None
        if not window:
            continue
        _, _, crop, rim = window
        series = _read(tools, video, window, check)
        if not _steady_clock(series):
            continue
        proof = net_glass.quick_drop(series, rim, t, video.base)
        probes.append(dict(hoop=key, pts=t, trace=trace, confirmed=bool(proof), method="brief_arrival"))
        if not proof:
            continue
        src = report["source"]
        uid = physical_event_id(src["source_id"], src, camera_epoch_id=f'c{hoop["epoch"]}',
                                hoop_id=key, cluster_id=f"t{t}-weave")
        proof.update(crop=list(crop), rim=list(rim), previous="unproposed")
        event.update(id=uid, result="likely", reason="net_weave", phase="unknown", path=[],
                     cross_x=None, conflicts=[], pixels=[], channels=["motion"], net_weave=proof,
                     seeds=[dict(pts=t, channel="motion", evidence=trace, track=None, hold=None)])
        events.append(event)
    events.sort(key=lambda e: (e["pts"], e["hoop"], e["id"]))
    return probes


def _reacquired(e, hoop, maps, report, video, *, raised=False):
    """A short break in one hoop's detector ID, while the camera stays put."""
    t = e["pts"]
    if not (hoop["samples"] >= 7 and hoop["last"] <= t
            and t-hoop["last"] <= video.ticks(600)):
        return None
    if not raised and not (len(e["seeds"]) == 1 and e["seeds"][0]["pts"] == t
                           and e["seeds"][0]["channel"] == "ball"
                           and len(e["seeds"][0].get("evidence") or ()) == 2):
        return None
    tail = next((p["start"] for p in report["coverage"]
                 if t < p["start"] <= t+video.ticks(300 if raised else 200)
                 and e["hoop"] not in p.get("hoops", ())), None)
    if tail is None:
        return None
    box = Box(*e["box"])
    nearby = [h for h in maps.values() if h["id"] != e["hoop"] and h["epoch"] == e["epoch"]
              and h["start"] <= t+video.ticks(1000) and h["last"] >= t-video.ticks(850)
              and box.distance(Box(*h["box"])) < 1.65*box.w]
    if len(nearby) != 1:
        return None
    other = nearby[0]
    if (not tail <= other["start"] <= t+video.ticks(930) or other["manual"]
            or other.get("conflicts") or other.get("rim_checks") or not other["competition_ready"]
            or other["samples"] < 7):
        return None
    # A representative box may have been chosen much later. The first
    # actual observations and the sampled coverage must support this link.
    points = other["observations"][:3]
    if (len(points) < 3 or points[0][0] != other["start"]
            or points[0][0] > t+video.ticks(800) or points[-1][0] > t+video.ticks(1750)
            or any(not 0 < q[0]-p[0] <= video.ticks(600) for p, q in zip(points, points[1:]))):
        return None
    if not any(p["state"] == "sampled" and p.get("epoch") == e["epoch"]
               and other["id"] in p["hoops"] and p["start"] <= points[1][0] < p["end"]
               for p in report["coverage"]):
        return None
    for successor in [Box(*other["box"]), *(Box(*q[1:]) for q in points)]:
        if raised:
            # The hem can lift. The top iron must still register after the gap.
            if (abs(successor.t-box.t) > .07*box.w or abs(successor.x-box.x) > .11*box.w
                    or not .85 < successor.w/box.w < 1.17 or not .60 < successor.h/successor.w < 1.25):
                return None
        elif (box.distance(successor) > .12*box.w or not .90 < successor.w/box.w < 1.10
                or not .87 < successor.h/box.h < 1.13):
            return None
    return tail, other["id"]


def _review_split(e, maps, report, video, tools, check):
    """A split can conceal an exit. An opposed edge trace needs a separate test."""
    if (e["result"] != "review" or e["conflicts"] or e["channels"] != ["ball"]
            or any(e.get(key) for key in (
                "passage", "net_weave", "net_fold", "shot_anchor", "launch_probe",
                "shooter", "identity", "projection", "net_alias_of", "front_of_rim"))):
        return
    hoop = maps[e["hoop"]]
    if hoop["manual"]:
        return
    edge = (e["reason"] == "edge_or_side" and e["cross_x"] is not None
            and .20 < abs(e["cross_x"]) < .46 and len(e["path"]) >= 9 and len(e["seeds"]) == 1
            and len(e["pixels"]) == 1 and e["pixels"][0]["direction"] == "center")
    split = None
    if (e["reason"] == "no_crossing" and not e["path"] and e["cross_x"] is None
            and e["pixels"] and all(p["direction"] == "unknown" for p in e["pixels"])):
        split = _reacquired(e, hoop, maps, report, video)
    if not split and not edge:
        return
    window = _window(e, hoop, report, video, tail=split[0] if split else None)
    if not window:
        return
    _, _, crop, rim = window
    series = _read(tools, video, window, check)
    if not _steady_clock(series):
        return
    if split:
        proof = net_glass.held_exit(series, rim, e["seeds"][0], video.base)
        if proof:
            proof.update(crop=list(crop), rim=list(rim), previous=e["reason"], lock_end=split[0],
                         reacquired=split[1])
            e.update(reason="net_weave", result="likely", net_weave=proof)
    elif edge:
        proof = net_glass.outside_edge(series, rim, e, video.base)
        if proof and not net_glass.discharge(series, rim, e["pts"], video.base):
            proof.update(crop=list(crop), rim=list(rim))
            e.update(reason="front_of_rim", front_of_rim=proof)


def _rolling_request(e, signal, base):
    if (e["reason"] != "no_crossing" or e["path"] or e["channels"] != ["ball"]
            or len(e["seeds"]) != 1 or e.get("cross_x") is not None):
        return None
    seed = e["seeds"][0]
    points = seed.get("evidence") or []
    t = e["pts"]
    if (len(points) != 2 or seed.get("track") is None or seed.get("hold") or points[-1][0] != t
            or not 0 < (points[1][0]-points[0][0])*base <= .18 or not 0 < points[1][2]-points[0][2] < .68
            or not -.95 < points[1][2] < -.28 or abs(points[-1][1]) > .70
            or any(not .32 < item[3] < .72 or item[4] < .45 for item in points)):
        return None
    start = bisect_left(signal.history, t, key=lambda row: row[0])
    seen = []
    for row in signal.history[start:start+32]:
        if (row[0]-t)*base > 1.35:
            break
        u = row[0]
        if (u in signal.resets or seen and (u-seen[-1][0])*base > .095):
            return None
        seen.append(row)
    for i, row in enumerate(seen):
        u = row[0]
        if not .36 <= (u-t)*base <= .72 or row[2] < .09 or i < 6:
            continue
        upper = seen[1:i]
        first = [q for q in seen[i:] if (q[0]-u)*base <= .15]
        below = [q for q in seen[i:] if .16 < (q[0]-u)*base <= .46]
        if (min(q[1] for q in upper) > .14 and max(q[1] for q in upper) > .22
                and max(q[2] for q in upper) < .09 and max(q[3] for q in upper) < .10
                and sum(q[2] > .09 for q in first) >= 3
                and sum(q[3] > .12 for q in below) >= 2):
            return u, [[q[0], *(round(float(s), 4) for s in q[1:])] for q in seen]
    return None

def _late_passages(events, maps, lanes, report, video, tools, check):
    """A motion seed alone, or a ball approaching much earlier than the release."""
    ticks = [e["pts"] for e in events]
    margin = video.ticks(1000)
    probes = []
    for i, e in enumerate(tuple(events)):
        if (e["result"] != "review" or e["conflicts"] or e.get("passage") or e.get("launch_probe")
                or e.get("projection") or e.get("front_of_rim") or e.get("shot_anchor")
                or e.get("shooter") or e.get("identity") or len(e.get("seeds", ())) != 1
                or any(q["direction"] not in {"unknown", "center"} for q in e.get("pixels", ()))):
            continue
        key, t = e["hoop"], e["pts"]
        h = maps[key]
        if (h["manual"] or not h["competition_ready"] or h.get("conflicts") or h.get("rim_checks")
                or h["epoch"] != e["epoch"] or i and ticks[i-1] >= t-margin
                or i+1 < len(ticks) and ticks[i+1] <= t+margin):
            continue
        trace = None
        if e["channels"] == ["motion"] and e["reason"] in {"weak_observation", "unknown_geometry"}:
            if len(e["path"]) < 5 or e["cross_x"] is None or abs(e["cross_x"]) >= .16:
                continue
            target = e
        elif e["channels"] == ["ball"] and e["reason"] == "no_crossing":
            request = _rolling_request(e, lanes[key].motion, video.base)
            if not request:
                continue
            t, trace = request
            if i+1 < len(ticks) and ticks[i+1] <= t+margin:
                continue
            target = _empty_target(h, maps, t, video)
            if not target:
                continue
            # Keep the optical track in the approach's measured coordinates.
            # A displaced hoop or a zoom makes the comparison invalid.
            seen, current = Box(*e["box"]), Box(*target["box"])
            if seen.distance(current) > .10*seen.w or not .90 < current.w/seen.w < 1.10:
                continue
            target["box"] = list(e["box"])
        else:
            continue
        window = _window(target, h, report, video)
        if not window:
            continue
        _, _, crop, rim = window
        series = _read(tools, video, window, check)
        if not _steady_clock(series):
            continue
        if trace:
            proof = net_fold.measure(series, rim, t, video.base, rolling_seed=e)
            probes.append(dict(hoop=key, pts=t, trace=trace, confirmed=bool(proof)))
        else:
            proof = net_fold.measure(series, rim, t, video.base, tracked=e, deflected=True)
        if not proof:
            continue
        proof.update(crop=list(crop), rim=list(rim), previous=e["reason"])
        if trace:
            _add_fold(events, report["source"], target, trace, proof, video)
        else:
            e.update(result="likely", reason="net_fold", net_fold=proof)
    return probes


def _check_side(e, near, hoop, report, video, tools, check):
    if (hoop["manual"] or len(near) > 2
            or any(p["result"] != "review" or p["conflicts"] or p["hoop"] != e["hoop"]
                   or p["epoch"] != e["epoch"] or p.get("projection") or p.get("front_of_rim")
                   or p.get("launch_probe") or p.get("passage") or p.get("shot_anchor")
                   or p.get("identity") or p.get("shooter") for p in near)):
        return
    path = net_glass._oblique_path(e, video.base)
    if not path:
        return
    previous = next((p for p in near if p is not e), None)
    if previous:
        seeds = previous["seeds"]
        if (previous["reason"] != "no_crossing" or previous["path"] or len(seeds) != 1
                or seeds[0]["channel"] != "ball" or seeds[0].get("track") is None or seeds[0].get("hold")
                or e["channels"] != ["ball"] or len(e["seeds"]) != 1
                or e["seeds"][0].get("track") != seeds[0]["track"]):
            return
    window = _window(e, hoop, report, video)
    if not window:
        return
    _, _, crop, rim = window
    series = _read(tools, video, window, check)
    if not _steady_clock(series):
        return
    proof = net_glass.veiled_side(series, rim, e, video.base, path, previous)
    if proof:
        proof.update(crop=list(crop), rim=list(rim), previous=e["reason"])
        e.update(reason="net_weave", result="likely", net_weave=proof)


def _carried_seeds(e, near, base):
    if (not e.get("path") or e.get("cross_x") is None or any("seeds" not in p for p in near)
            or abs(e["cross_x"]) > .19
            or len(e["path"]) < 6 or any(
                p["result"] != "review" or p["conflicts"] or p["hoop"] != e["hoop"]
                or p["epoch"] != e["epoch"] or any(p.get(k) for k in (
                    "passage", "projection", "net_weave", "net_fold", "launch_probe",
                    "front_of_rim", "shot_anchor", "shooter", "identity", "net_alias_of"))
                or any(q["direction"] not in {"unknown", "center"} for q in p.get("pixels", ()))
                for p in near)):
        return None
    restart = e["reason"] == "unverified_interval"
    if e["reason"] == "competing_ball":
        if (len(near) != 3 or near[1] is not e or e["channels"] or e["seeds"]
                or any(p["path"] or p["reason"] != "no_crossing" or p["channels"] != ["ball"]
                       or len(p["seeds"]) != 1 for p in (near[0], near[-1]))):
            return None
        seeds = [p["seeds"][0] for p in (near[0], near[-1])]
    elif restart:
        if (len(near) != 1 or set(e["channels"]) != {"ball", "gap", "motion"}
                or sorted(a["channel"] for a in e["seeds"]) != ["ball", "gap", "motion"]):
            return None
        seeds = sorted((s for s in e["seeds"] if s["channel"] != "motion"), key=lambda s: s["pts"])
    elif e["reason"] == "no_exit" and len(near) == 1 and e["channels"] == ["ball"]:
        seeds = e["seeds"]
    else:
        return None
    if (len(seeds) != 2 or any(len(s.get("evidence") or ()) != 2 or s.get("hold")
                               or any(len(p) != 5 for p in s["evidence"]) for s in seeds)
            or seeds[0]["channel"] != "ball" or seeds[0].get("track") is None
            or seeds[1]["channel"] != ("gap" if restart else "ball")
            or not restart and seeds[1].get("track") is None):
        return None
    first, approach = seeds[0]["evidence"]
    turn, outlet = seeds[1]["evidence"]
    t = e["pts"]
    if (not first[0] < approach[0] < t < outlet[0] or not turn[0] < outlet[0]
            or not (t-approach[0])*base <= .11 or (outlet[0]-t)*base > .61
            or first[2] > -.70 or approach[2] > -.05 or outlet[2] < .48
            or first[2]+.38 > approach[2] or turn[2]+.27 > outlet[2]
            or any(not .38 < p[3] < .70 or p[4] < .28 for p in (first, approach, turn, outlet))):
        return None
    if (seeds[0]["pts"] != approach[0] or seeds[1]["pts"] != (outlet[0] if restart else turn[0])
            or (t-first[0])*base > .42 or (approach[0]-first[0])*base > .23 or (outlet[0]-turn[0])*base > (.48 if restart else .23)
            or not restart and (turn[0] <= t or not -.12 < turn[2] < .43)):
        return None
    dense = {q[0]: q[1:3] for q in e["path"]}
    if (len(dense) != len(e["path"]) or t not in dense
            or any(not 0 < (b[0]-a[0])*base <= .088 for a, b in zip(e["path"], e["path"][1:]))):
        return None
    if e["reason"] != "competing_ball":
        for u, a, b, *_ in (first, turn):
            if u not in dense or hypot(a-dense[u][0], b-dense[u][1]) > .20:
                return None
    elif abs(first[1]-approach[1]) > 1.12 or first[2] < -2.6:
        return None
    return approach, outlet, restart


def _local_rim(e, h, maps, report, video, restart):
    """Bind only this optical test to measured rim boxes, never extend coverage."""
    t, box = e["pts"], Box(*e["box"])
    lo, hi = t-video.ticks(850), t+video.ticks(970)
    conflict = h.get("first_conflict")
    if (h["manual"] or not h["competition_ready"] or h.get("rim_checks")
            or report.get("motion_intervals") is None or h["epoch"] != e["epoch"]
            or h.get("conflicts") and (h["conflicts"] != 1 or not conflict
                                       or lo <= conflict["pts"] < hi)):
        return None
    obs = [row for row in h.get("observations", ()) if lo <= row[0] < hi]
    if (len(obs) < 3 or obs[0][0] >= t or obs[-1][0] <= t+video.ticks(460)
            or any(not 0 < b[0]-a[0] <= video.ticks(525) for a, b in zip(obs, obs[1:]))):
        return None
    # The bottom of this detection is the hem, so it can lift under
    # load. The iron's top edge, horizontal centre and width stay fixed.
    for row in obs:
        sample = Box(*row[1:])
        under_load = 0 <= (row[0]-t)*video.base <= .44
        if (abs(sample.t-box.t) > .06*box.w or abs(sample.x-box.x) > .08*box.w
                or not .90 < sample.w/box.w < 1.10 or sample.conf < .42
                or not (.54 if under_load else .84) < sample.h/box.h < 1.20):
            return None
    start = lo
    if restart:
        if (obs[0][0] != h["start"] or (t-h["start"])*video.base > .40
                or t >= obs[1][0] or (obs[1][0]-t)*video.base > .22
                or any(p[0] < h["start"] for p in e["path"])):
            return None
        start = obs[1][0]
    if any(other["id"] != h["id"] and other["epoch"] == h["epoch"]
           and other["last"] >= obs[0][0] and other["start"] < hi
           and box.distance(Box(*other["box"])) < 1.65*box.w for other in maps.values()):
        return None
    return start, obs


def _check_carried(e, near, maps, report, video, tools, check):
    anchors = _carried_seeds(e, near, video.base)
    if not anchors:
        return
    approach, outlet, restart = anchors
    hoop = maps[e["hoop"]]
    measured = _local_rim(e, hoop, maps, report, video, restart)
    if not measured:
        return
    start, obs = measured
    window = _window(e, hoop, report, video, local_start=start)
    if not window:
        return
    series = _read(tools, video, window, check)
    if not _steady_clock(series):
        return
    _, _, crop, rim = window
    proof = net_glass.carried_exit(series, rim, e, video.base, approach, outlet, restart=restart)
    if proof:
        if e["reason"] == "competing_ball":
            u, x, y, *_ = near[-1]["seeds"][0]["evidence"][0]
            if not any(v == u and hypot(x-a, y-b) <= .19 for v, a, b, _ in proof["disk"]):
                return
        proof.update(crop=list(crop), rim=list(rim), previous=e["reason"], local_rim=obs,
                     supported=[p["id"] for p in near if p is not e])
        e.update(reason="net_weave", result="likely", net_weave=proof)


def _delayed_release(e, near, maps, video):
    """A measured trail can end on the outside after the net carries the ball."""
    t, base = e["pts"], video.base
    path = e["path"]
    if (len(path) < 10 or maps[e["hoop"]]["manual"]
            or maps[e["hoop"]].get("samples", 0) < 7
            or any(not p.get("seeds") or p["epoch"] != e["epoch"] or p["result"] != "review"
                   or p.get("passage") and (p is not e or e["reason"] != "competing_hoop")
                   or any(p.get(k) for k in (
                       "projection", "launch_probe", "front_of_rim", "shot_anchor",
                       "shooter", "identity", "net_alias_of", "net_fold", "net_weave")) for p in near)
            or not any(u < t and y < -.80 and score > .55 for u, _, y, _, score in path)
            or not any(u > t and y > .85 and score > .55 for u, _, y, _, score in path)
            or any(not .37 < size < .72 for _, _, _, size, _ in path)
            or any(a[0] >= b[0] for a, b in zip(path, path[1:]))):
        return None
    if e["reason"] == "edge_or_side":
        if (len(near) != 1 or e["conflicts"] or e.get("cross_x") is None or abs(e["cross_x"]) > .14
                or e["channels"] != ["ball", "gap"] or len(e.get("pixels", ())) != 2
                or any(p["direction"] != "edge" for p in e["pixels"])
                or sorted(s["channel"] for s in e["seeds"]) != ["ball", "gap"]
                or any((b[0]-a[0])*base > .072 for a, b in zip(path, path[1:]))):
            return None
        seeds = sorted(e["seeds"], key=lambda s: s["channel"])
        alias = None
    else:
        # One auxiliary box may touch the same approach, motion and release.
        # Never dismiss a distinct hoop, or a second dense trajectory.
        own = [p for p in near if p["hoop"] == e["hoop"]]
        if (e["reason"] != "competing_hoop" or len(near) != 4 or len(own) != 3
                or e is not own[0] or [p["channels"] for p in own] != [["ball"], ["motion"], ["ball"]]
                or any(p["reason"] != "competing_hoop" or len(p["seeds"]) != 1
                       or p is not e and p["path"] or not p.get("pixels")
                       or any(z["direction"] != "unknown" for z in p["pixels"]) for p in near)):
            return None
        alias = next(p for p in near if p["hoop"] != e["hoop"])
        side = maps[alias["hoop"]]
        if (side["manual"] or side["samples"] != 1 or side["competition_ready"] or side["conflicts"]
                or side["median_conf"] >= .40 or alias["pts"] != t or alias["channels"] != ["ball"]
                or any(p["conflicts"] != [alias["id"]] for p in own)
                or set(alias["conflicts"]) != {p["id"] for p in own}
                or not t < own[1]["pts"] < own[2]["pts"] or (own[2]["pts"]-t)*base > .32):
            return None
        passage = e.get("passage") or {}
        mesh = passage.get("mesh") or {}
        motion = own[1]["seeds"][0]
        if (passage.get("contact") != t or passage.get("alternate") or passage.get("dwell")
                or passage.get("supporting_record") or passage.get("supporting_records")
                or not mesh.get("relaxation") or mesh.get("lateral") or not mesh.get("peak")
                or path != passage.get("approach", [])+passage.get("exit", [])
                or len(passage.get("exit", ())) < 4 or motion.get("hold")
                or motion["channel"] != "motion" or motion["pts"] != own[1]["pts"]
                or len(motion.get("evidence") or ()) != 3):
            return None
        first_motion, onset, final = motion["evidence"]
        if not (t < first_motion[0] < onset[0] == motion["pts"] < own[2]["pts"]
                < passage["exit"][0][0] <= mesh["peak"][0] <= final[0] <= path[-1][0]
                and (passage["exit"][0][0]-t)*base < .41 and onset[2] > .08 and final[3] > onset[3]):
            return None
        seeds = [p["seeds"][0] for p in (e, own[2])]
    if any(len(s.get("evidence") or ()) != 2 or s.get("hold")
           or any(len(p) != 5 or p[4] < .38 or not .36 < p[3] < .71 for p in s["evidence"]) for s in seeds):
        return None
    first, entry = seeds[0]["evidence"]
    turn, exit_ = seeds[1]["evidence"]
    if (not first[0] < entry[0] <= t < exit_[0] or first[2] >= -.72 or entry[2] >= -.04
            or abs(entry[1]) > .32 or exit_[2] < .25 or (exit_[0]-t)*base > .50
            or not turn[0] < exit_[0] or turn[2]+.30 > exit_[2]
            or (t-first[0])*base > .42 or (t-turn[0])*base > .42
            or seeds[0]["pts"] != entry[0] or seeds[1]["pts"] != (turn[0] if alias else exit_[0])):
        return None
    trace = {u: (x, y) for u, x, y, *_ in path}
    if alias:
        if (entry[0] != t or turn[0] <= t or first[0] >= path[0][0]
                or (path[0][0]-first[0])*base > .05 or abs(first[1]-path[0][1]) > .47
                or not 0 < path[0][2]-first[2] < .65 or exit_[0] not in trace
                or seeds[0].get("track") is None or seeds[1].get("track") in (None, seeds[0]["track"])):
            return None
    elif any(u not in trace or hypot(x-trace[u][0], y-trace[u][1]) > .18 for u, x, y, *_ in (first, turn)):
        return None
    return entry, exit_, turn, alias


def _same_lift(e, alias, disk, video):
    """Reproject both independent small-box samples onto the sole optical path."""
    a, b, w = Box(*e["box"]).rim(video.width, video.height)
    x, y, d = Box(*alias["box"]).rim(video.width, video.height)
    other = alias["seeds"][0]
    rows = other.get("evidence") or ()
    if (not .40*w < d < .72*w or hypot(a-x, b-y) > .45*w or len(rows) != 2
            or other["channel"] != "ball" or other["pts"] != e["pts"] or other.get("hold")
            or rows[0][0] != e["pts"] or not .07 < (rows[1][0]-rows[0][0])*video.base < .22):
        return None
    shared = []
    for u, i, j, size, score in rows:
        if u not in disk or score < .40 or not .40*w < size*d < .66*w:
            return None
        px, py = (x+d*i-a)/w, (y+d*j-b)/w
        gap = hypot(px-disk[u][0], py-disk[u][1])
        if gap > .14:
            return None
        shared.append([u, round(gap*w, 3), round(size*d, 3)])
    return dict(alias=alias["id"], shared=shared)


def _check_delayed(e, near, maps, report, video, tools, check):
    anchors = _delayed_release(e, near, maps, video)
    if not anchors:
        return
    entry, exit_, turn, alias = anchors
    window = _window(e, maps[e["hoop"]], report, video)
    if not window:
        return
    series = _read(tools, video, window, check)
    if not _steady_clock(series):
        return
    _, _, crop, rim = window
    proof = net_glass.carried_exit(series, rim, e, video.base, entry, exit_)
    if not proof or len(proof["threads"]) < 3:
        return
    if alias:
        disk = {u: (x, y) for u, x, y, _ in proof["disk"]}
        u, x, y, *_ = turn
        projection = _same_lift(e, alias, disk, video)
        if (not projection or u not in disk or hypot(x-disk[u][0], y-disk[u][1]) > .17
                or any(q[0] not in disk for q in e["path"] if entry[0] < q[0] < exit_[0])):
            return
        e["projection"] = projection
        proof["companions"] = [p["id"] for p in near if p is not e and p is not alias]
        for p in near:
            if p is not e:
                p["net_alias_of"] = e["id"]
    proof.update(crop=list(crop), rim=list(rim), previous=e["reason"])
    e.update(reason="net_weave", result="likely", net_weave=proof)


def _drawn_seeds(e, near, hoop, base):
    if (hoop["manual"] or not hoop["competition_ready"] or hoop.get("rim_checks") or hoop.get("conflicts")
            or e["epoch"] != hoop["epoch"] or len(near) not in (1, 2) or near[-1] is not e
            or any(p["epoch"] != e["epoch"] or p["hoop"] != e["hoop"] or p["conflicts"]
                   or p["result"] != "review" or p["channels"] != ["ball"]
                   or any(p.get(k) for k in ("projection", "shot_anchor", "identity", "shooter", "passage",
                                              "front_of_rim", "net_alias_of", "net_fold", "net_weave", "launch_probe"))
                   or any(z["direction"] != "unknown" for z in p["pixels"]) for p in near)):
        return None
    prev = near[0]
    first = prev is not e
    if first:
        if (not .26 < (e["pts"]-prev["pts"])*base < .62 or any(p["reason"] != "no_crossing" or p["path"] or len(p["seeds"]) != 1
                       or p["pts"] != p["seeds"][0]["pts"] for p in near)):
            return None
        left, right = Box(*prev["box"]), Box(*e["box"])
        if left.distance(right) > .12*left.w or not .87 < right.w/left.w < 1.13:
            return None
    elif (e["reason"] != "edge_or_side" or len(e["seeds"]) != 2 or len(e["path"]) < 12
          or not _incoming(e, base) or abs(e["cross_x"]) > .25):
        return None
    seeds = [s for p in near for s in p["seeds"]]
    if (any(s["channel"] != "ball" or s.get("track") is None or s.get("hold")
            or len(s["evidence"]) != 2 for s in seeds) or seeds[0]["track"] == seeds[1]["track"]):
        return None
    (p, q), (r, s) = [k["evidence"] for k in seeds]
    arrival = p if first else q
    if (not p[0] < q[0] < r[0] < s[0] or not q[0] < e["pts"] <= r[0]
            or not .14 <= (e["pts"]-arrival[0])*base < .74
            or not .06 < (s[0]-r[0])*base < .23 or not .06 < (q[0]-p[0])*base < .23
            or not -.87 < arrival[2] < -.41 or abs(arrival[1]) > .38 or q[2]-p[2] < .17
            or not .17 < r[2] < .57 or not .23 < abs(r[1]) < .78 or r[1]*s[1] < 0
            or s[2]-r[2] < .14 or not .50 <= s[2] <= 1.14
            or any(not .39 < z[3] < .71 or z[4] < .52 for z in (p, q, r, s))):
        return None
    return arrival, [r, s]


def _check_drawn(e, near, hoop, report, video, tools, check):
    pair = _drawn_seeds(e, near, hoop, video.base)
    if not pair:
        return
    window = _window(e, hoop, report, video)
    if not window:
        return
    series = _read(tools, video, window, check)
    if not _steady_clock(series):
        return
    _, _, crop, rim = window
    proof = net_glass.drawn_exit(series, rim, e["pts"], video.base, *pair, e["path"])
    if proof:
        proof.update(crop=list(crop), rim=list(rim), previous=e["reason"])
        if near[0] is not e:
            proof["approach_id"] = near[0]["id"]
            near[0]["net_alias_of"] = e["id"]
        e.update(result="likely", reason="net_weave", net_weave=proof)


def _pull_request(e, near, h, base):
    """One unresolved motion; allow ball-only fragments, never competing tracks."""
    if (e["reason"] not in {"motion_only", "central_motion", "weak_observation", "gap_or_reversal", "no_exit"}
            or e["result"] != "review" or "motion" not in e["channels"] or not 1 <= len(near) <= 3
            or h["manual"] or h["epoch"] != e["epoch"] or not h["competition_ready"]
            or h.get("rim_checks") or h.get("conflicts")
            or any(q["result"] != "review" or q["epoch"] != e["epoch"] or q["hoop"] != e["hoop"]
                   or q["conflicts"] or any(q.get(k) for k in ("passage", "front_of_rim", "net_alias_of",
                       "net_weave", "net_fold", "projection", "launch_probe", "shot_anchor", "shooter", "identity",
                       "clear_net")) or not q.get("pixels") or not q.get("seeds")
                   or any(p["direction"] not in {"center", "unknown"} for p in q["pixels"]) for q in near)):
        return False
    if e["path"] and (e["cross_x"] is None or abs(e["cross_x"]) > .25 or len(e["path"]) < 6):
        return False
    if sum(s["channel"] == "motion" for s in e["seeds"]) != 1:
        return False
    other = [q for q in near if q is not e]
    if len(other) == 2 and not other[0]["pts"] < e["pts"] < other[-1]["pts"]:
        return False
    for q in other:
        if (q["reason"] not in {"central_motion", "no_crossing"} or q["path"]
                or q["channels"] != ["ball"] or len(q["seeds"]) != 1 or q["seeds"][0].get("hold")
                or q["seeds"][0].get("track") is None or len(q["seeds"][0]["evidence"]) != 2
                or not -.74 <= (q["pts"]-e["pts"])*base <= .20):
            return False
        a, b = Box(*q["box"]), Box(*e["box"])
        if not .86 < a.w/b.w < 1.14 or a.distance(b) > .15*b.w:
            return False
    return True


def _same_pull(e, q, proof, rim, base):
    """Attach only the observed approach or outlet. No proximity-only merging."""
    a, b = q["seeds"][0]["evidence"]
    offset = (proof["lip"]-rim[1])/rim[2]
    if not .035 < (b[0]-a[0])*base < .20 or b[2] <= a[2] or max(a[4], b[4]) < .51:
        return False
    if q["pts"] < e["pts"]:
        points = {u: (x, y+offset) for u, x, y in proof["above"]}
        strong = [p for p in (a, b) if p[4] >= .51 and p[0] in points]
        if any(hypot(points[p[0]][0]-p[1], points[p[0]][1]-p[2]) >= .19 for p in strong):
            return False
        matches = [p for p in strong if abs(p[1]) < .50]
        return (a[2] < -.30 and b[2] < .12 and b[0] <= proof["iron"][0]
                and len(matches) >= 1 and any(p[0] in proof["approach_pts"] for p in matches))
    first, x, y, _ = proof["exit"][0]
    return (a[0] >= proof["iron"][0] and .13 < a[2] < b[2] and .04 < b[2]-a[2] < .51
            and abs(a[1]) < .33 and abs(b[1]) < .33 and abs(b[1]-a[1]) < .15
            and 0 < (first-b[0])*base < .065 and hypot(b[1]-x, b[2]-y-offset) < .20)


def _check_pull(e, near, h, report, video, tools, check):
    if not _pull_request(e, near, h, video.base):
        return
    window = _window(e, h, report, video)
    if not window:
        return
    _, _, crop, rim = window
    series = _read(tools, video, window, check)
    if not _steady_clock(series):
        return
    others = [q for q in near if q is not e]
    proof = net_fold.measure(series, rim, e["pts"], video.base, tracked=e, tighten=True, related=others)
    if not proof or any(not _same_pull(e, q, proof, rim, video.base) for q in others):
        return
    proof.update(crop=list(crop), rim=list(rim), previous=e["reason"])
    if others:
        proof["companions"] = [q["id"] for q in others]
        proof["shared"] = [min(q["pts"] for q in near), max(q["pts"] for q in near)]
        for q in others:
            q["net_alias_of"] = e["id"]
    e.update(reason="net_fold", result="likely", net_fold=proof)


def _relock_request(e, near, maps, report, video):
    """Only a short dropout after a measured, unresolved descent."""
    hoop, t = maps[e["hoop"]], e["pts"]
    if (e["reason"] != "no_exit" or e["result"] != "review" or not video.square
            or hoop["manual"] or hoop["epoch"] != e["epoch"] or not hoop["competition_ready"]
            or not hoop.get("observations") or not 0 < (t-hoop["last"])*video.base <= .55
            or not e.get("path") or len(e["path"]) < 7
            or e.get("cross_x") is None or abs(e["cross_x"]) > .25
            or e["channels"] not in (["ball"], ["ball", "gap"])
            or not 1 <= len(near) <= 3 or near[-1] is not e):
        return None
    for p in near:
        if (p["epoch"] != e["epoch"] or p["hoop"] != e["hoop"] or p["result"] != "review"
                or p["conflicts"] or not p.get("seeds") or not p.get("pixels")
                or any(z["direction"] != "unknown" for z in p["pixels"])
                or any(p.get(k) for k in ("projection", "net_alias_of", "front_of_rim", "passage",
                       "launch_probe", "net_weave", "net_fold", "shot_anchor", "shooter", "identity", "clear_net"))):
            return None
    seeds = e["seeds"]
    if (sorted(q["channel"] for q in seeds) != e["channels"]
            or any(q.get("hold") or len(q.get("evidence") or ()) != 2 for q in seeds)):
        return None
    ball = next(q for q in seeds if q["channel"] == "ball")
    if ball.get("track") is None or not e["path"][0][0] <= ball["pts"] <= t:
        return None
    locations = {p[0]: p[1:3] for p in e["path"]}
    for q in seeds:
        a, b = q["evidence"]
        if (len(a) != 5 or len(b) != 5 or b[0] != q["pts"] or not a[0] < b[0]
                or b[0] not in locations or b[2] <= a[2] or max(a[4], b[4]) < .50):
            return None
        for u, x, y, *_ in (a, b):
            if u in locations and hypot(x-locations[u][0], y-locations[u][1]) > .20:
                return None
    earlier = None
    if len(near) > 1:
        earlier = near[0]
        # Require both the detector's track and the independent optical bridge.
        # Earlier signals remain distinct and are never relabelled or hidden.
        if (earlier["reason"] != "no_crossing" or earlier["channels"] != ["ball"]
                or earlier["path"] or len(earlier["seeds"]) != 1
                or earlier["seeds"][0].get("track") != ball["track"]
                or earlier["seeds"][0].get("hold") or len(earlier["seeds"][0].get("evidence") or ()) != 2):
            return None
        if len(near) == 3:
            pulse = near[1]
            if (pulse["reason"] != "motion_only" or pulse["channels"] != ["motion"]
                    or pulse["path"] or len(pulse["seeds"]) != 1
                    or not earlier["pts"] < pulse["pts"] < e["path"][0][0]):
                return None
    split = _reacquired(e, hoop, maps, report, video, raised=True)
    if not split:
        return None
    tail, successor = split
    window = _window(e, hoop, report, video, tail=tail)
    if not window:
        return None
    return window, successor, tail, earlier


def _check_relock(e, near, maps, report, video, tools, check):
    request = _relock_request(e, near, maps, report, video)
    if not request:
        return
    window, successor, tail, earlier = request
    _, _, crop, rim = window
    series = _read(tools, video, window, check)
    if not _steady_clock(series):
        return
    proof = net_glass.woven_relock(series, rim, e, video.base, earlier)
    if proof:
        proof.update(crop=list(crop), rim=list(rim), previous=e["reason"],
                     lock_end=tail, successor=successor)
        e.update(result="likely", reason="net_weave", net_weave=proof)
