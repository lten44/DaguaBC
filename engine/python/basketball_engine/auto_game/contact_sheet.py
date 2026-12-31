"""Same-recording visual comparison. A thumbnail is never an identity decision."""
from __future__ import annotations

import base64
from bisect import bisect_left
from math import isfinite

import cv2

from .media import InputError, frames


def cards(rows, baskets, disputed, legacy, *, prefixes=None, neighbors=None, kit_sets=None, kit_views=None,
          spans=None, companions=None):
    """Intersect the primary-basket replay with each individual shot's safe interval."""
    if not baskets or legacy:
        return []
    by_id = {row["id"]: row for row in rows}
    # Include other players and *unassigned* shots. Their presence must not be
    # hidden merely because a group was suggested or another name was entered.
    guards = [row for row in rows if row["verdict"] == "keep" or (
        row["result"] != "outside" and (row["pathCount"] or row["reason"] != "no_crossing"))]
    times = sorted(row["ms"] for row in guards)
    spans = spans or {}
    measured = [(row["ms"], *spans[row["id"]]) for row in guards if row["id"] in spans]
    result = []
    for cue in baskets["cues"]:
        row = by_id[cue["id"]]
        shot = row["release"]
        # Only a primary cue already validated by basket_preview can use
        # the verified pre-loss interval. A check cue never qualifies.
        prefix = (prefixes or {}).get(row.get("hoop"))
        earlier = bool(prefix and baskets.get("includesPrefix") and baskets.get("scope") == "suggested"
                       and row["scope"] == "choose" and prefix["start"] <= row["pts"] < prefix["end"])
        if (not shot or row["conflicts"] or (not earlier and row["scope"] not in {"target", "suggested"})
                or row["result"] != "likely" or row["phase"] not in {"unknown", "match"}
                or row["verdict"] != "pending" or row["group"] in disputed
                or row["aim"] is not None or row["corrected"] and not row["name"]):
            continue
        t = row["ms"]
        lo, hi = cue["start"], cue["end"]
        j = bisect_left(times, t)
        if j == len(times) or times[j] != t:
            continue
        following = j+1
        pulse = (companions or {}).get(row["id"])
        if pulse and following < len(times) and times[following] == by_id[pulse]["ms"]:
            following += 1
        if (j and t-times[j-1] < 160) or (following < len(times) and times[following]-t < 160):
            continue
        if j:
            lo = max(lo, (times[j-1]+t)//2)
        if following < len(times):
            hi = min(hi, (times[following]+t)//2)
        # Midpoints alone cannot separate a long roll from a quick put-back.
        for at, start, stop in measured:
            if at < t:
                lo = max(lo, stop+1)
            elif at > t:
                hi = min(hi, start)
        first, last = spans.get(row["id"], (t, t))
        if lo <= first <= t <= last < hi and lo+1 < shot["ms"] < t < hi-1 and hi-lo >= 250:
            card = dict(id=row["id"], pts=shot["pts"], start=lo, end=hi)
            if earlier:
                card["beforeLoss"] = True
            result.append(card)
    # Filter again after edits and target changes. A suggestion is only a
    # display order among currently nameable cards; never select on its behalf.
    available = {p["id"] for p in result if not by_id[p["id"]]["name"]
                 and not by_id[p["id"]].get("printConflict")}
    for card in result:
        key = card["id"]
        if key in available:
            similar = [uid for uid in (neighbors or {}).get(key, ()) if uid in available and uid != key
                       and by_id[uid]["epoch"] == by_id[key]["epoch"]]
            if similar:
                card["similar"] = similar
    # Re-check the entire set after every edit. Never extend a decision or
    # substitute a new peer when one member becomes disputed or named.
    comparable = {key for key in available if not by_id[key].get("group")
                  and by_id[key].get("identity") == "unpaired"
                  and by_id[key].get("shooter") == "suggested"}
    index = {c["id"]: c for c in result}
    comparable = {k for k in comparable if (kit_views or {}).get(k)
                  and index[k]["start"] < kit_views[k][0] <= kit_views[k][1] < index[k]["end"]-1}
    for cluster in kit_sets or ():
        if (3 <= len(cluster) <= 6 and set(cluster) <= comparable
                and len({by_id[k]["epoch"] for k in cluster}) == len(cluster)):
            for k in cluster:
                index[k]["kitPts"] = kit_views[k][2]
                index[k]["kitPeers"] = [peer for peer in cluster if peer != k]
    return result


def selection(review, ids, *, reading=False):
    """Do not accept a caller-supplied timestamp, crop or stale page."""
    if (not isinstance(ids, list) or not 1 <= len(ids) <= (3 if reading else 256)
            or not all(isinstance(k, str) for k in ids) or len(set(ids)) != len(ids)):
        raise InputError("请选择当前对照页中的出手。")
    allowed = {p["id"]: p for p in review.view()["playerCards"]}
    if not all(k in allowed and not review.decision(k).name for k in ids):
        raise InputError("出手记录已变化，请重新打开球员对照。")
    return [allowed[k] for k in ids]


def _area(video, event):
    # Some verified positions describe only a sleeve. Give it sufficient
    # context to see the defender, the ball and the player's landing.
    box = event["shooter"]["release"]["box"]
    goal = event["box"]
    if not all(isinstance(b, (list, tuple)) and len(b) >= 4 and all(
            type(u) in (float, int) and isfinite(u) for u in b[:4]) for b in (box, goal)):
        raise InputError("缺少可核对的出手位置。")
    l, top, right, bottom = box[:4]
    rim = goal[2]-goal[0]
    if not (0 <= l < right <= video.width and 0 <= top < bottom <= video.height and 0 < rim <= video.width):
        raise InputError("出手位置超出原始画面。")
    h = max(bottom-top, 5.5*rim)
    x = (l+right)/2
    y = (top+bottom)/2 + (.20*h if bottom-top <= 3.5*rim else 0)
    height = min(video.height, round(video.width/.84), max(64, round(h*1.56)))
    width = min(video.width, round(height*.84))
    return (max(0, min(video.width-width, round(x-width/2))),
            max(0, min(video.height-height, round(y-.54*height))), width, height)


def kit_view(video, event):
    """Use only an actual clothing sample within the original release crop."""
    shot = event["shooter"]
    refs = set(shot.get("references") or ())
    release = shot.get("release")
    if not release or len(refs) < 6:
        return None
    t = release["pts"]
    left, top, width, height = _area(video, event)
    fits = []
    for sample in shot.get("appearance", ()):
        p = sample["pts"]
        l, y, r, bottom = sample["box"][:4]
        if (p in refs and p != t and abs(p-t) <= video.ticks(500)
                and left <= l < r <= left+width and top <= y < bottom <= top+height):
            fits.append(p)
    if not fits:
        return None
    ownership = shot.get("ownership") or {}
    ticks = refs.union(ownership.get("hold", ()), ownership.get("away", ()),
                       release.get("coupled", ()), release.get("departed", ()))
    stamp = min(fits, key=lambda p: (abs(p-t-video.ticks(140)), p))
    return video.relative_ms(min(ticks)), video.relative_ms(max(ticks)), stamp


def _image(frame):
    ok, data = cv2.imencode(".jpg", frame.image, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise InputError("暂时无法读取出手画面。")
    return dict(pts=frame.pts, jpeg=base64.b64encode(data).decode("ascii"))


def read(tools, review, card):
    """One narrow seek. Keep actual source PTS, even with variable cadence."""
    event = review.decision(card["id"]).event
    v, t = review.video, card["pts"]
    lo = max(review.lo, v.start+v.ticks(card["start"]+1), t-v.ticks(210))
    hi = min(review.hi, v.start+v.ticks(card["end"]-1), t+v.ticks(210)+1)
    if not lo <= t < hi:
        raise InputError("出手不在可查看的片段内。")
    sample = card.get("kitPts")
    before = after = current = clothing = None
    start, end = lo, hi
    if sample is not None:
        if (not review.lo <= sample < review.hi or abs(sample-t) > v.ticks(500)
                or sample not in event["shooter"].get("references", ())
                or not card["start"] < v.relative_ms(sample) < card["end"]-1):
            raise InputError("衣着参照已变化，请重新打开球员对照。")
        lo, hi = min(lo, sample), max(hi, sample+1)
    gap = v.ticks(140)
    for frame in frames(tools, v, lo, hi, width=288, crop=_area(v, event)):
        if frame.pts == sample:
            clothing = frame
        if not start <= frame.pts < end:
            continue
        if frame.pts == t:
            current = frame
        elif frame.pts < t and (before is None or abs(frame.pts-t+gap) < abs(before.pts-t+gap)):
            before = frame
        elif frame.pts > t and (after is None or abs(frame.pts-t-gap) < abs(after.pts-t-gap)):
            after = frame
    if current is None:
        raise InputError("找不到原始出手帧，请逐球回看。")
    images = dict(id=event["id"], at=_image(current), before=_image(before) if before else None,
                  after=_image(after) if after else None)
    if sample is not None:
        if clothing is None:
            raise InputError("缺少原始衣着参照帧，请逐球回看。")
        images["kit"] = _image(clothing)
    return images
