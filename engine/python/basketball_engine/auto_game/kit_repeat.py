"""Local anonymous pair suggestions across distinct palm-release tracks.

No finding is used to change shot status, attach a name, auto-approve a
clip or infer portrait positions inside a loss. No shirt chip is stored.
"""
from __future__ import annotations

from fractions import Fraction
from math import dist
from statistics import median

from . import kit_exposure, kit_motion, kit_texture, kit_turn, shirt_path
from .media import frames
from .shirt_flow import Panel
from .vision import is_repeat


def _anchor(e):
    s, ident = e["shooter"], e["identity"]
    r, detail = s.get("release"), s.get("reach")
    if (not r or r.get("method") != "palm_lift" or not detail or e["result"] != "likely"
            or e["reason"] != "observed_descent" or not e.get("path") or e["conflicts"]
            or ident.get("group") is not None or ident["reason"] != "unclear_kit"
            or s["reason"] != "suggested" or s.get("print_conflict") or s.get("alternatives")
            or s.get("diagnostics", {}).get("competing_ball") or s.get("batch") is None):
        return None
    points, period = detail["source_balls"], Fraction(*detail["period"])
    stamps = [*r["coupled"], r["pts"], *r["departed"]]
    views = {v["pts"]: tuple(v["center"]) for v in detail["views"]}
    if (len(views) != 5 or len(detail["views"]) != 5 or list(views) != stamps or stamps != sorted(stamps)
            or stamps[2] != r["pts"] or [p[0] for p in points] != stamps
            or not all(v.get("source") for v in detail["views"][2:])
            or not .023 <= period <= .043 or not 24 <= detail["size"] <= 62):
        return None
    panel = Panel(*views[r["pts"]], detail["size"])
    return shirt_path.Anchor(e, r["pts"], panel, views, period)


def _measured(anchor, rows):
    # Verify only observed bodies at and after separation. The low
    # confidence tail can veto a match but never supplies a new anchor.
    for pose in anchor.event["shooter"]["reach"]["views"][2:]:
        t = pose["pts"]
        row = rows.get(t, [])
        chosen = [v for v in row if v.person.box.rounded() == pose["source"]]
        if len(chosen) != 1:
            return False
        v, = chosen
        center = tuple(x/2 for x in pose["center"])
        if (v.occluder or not v.opponent or dist(v.center, center) > .46*anchor.panel.d
                or v.box.conf < (.45 if t == anchor.pts else .24)
                or (t == anchor.pts and not v.printed)
                or any(w.opponent for w in row if w is not v)):
            return False
    return True


def _target(left, right):
    if not left or not right:
        return None
    hue = left[0]
    offsets = [(h-hue+90) % 180-90 for h in left+right]
    if max(offsets)-min(offsets) > 8:
        return None
    return float((hue+median(offsets)) % 180)


def _rows(tools, video, a, b, scenes, target, check):
    lookup = {s.pts: s for s in scenes}
    rows, prior, last = [], None, None
    for f in frames(tools, video, a.pts, max(b.views)+1, width=video.width//2):
        check()
        if prior is None:
            if f.pts != a.pts:
                return None
        elif (f.pts-last)*video.base != a.period or is_repeat(prior, f.image):
            return None
        prior, last = f.image, f.pts
        s = lookup.get(f.pts)
        if s is None:
            continue
        row = [v for p in s.people
               if (v := kit_texture.read(f.image, p, p.box.scale(.5, .5), f.pts, target))]
        rows.append((s, row))
    if (last != max(b.views) or len(lookup) != len(scenes) or
            [s.pts for s, _ in rows] != [s.pts for s in scenes]):
        return None
    return rows


def _proof(rows, a, b, tools, video, bursts, target, check):
    base = video.base
    at = {s.pts: row for s, row in rows}
    if not all(_measured(p, at) for p in (a, b)):
        return None
    rows = [(s, row) for s, row in rows if s.pts <= b.pts]
    marks = [v for _, row in rows for v in row if v.printed]
    if not marks:
        return None
    for anchor, v in ((a, marks[0]), (b, marks[-1])):
        source = anchor.event["shooter"]["reach"]["views"][2]["source"]
        if (v.pts != anchor.pts or v.person.box.rounded() != source or
                dist(v.center, (anchor.panel.x/2, anchor.panel.y/2)) > .46*anchor.panel.d):
            return None
    motion = kit_motion.verify(rows, marks, base, check)
    if not motion:
        return None
    stamps = [kit_exposure.exposed(p, burst, marks, target) for p, burst in zip((a, b), bursts)]
    if any(z is None for z in stamps):
        return None
    texture = kit_texture.confirm(marks, base, check, *stamps)
    if not texture:
        return None
    evidence, turns = motion
    checks = []
    for part in turns:
        walk = kit_turn.verify(tools, video, part, a.period, check)
        if not walk:
            return None
        checks.append(walk)
    return dict(start=a.pts, end=b.pts, exposure_pts=[list(item.images) for item in bursts],
                printed=[v.pts for v in marks], turns=checks, **evidence, **texture)


def assign(game, tools, video, scopes, fill, check):
    if (len(scopes) < 2 or video.width % 2 or video.height % 2 or not 640 <= video.width <= 4096):
        return
    palm_locks = {}
    for a, b in shirt_path._pairs(game, video.base, select=_anchor, palm_locks=palm_locks):
        first, second = a.event["id"], b.event["id"]
        if first not in scopes or second not in scopes:
            continue
        key = "g-"+first
        if any(e["identity"].get("group") == key for e in game["events"]):
            continue
        history, head = scopes[first]
        _, tail = scopes[second]
        if (not head or not tail or (tail[0].pts-head[-1].pts)*video.base <= a.period
                or any(v.pts not in {s.pts for s in batch} for v, batch in ((a, head), (b, tail))) or
                any((y-x)*video.base != a.period for p in (a, b)
                    for x, y in zip(p.views, list(p.views)[1:]))):
            continue
        left = kit_exposure.burst(tools, video, a, False, check)
        if not left:
            continue
        right = kit_exposure.burst(tools, video, b, True, check)
        if not right:
            continue
        target = _target(left.hues, right.hues)
        if target is None:
            continue
        repeats = []
        # Choose an integer number of source frames, never rounding
        # the time threshold up to the next frame (e.g. at 25 fps).
        stride = max(1, int(.105/a.period))
        interval = int(1000*stride*a.period)
        during = fill(history, head[-1].pts+1, tail[0].pts, repeats, interval)
        if not during or repeats:
            continue
        scenes = [s for s in head+during+tail if a.pts <= s.pts <= max(b.views)]
        if (not scenes or scenes[0].pts != a.pts or scenes[-1].pts != max(b.views)
                or any(not 0 < (v.pts-u.pts)*video.base <= .113 for u, v in zip(scenes, scenes[1:]))):
            continue
        rows = _rows(tools, video, a, b, scenes, target, check)
        if not rows:
            continue
        proof = _proof(rows, a, b, tools, video, (left, right), target, check)
        if not proof:
            continue
        if (first, second) in palm_locks:
            proof["stationary"] = palm_locks[first, second]
        a.event["shooter"]["kit_repeat"] = dict(peer=second, **proof)
        b.event["shooter"]["kit_repeat"] = dict(peer=first, origin=first)
        for e in (a.event, b.event):
            e["identity"] = dict(group=key, reason="multi_frame")
