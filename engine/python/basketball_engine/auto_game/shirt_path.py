"""Direct anonymous pair suggestions for two independently verified lifts.

This path never changes a release, promotes an outcome, assigns a name, or
extends a pre-existing group. Movement through every exposure is required.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import dist
from statistics import median

from . import kit_link, release_check, shirt_flow
from .media import Tools, Video, frames
from .shirt_flow import Panel, Tile
from .time_guard import stationary
from .vision import is_repeat


@dataclass(frozen=True)
class Anchor:
    event: dict
    pts: int
    panel: Panel
    views: dict[int, tuple[float, float]]
    period: Fraction


@dataclass(frozen=True)
class Region:
    crop: tuple[int, int, int, int]
    step: int
    top: int
    bottom: int

    @property
    def width(self):
        return self.crop[2]//self.step

    def small(self, p: Panel) -> Panel:
        return Panel((p.x-self.crop[0])/self.step, (p.y-self.crop[1])/self.step-self.top, p.d/self.step)

    def native(self, p: Panel) -> Panel:
        return Panel(self.crop[0]+p.x*self.step, self.crop[1]+(p.y+self.top)*self.step, p.d*self.step)


def _anchor(e: dict) -> Anchor | None:
    s, ident = e["shooter"], e["identity"]
    r, detail = s.get("release"), s.get("reach")
    if (not r or r.get("method") not in ("distant_sleeve", "guided_lift") or not detail
            or e["result"] != "likely" or not e.get("passage") or not e.get("path") or e["conflicts"]
            or ident.get("group") is not None or ident["reason"] != "unclear_kit"
            or s["reason"] != "suggested" or s.get("print_conflict") or s.get("alternatives")
            or s.get("diagnostics", {}).get("competing_ball") or s.get("batch") is None):
        return None
    points = detail["source_balls"]
    times = [*r["coupled"], r["pts"], *r["departed"]]
    views = {q["pts"]: tuple(q["center"]) for q in detail["views"]}
    if (len(views) != 6 or list(views) != times or times != sorted(times)
            or [p[0] for p in points] != times or len(detail["overlap"]) < 2):
        return None
    panel = Panel(*views[r["pts"]], median(p[3] for p in points))
    return Anchor(e, r["pts"], panel, views, Fraction(*detail["period"]))


def _registered_palm(game, hoop, anchor, base):
    """Recheck the exact measured batch, including both sides of the release."""
    s = anchor.event["shooter"]
    lock = s["reach"].get("stationary")
    if (s["release"].get("method") != "palm_lift" or not isinstance(lock, dict)
            or not all(type(lock.get(key)) is int for key in ("start", "end"))):
        return False
    margin = round(.35/base)
    start, end = lock["start"]+margin, lock["end"]-margin
    return (start <= min(anchor.views) and end >= max(max(anchor.views), anchor.event["pts"])
            and stationary(game, hoop, start, end, base) == lock)


def _pairs(game: dict, base: Fraction, *, select=_anchor, palm_locks=None):
    events = sorted(game["events"], key=lambda e: (e["pts"], e["id"]))
    slots = [select(e) for e in events]
    hoops = {(h["epoch"], h["id"]): h for h in game.get("hoops", ())
             if h.get("competition_ready") and not h.get("conflicts") and not h.get("rim_checks")}
    # Compute components before any assignment. U-V-W stays ungrouped even
    # if the first edge tested is successful in isolation.
    candidates, used = [], set()
    for i, (a, b) in enumerate(zip(slots, slots[1:])):
        if not a or not b or not 3 <= (b.pts-a.pts)*base <= 15:
            continue
        p, q = a.event, b.event
        key = (p["epoch"], p["hoop"])
        if (key not in hoops or key != (q["epoch"], q["hoop"])
                or p["shooter"]["batch"] == q["shooter"]["batch"] or a.period != b.period
                or not kit_link.covered(game, key, min(a.views), q["pts"])):
            continue
        if key[0] in game.get("moving_epochs", ()):
            if select is _anchor:
                if (not all(e["shooter"]["reach"].get("stationary") for e in (p, q))
                        or not stationary(game, hoops[key], min(a.views), q["pts"], base)):
                    continue
            else:
                if palm_locks is None or not all(_registered_palm(game, hoops[key], x, base) for x in (a, b)):
                    continue
                # Neither two steady endpoints nor a shared camera epoch proves
                # that there was no edit or move in the intervening footage.
                lock = stationary(game, hoops[key], min(a.views), max(q["pts"], max(b.views)), base)
                if not lock:
                    continue
                palm_locks[p["id"], q["id"]] = lock
        candidates.append(i)
        if len(candidates) >= 2 and candidates[-2] == i-1:
            used.update((i-1, i))
    for i in candidates:
        if i not in used:
            yield slots[i], slots[i+1]


def _region(video: Video, a: Anchor, b: Anchor) -> Region | None:
    d = max(a.panel.d, b.panel.d)
    step = max(1, round(d/27))
    if min(a.panel.d, b.panel.d)/step < 16 or d/step > 32:
        return None

    def bounds(axis, before, after, limit):
        lo, hi = sorted((a.panel[axis], b.panel[axis]))
        unit = 2*step
        return max(0, unit*round((lo-before*d)/unit)), min(limit//unit*unit, unit*round((hi+after*d)/unit))

    x0, x1 = bounds(0, 7, 7, video.width)
    y0, y1 = bounds(1, 4, 9, video.height)
    top = max(0, 2*int((min(a.panel.y, b.panel.y)-y0-2*d)/(2*step)))
    bottom = min((y1-y0)//step, round((max(a.panel.y, b.panel.y)-y0+4.75*d)/step))
    region = Region((x0, y0, x1-x0, y1-y0), step, top, bottom)
    count = 1+round((b.pts-a.pts)*video.base/a.period)
    if (not 64 <= region.width <= 1536 or not 64 <= bottom-top <= 480
            or region.width*(bottom-top)*count*2 > 120*1024**2):
        return None
    return region


def _decode(tools: Tools, video: Video, a: Anchor, b: Anchor, region: Region, check):
    images, stamps, repeated = [], [], []
    last = None
    for f in frames(tools, video, a.pts, b.pts+1, crop=region.crop, width=region.width):
        check()
        if last is not None and is_repeat(last, f.image):
            repeated.append(f.pts)
            continue
        last = f.image
        if (len(images)+1)*(region.bottom-region.top)*region.width*2 > 120*1024**2:
            return None
        images.append(shirt_flow.tile(last[region.top:region.bottom]))
        stamps.append(f.pts)
    return images, stamps, repeated


def _verify(images: list[Tile], stamps: list[int], repeated: list[int], base: Fraction,
            region: Region, a: Anchor, b: Anchor, check) -> dict | None:
    if (len(images) != len(stamps) or len(stamps) < 30 or stamps[0] != a.pts or stamps[-1] != b.pts
            or any(s >= t for s, t in zip(stamps, stamps[1:])) or a.period != b.period
            or any(t <= a.pts or t >= b.pts for t in repeated)
            or release_check._clock(stamps, repeated, base) != a.period):
        return None
    # Verify both sides of the hand-off from independently measured shirt
    # panels near each release, not merely the two predicted endpoints.
    anchors = {t: (center, k.panel.d) for k in (a, b) for t, center in k.views.items() if a.pts <= t <= b.pts}
    if not anchors.keys() <= set(stamps) or not shirt_flow.foreground(images):
        return None
    forward = shirt_flow.walk(images, region.small(a.panel), check)
    if not forward:
        return None
    backward = shirt_flow.walk(images[::-1], region.small(b.panel), check)
    if len(stamps) != len(backward) or len(stamps) != len(forward):
        return None
    path, error = [], 0.
    for t, left, right in zip(stamps, forward, reversed(backward)):
        p, q = region.native(left.panel), region.native(right.panel)
        size = min(p.d, q.d)
        error = max(error, dist(p[:2], q[:2])/size)
        if error > .45 or max(p.d, q.d) > 1.4*size:
            return None
        if t in anchors:
            center, diameter = anchors[t]
            if any(dist(r[:2], center) > .4*min(diameter, r.d) for r in (p, q)):
                return None
        path.append([t, *[round(v, 2) for v in p], *[round(v, 2) for v in q]])
    all_steps = forward+backward
    return dict(start=a.pts, end=b.pts, path=path, repeats=repeated, anchors=sorted(anchors),
                max_disagreement=round(error, 4), min_retained=round(min(s.retained for s in all_steps), 4),
                min_joint=round(min(s.joint for s in all_steps), 4),
                min_inliers=min(s.moved.inliers for s in all_steps if s.moved))


def assign(game: dict, tools: Tools, video: Video, check) -> None:
    for a, b in _pairs(game, video.base):
        region = _region(video, a, b)
        if not region:
            continue
        check()
        data = _decode(tools, video, a, b, region, check)
        if data is None:
            continue
        proof = _verify(*data, video.base, region, a, b, check)
        del data
        if not proof:
            continue
        key = "g-"+a.event["id"]
        if any(e["identity"].get("group") == key for e in game["events"]):
            continue
        a.event["shooter"]["shirt_path"] = dict(peer=b.event["id"], **proof)
        b.event["shooter"]["shirt_path"] = dict(peer=a.event["id"], origin=a.event["id"])
        for e in (a.event, b.event):
            e["identity"] = dict(group=key, reason="same_track")
