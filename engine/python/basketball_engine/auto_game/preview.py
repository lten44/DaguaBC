"""One-frame advice and explicit selection tied to the inspected source frame."""
from __future__ import annotations

from basketball_highlight.rim_check import MIN_RIM_WIDTH_PX

from .vision import Box


def preview_hoops(boxes: list[Box], people: list[Box], w: int, h: int) -> list[dict]:
    """No preference for the largest, most central, or highest-confidence hoop."""
    advice = []
    for i, hoop in enumerate(boxes):
        full = (hoop.l > 2 and hoop.r < w-2 and hoop.t > 1 and hoop.b < h-1
                and hoop.w >= MIN_RIM_WIDTH_PX and hoop.conf >= .32)
        near = [p for p in people if p.conf >= .31 and abs(p.x-hoop.x) <= 8*hoop.w
                and 1.5 <= p.h/hoop.w <= 8.5 and 1.25 <= (p.b-hoop.b)/hoop.w <= 8.]
        inside = sum(abs(p.x-hoop.x) < 3.8*hoop.w for p in near)
        advice.append(dict(index=i, box=hoop.rounded(), search=list(hoop.search(w, h)),
                           near=len(near), inside=inside, selectable=full,
                           role="choose" if full else "uncertain"))
    supported = [p for p in advice if p["selectable"] and p["near"] >= 2 and p["inside"]]
    if len(supported) == 1:
        main, = supported
        main["role"] = "suggested"
        for other in advice:
            if other["selectable"] and not other["near"]:
                other["role"] = "possible_side"
    return advice


def resolve_selection(chosen: list[dict], pts: int, hoops: list[dict]) -> list[str]:
    """All or nothing. Ignore later poses, predictions, detector order and other camera epochs."""
    selected = []
    for item in chosen:
        preview = Box(*item["box"])
        options = [h for h in hoops if h["epoch"] == 0 and h["start"] == pts and
                   any(row[0] == pts and preview.iou(Box(*row[1:5])) >= .72 for row in h["observations"])]
        if (len(options) != 1 or not options[0]["competition_ready"] or options[0]["conflicts"]
                or options[0]["id"] in selected):
            return []
        selected.append(options[0]["id"])
    return selected


def side_suggestions(hoops: list[dict], roles: dict[str, str]) -> set[str]:
    """Advisory only. Never remove unconfirmed lanes from review or from the analysis."""
    sides = set()
    for h in hoops:
        if (roles[h["id"]] != "choose" or h["conflicts"] or h["visits"] or h["samples"] < 3
                or h["last"] <= h["start"]):
            continue
        main = [m for m in hoops if m["epoch"] == h["epoch"] and roles[m["id"]] == "suggested"
                and m["visits"] >= 2 and not m["conflicts"] and m["people_near"] > 0]
        if len(main) == 1:
            m = main[0]
            common = min(h["last"], m["last"])-max(h["start"], m["start"])
            if common >= .8*(h["last"]-h["start"]):
                sides.add(h["id"])
    return sides
