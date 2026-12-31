"""Contain a verified first rim contact without changing the scoring clock."""
from __future__ import annotations

from ..adapters.portrait import SAMPLE_FPS, _crop_size
from ..adapters.shooter_framing import PAN_SPEED, profile_center, subject_centers
from . import launch_trace
from .events import Ball
from .vision import Box


def _verified(review, event, profile):
    """A flight's arrival alone can be a near miss. Require the archived two-view link."""
    proof = event.get("launch_probe")
    shot = event["shooter"]
    if not isinstance(proof, dict) or proof.get("rebound") is not True:
        return None
    release = shot.get("release")
    first = shot.get("first_impact")
    if (not release or type(first) is not int or release.get("arrival") != first
            or proof.get("contact") != first or not release["pts"] < first < event["pts"]):
        return None
    video = review.video
    source = review.decisions.get(proof.get("seed"))
    if (not source or source.verdict == "keep"
            or source.event["hoop"] != event["hoop"] or source.event["epoch"] != event["epoch"]
            or not profile["start_ms"] <= video.relative_ms(release["pts"]) < event["ms"] < profile["end_ms"]):
        return None
    if not launch_trace.isolated(event, review.report["events"], video.base):
        return None

    def rows(channel):
        data = proof.get(channel)
        if not isinstance(data, list) or not 1 <= len(data) <= 110:
            return []
        return [(q[0], [Ball(*q)]) for q in data]

    main, check = rows("main"), rows("check")
    if [t for t, _ in main] != [t for t, _ in check] or not main:
        return None
    visit = launch_trace.nominate([source.event, event], main, video.base)
    if not visit or launch_trace.corroborate(visit, check, video.base) != proof:
        return None
    return first, release, [row[0] for _, row in main + check]


def contain_rebound(review, item):
    """Keep the original shot, timing, and blend. Change only a clipped single-shot pan."""
    if len(item["anchors"]) != 1:
        return
    decision = review.decisions[item["id"]]
    if decision.legacy_group or decision.aim is not None:
        return
    event = decision.event
    profile, = item["portrait_profiles"]
    try:
        link = _verified(review, event, profile)
    except (KeyError, IndexError, TypeError, ValueError, ArithmeticError):
        # Old recordings may have incomplete diagnostics. Keep their original framing.
        return
    if not link:
        return
    first, release, points = link
    v = review.video
    rim = Box(*event["box"])
    width, _ = _crop_size(v.width, v.height)
    original = profile["centers"]
    start = profile["start_ms"]
    leave = v.relative_ms(release["pts"])
    def slot(t):
        return min(len(original)-1, round((t-start)*SAMPLE_FPS/1000))

    # Use actual exposure times. The final crop is even-aligned for subsampled video.
    limits = [(v.relative_ms(p.pts), rim.x + p.x*rim.w, .5*p.d*rim.w) for p in points]
    touch = v.relative_ms(first)
    limits.extend([(t, rim.x, .5*rim.w) for t in (touch, event["ms"])])

    def inside(candidate, padding):
        return all(abs(profile_center(candidate, t)-x) + radius + padding + 2 <= width/2
                   for t, x, radius in limits)

    if inside(profile, 0):
        return
    shooter = Box(*release["box"]).x
    lift, end = slot(leave), slot(event["ms"])
    pad = max(p.d for p in points)*rim.w
    for goal in range(end-1, max(lift+1, slot(touch))-1, -1):
        centers = subject_centers(original, v.width, v.height, goal, (lift, [], shooter), rim_x=rim.x)
        if (centers[:lift+1] != original[:lift+1] or centers[end:] != original[end:]
                or any(abs(b-a)*SAMPLE_FPS > PAN_SPEED*width for a, b in zip(centers, centers[1:]))):
            continue
        candidate = dict(profile, centers=centers)
        if (profile_center(candidate, leave) == profile_center(profile, leave)
                and inside(candidate, pad)):
            profile["centers"] = centers
            return
