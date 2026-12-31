"""Local camera stability for evidence collected after a remote pan or zoom.

A steady-looking hoop cannot repair a gap or overrule recorded camera motion.
Use measured timestamps, detector refreshes and registered rim positions jointly.
"""
from __future__ import annotations

from math import hypot
from statistics import median

from .kit_link import covered
from .vision import Box


def stationary(game, hoop, start, end, base):
    """Require continuous local evidence including a margin before and after the play."""
    return measure(game, hoop, start, end, base, gap_check=None)


def before_terminal_loss(hoop, end, base):
    """Only a withdrawal can use observations preceding an isolated end-of-track dispute."""
    dispute = hoop.get("first_conflict")
    return bool(dispute and hoop.get("conflicts") == 1 and len(dispute["detections"]) == 1
                and len(dispute["rivals"]) == 1 and hoop["last"] == hoop["verified"]
                and end+round(.35/base) < hoop["last"] < dispute["pts"]
                and (dispute["pts"]-hoop["last"])*base <= .56
                and not hoop.get("manual") and not hoop.get("rescans") and not hoop.get("rim_checks"))


def measure(game, hoop, start, end, base, *, gap_check):
    """Inspect the real refresh clock. Only a rail veto can use extra board views."""
    epoch, key = hoop["epoch"], hoop["id"]
    earlier = gap_check is not None and before_terminal_loss(hoop, end, base)
    if (not hoop.get("competition_ready") or (hoop.get("conflicts") and not earlier) or hoop.get("rim_checks")
            or hoop.get("manual") or end <= start or (end-start)*base > 20):
        return None
    motion = game.get("motion_intervals")
    if motion is None or (epoch in game.get("moving_epochs", ()) and not motion):
        return None
    a, b = start-round(.35/base), end+round(.35/base)
    if (any(lo <= b and hi >= a for lo, hi, _ in motion)
            or any(a <= t["pts"] <= b for t in game.get("transitions", ()))
            or not covered(game, (epoch, key), a, b)):
        return None
    source = game.get("source", {})
    if not source.get("display_calibrated") or not source.get("width") or not source.get("height"):
        return None
    samples = [(t, Box(*coords)) for t, *coords in hoop.get("roi_updates", ()) if a <= t <= b]
    refresh = [t for t, *_, confidence in hoop.get("observations", ())
               if a <= t <= b and confidence >= .32]
    if (len(samples) < 5 or len(refresh) < 3 or samples[0][0] > start or samples[-1][0] < end
            or any(not 0 < (r[0]-l[0])*base <= .26 for l, r in zip(samples, samples[1:]))
            or (refresh[0]-a)*base > .56 or (b-refresh[-1])*base > .56
            or any(r <= l for l, r in zip(refresh, refresh[1:]))):
        return None
    rims = [box.rim(source["width"], source["height"]) for _, box in samples]
    x, y, w = (median(v) for v in zip(*rims))
    drift = max(hypot(u-x, v-y)/w for u, v, _ in rims)
    spread = max(abs(width/w-1) for _, _, width in rims)
    if drift > .10 or spread > .18:
        return None
    proof = dict(start=a, end=b, observations=refresh, updates=len(samples),
                 max_drift=round(drift, 4), max_scale_delta=round(spread, 4))
    if earlier:
        proof["later_dispute"] = hoop["first_conflict"]["pts"]
    gaps = [(l, r) for l, r in zip(refresh, refresh[1:]) if (r-l)*base > .64]
    if gaps:
        if gap_check is None or len(gaps) != 1:
            return None
        (left, right), = gaps
        if not start <= left < right <= end or (right-left)*base > 1:
            return None
        bounds = [Box(*row) for t, *row in hoop["observations"] if left <= t <= right]
        if len(bounds) != 2 or any(box.conf < .55 for box in bounds):
            return None
        # Reject a real discontinuity even when interpolation smooths it away.
        for box in bounds:
            u, v, width = box.rim(source["width"], source["height"])
            if hypot(u-x, v-y) > .10*w or abs(width/w-1) > .12:
                return None
        control = gap_check(left, right)
        if not control:
            return None
        proof["board"] = dict(left=left, right=right, **control)
    return proof
