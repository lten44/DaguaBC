"""Frame a verified run-up without changing a release or a subsequent shot."""
from __future__ import annotations

from fractions import Fraction
from math import dist, floor, isfinite

import numpy as np

from ..adapters.portrait import FAST_ACCELERATION, SAMPLE_FPS, _crop_size
from ..adapters.shooter_framing import PAN_SPEED, _ease_shooter_pan
from .release_check import _clock


def _pan(path, times, lo, hi, width, window):
    """Fit one eased move across all real display ticks; never chase a single box.

    Each possible settling time leaves only the opening displacement unknown.
    Intersect the admissible ranges from both traces before fitting that scalar.
    Leave at least one original knot before release to preserve the join.
    """
    lock = floor(times[-1])-2
    if lock < 5 or lock+2 >= len(path) or np.ptp(path[:lock+1]) > .01:
        return None
    samples = np.arange(len(path))
    anchor = path[0]
    baseline = np.interp(times, samples, path)
    half = window/2
    lower = hi-half+3
    upper = lo+half-3
    if np.any(lower > upper) or np.all((lower <= baseline) & (baseline <= upper)):
        return None
    target = (lo+hi)/2
    best, solution = np.inf, None
    for end in range(5, lock+1):
        ramp = 1-_ease_shooter_pan(np.minimum(1., samples/end))
        speed = np.abs(np.diff(ramp)).max()*SAMPLE_FPS
        acceleration = np.abs(np.diff(ramp, 2)).max()*SAMPLE_FPS**2
        limit = window*min(PAN_SPEED/speed, FAST_ACCELERATION/acceleration)
        weight = np.interp(times, samples, ramp)
        use = weight > 1e-7
        if not use.any():
            continue
        left = max(-limit, half-anchor, np.max((lower-baseline)[use]/weight[use]))
        right = min(limit, width-half-anchor, np.min((upper-baseline)[use]/weight[use]))
        if left > right:
            continue
        shift = np.clip(weight@(target-baseline)/(weight@weight), left, right)
        candidate = np.asarray(path)+shift*ramp
        actual = np.interp(times, samples, candidate)
        if (np.any(actual < lower-.001) or np.any(actual > upper+.001)
                or np.min(candidate) < half or np.max(candidate) > width-half
                or np.max(np.abs(np.diff(candidate[:lock+2])))*SAMPLE_FPS > PAN_SPEED*window+.001
                or np.max(np.abs(np.diff(candidate[:lock+2], 2)))*SAMPLE_FPS**2 > FAST_ACCELERATION*window+.001):
            continue
        error = np.mean((actual-target)**2)
        if error < best:
            best, solution = error, candidate.tolist()
    return solution


def _observations(review, d, profile):
    e, v = d.event, review.video
    link = e["shooter"]["shirt_path"]
    origin = review.decisions.get(link.get("origin"))
    if (not origin or link["peer"] != origin.event["id"] or not d.name or origin.name != d.name
            or any(x.corrected or x.legacy_group or x.aim is not None or not review.eligible(x)
                   for x in (d, origin))):
        return None
    first = origin.event
    proof = first["shooter"]["shirt_path"]
    group = e["identity"]["group"]
    if (not group or group != first["identity"]["group"] or proof["peer"] != e["id"]
            or (first["epoch"], first["hoop"]) != (e["epoch"], e["hoop"])
            or e["epoch"] in review.report.get("moving_epochs", ())
            or any(x["result"] != "likely" or x["conflicts"] for x in (e, first))
            or sum(k.event["identity"].get("group") == group for k in review.decisions.values()) != 2):
        return None
    path, repeated = proof["path"], proof["repeats"]
    if (not 30 <= len(path) <= 700 or len(repeated) > len(path)
            or any(len(q) != 7 or type(q[0]) is not int or not all(map(isfinite, q[1:])) for q in path)):
        return None
    stamps = [row[0] for row in path]
    if (not 3 <= (stamps[-1]-stamps[0])*v.base <= 15 or stamps[0] != proof["start"]
            or stamps[-1] != proof["end"] or any(a >= b for a, b in zip(stamps, stamps[1:]))
            or any(type(t) is not int or not stamps[0] < t < stamps[-1] for t in repeated)
            or proof["max_disagreement"] > .45 or proof["min_retained"] < .46
            or proof["min_joint"] < .38 or proof["min_inliers"] < 6):
        return None
    period = _clock(stamps, repeated, v.base)
    by_tick = {row[0]: row for row in path}
    if not period:
        return None
    for entry, tick in ((first, stamps[0]), (e, stamps[-1])):
        shot = entry["shooter"]
        if (shot["release"]["pts"] != tick or shot["release"]["method"] not in ("distant_sleeve", "guided_lift")
                or Fraction(*shot["reach"]["period"]) != period):
            return None
        views = shot["reach"]["views"]
        if len(views) != 6 or views[3]["pts"] != tick:
            return None
        for view in views:
            t = view["pts"]
            if stamps[0] <= t <= stamps[-1]:
                row = by_tick[t]
                if any(dist(view["center"], row[j:j+2]) > .41*row[j+2] for j in (1, 4)):
                    return None
    if not v.relative_ms(stamps[0]) <= profile["start_ms"] < v.relative_ms(stamps[-1]) < e["ms"]:
        return None

    times, lo, hi = [], [], []
    prev = None
    for t in sorted(stamps+repeated):
        if t in by_tick:
            row = by_tick[t]
            _, x, y, size, x2, y2, size2 = row
            scale = min(size, size2)
            if (scale <= 0 or max(size, size2) > 1.41*scale or dist((x, y), (x2, y2)) > .46*scale
                    or not 0 < min(x, x2) <= max(x, x2) < v.width
                    or not 0 < min(y, y2) <= max(y, y2) < v.height
                    or prev and any(dist(row[j:j+2], prev[j:j+2]) > 1.01*min(row[j+2], prev[j+2])
                                    for j in (1, 4))):
                return None
            prev = row
        # Repeats consume display time, never votes. Keep the last observed
        # bounds on the copied picture. Include the nearest rounded start.
        elapsed = (t-v.start)*v.base - Fraction(profile["start_ms"], 1000)
        if elapsed >= Fraction(-1, 2000):
            times.append(max(0., float(elapsed)*SAMPLE_FPS))
            radius = 3*max(size, size2)
            lo.append(min(x, x2)-radius)
            hi.append(max(x, x2)+radius)
    if not times or times[0] > .5:
        return None
    return np.array(times), np.array(lo), np.array(hi)


def contain_runup(review, item):
    """Use only a reviewed pair with an intact trace, never a generic garment match."""
    if len(item["anchors"]) != 1 or len(item["portrait_profiles"]) != 1:
        return
    d = review.decisions[item["id"]]
    link = d.event["shooter"].get("shirt_path")
    if not isinstance(link, dict) or not link.get("origin"):
        return
    profile, = item["portrait_profiles"]
    if (profile["start_ms"] != item["review_start_ms"] or profile["end_ms"] != item["review_end_ms"]
            or profile["event_ms"] != d.event["ms"]):
        return
    try:
        bounds = _observations(review, d, profile)
    except (KeyError, IndexError, TypeError, ValueError, ArithmeticError):
        # Archived experiments without the complete trace use the historical framing.
        return
    if bounds:
        width, height = review.video.width, review.video.height
        window, _ = _crop_size(width, height)
        centers = _pan(profile["centers"], *bounds, width, window)
        if centers:
            profile["centers"] = centers
