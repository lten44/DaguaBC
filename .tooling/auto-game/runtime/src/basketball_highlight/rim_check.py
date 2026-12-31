"""Frame-by-frame rim crossing check on a tight crop around the rim.

The detector runs on every source frame around a candidate, on a square crop
of about five rim widths, so the ball stays large and no crossing frame is
skipped. A make must:

1. come down from above the rim opening,
2. cross the rim plane inside the rim, a ball rolling on the rim included,
3. reach the net bottom close to the rim center and keep falling,
4. not bounce back up near the rim,
5. be hidden or blurred for at least one frame while passing the rim/net.
   A ball that falls in front of the rim stays fully visible. Close, low
   cameras with a thin net see the ball clearly through the net, so this
   rule is dropped for a video where most central crossings stay visible.
   Such a video instead needs the net to move after the crossing.

A candidate is excluded only on what the detector saw: a ball crossing
outside the rim, leaving the side of the net, bouncing up, staying in front
of a net that hides makes, or a net that did not move. A small or blurred
ball drops out near the rim, and players or an orange jersey can block or
imitate it, so "the ball was not seen" excludes a candidate only when the
refine stage did not see a crossing either and no ball fell toward the rim.
Other failed checks are "unsure" and stay for review.

Coordinates are normalized to the rim: x = (x - center_x) / width and
y = (y - rim_y) / width. Rims smaller than 30 px are skipped and left for
manual review.
"""
from math import hypot
from statistics import median

# Motion extraction and the raw detector output are unchanged from v6.
RIM_DETECTION_CACHE_VERSION = "rim-dense-v6-lateral-review"
RIM_CHECK_VERSION = "rim-dense-v10-exit-path"
# Same-frame detection and net-response cues adapted from BHE PR #18.
DUPLICATE_BALL_RADIUS = 0.3
MIN_NET_RESPONSE_RATIO = 2.0
MIN_CAPTURE_OVERLAP = 0.75
RIM_OPENING_HALF_WIDTH = 0.5
NET_BOTTOM_Y = 1.0
MIN_NET_BOTTOM_EDGE_CONF = 0.25
AUTO_REVIEW_REASON = "auto_rim_check"
MIN_RIM_WIDTH_PX = 30.0
CROP_RIM_WIDTHS = 5.0
MIN_CROP_SIDE_PX = 96.0
WINDOW_BEFORE_S = 1.0
WINDOW_AFTER_S = 1.0

MIN_BALL_CONF = 0.15
STRONG_BALL_CONF = 0.5
# The rim opening spans +-0.5; a ball rolling on the rim crosses up to 0.7.
MAX_CROSS_OFFSET = 0.7
MAX_EXIT_OFFSET = 0.7
# A small exit-boundary conflict is reviewable, never an automatic make.
MAX_EXIT_REVIEW_MARGIN = 0.15
MAX_LATERAL_TRACK_GAP = 3
MAX_LATERAL_TRACK_RISE = 0.15
MAX_OBSERVED_SIDE_EXIT = 1.05
MIN_SHALLOW_OPENING_OVERLAP = 2 / 3
MIN_RECOVERY_BALL_CONF = 0.07
MIN_HIDDEN_FRAMES = 1
# Reviewed videos where the net hides the ball: 86% and 95% of central
# crossings were hidden, 70% for a far camera. A close camera with a thin
# net: 16%.
MIN_OCCLUDED_SHARE = 0.5
MIN_OCCLUSION_SAMPLES = 8
# A visible ball proves a miss only where the net hides nearly every make.
STRONG_OCCLUDED_SHARE = 0.8
# Net motion after the crossing minus before. Its scale depends on the camera
# and the net (makes scored 2.6 and up on a close camera, -0.7 to 4 on a far
# one), so only a net that moved less than before proves a miss.
MIN_NET_MOTION = 0.0
# An off-center track must be a falling ball: misses spanned 1.06 rim widths
# and more, a jersey next to the rim 0.45. A shorter track may not be the
# shot ball either.
MIN_OFF_CENTER_TRACK_POINTS = 10
MIN_OFF_CENTER_TRACK_SPAN = 1.0
UNSEEN_REASONS = ("no_crossing", "no_entry", "no_exit")

_ZONE_X = 2.5
_ZONE_TOP = -2.5
_ZONE_BOTTOM = 3.0


def tight_crop_box(rim, frame_width, frame_height):
    """Square crop centered just below the rim so approach and net exit fit."""
    side = max(MIN_CROP_SIDE_PX, CROP_RIM_WIDTHS * float(rim["width"]))
    side = min(side, float(frame_width), float(frame_height))
    cx = float(rim["center_x"])
    cy = float(rim["rim_y"]) + 0.75 * float(rim["width"])
    x1 = int(round(min(max(0.0, cx - side / 2), frame_width - side)))
    y1 = int(round(min(max(0.0, cy - side / 2), frame_height - side)))
    return [x1, y1, x1 + int(side), y1 + int(side)]


def _frame_balls(detections, rim, min_conf=MIN_BALL_CONF):
    width = float(rim["width"])
    balls = []
    for item in detections:
        if item.get("name") != "ball" or float(item.get("confidence", 0.0)) < min_conf:
            continue
        x1, y1, x2, y2 = item["xyxy"]
        x = ((x1 + x2) / 2 - float(rim["center_x"])) / width
        y = ((y1 + y2) / 2 - float(rim["rim_y"])) / width
        if abs(x) <= _ZONE_X and _ZONE_TOP <= y <= _ZONE_BOTTOM:
            balls.append({
                "x": x, "y": y, "conf": float(item["confidence"]),
                "radius_x": max(0.0, (x2 - x1) / (2 * width)),
            })
    return balls


def _drop_static(frames_balls, radius=0.12, min_frames=6):
    """Remove detections that sit still for many frames (bolts, logos)."""
    flat = [(index, ball) for index, balls in enumerate(frames_balls) for ball in balls]
    static = set()
    for index, ball in flat:
        frames = {
            other_index for other_index, other in flat
            if abs(other["x"] - ball["x"]) <= radius and abs(other["y"] - ball["y"]) <= radius
        }
        if len(frames) >= min_frames:
            static.add((index, id(ball)))
    return [
        [ball for ball in balls if (index, id(ball)) not in static]
        for index, balls in enumerate(frames_balls)
    ]


def _dedupe_balls(frames_balls):
    """Keep the strongest of overlapping same-frame ball centers.

    This never joins different times or candidates. Distant simultaneous balls
    remain separate; only centers within 0.3 rim widths are suppressed.
    """
    output = []
    for balls in frames_balls:
        kept = []
        for ball in sorted(balls, key=lambda item: -item["conf"]):
            if not any(
                (ball["x"] - other["x"]) ** 2 + (ball["y"] - other["y"]) ** 2
                < DUPLICATE_BALL_RADIUS ** 2
                for other in kept
            ):
                kept.append(ball)
        output.append(kept)
    return output


def _build_tracks(frames_balls, per_frame=0.7, max_gap=12, max_jump=2.0):
    tracks = []
    for index, balls in enumerate(frames_balls):
        for ball in sorted(balls, key=lambda item: -item["conf"]):
            point = {**ball, "i": index}
            best = None
            for track in tracks:
                last = track[-1]
                gap = index - last["i"]
                if gap <= 0 or gap > max_gap:
                    continue
                distance = ((point["x"] - last["x"]) ** 2 + (point["y"] - last["y"]) ** 2) ** 0.5
                if distance <= min(per_frame * gap, max_jump) and (best is None or distance < best[0]):
                    best = (distance, track)
            if best:
                best[1].append(point)
            else:
                tracks.append([point])
    return [track for track in tracks if len(track) >= 3]


def _continuation(after, below, tracks):
    """Append a fragment that starts right after the crossing.

    The net often yields a second box in the same frame, which splits one
    physical fall into two tracks.
    """
    tail = after[-1] if after else below
    for other in tracks:
        first = other[0]
        if (
            below["i"] - 3 <= first["i"] <= tail["i"] + 12
            and -0.1 <= first["y"] <= 1.0
            and abs(first["x"] - tail["x"]) <= 0.8
            and other[-1]["i"] > tail["i"]
        ):
            return after + [point for point in other if point["i"] > tail["i"]]
    return after


def _observed_lateral_descent(track, cross_index, *, fps=30.0, require_capture=False):
    """Require a short, well-observed descent to the net bottom on one track."""
    above = track[cross_index]
    last_frame = above["i"]
    lowest_y = above["y"]
    below_rim = 0
    captured = False
    max_gap = max(MAX_LATERAL_TRACK_GAP, round(fps * 0.1))
    for point in track[cross_index + 1:]:
        if point["conf"] < STRONG_BALL_CONF:
            continue
        if point["i"] - last_frame > max_gap or point["y"] < lowest_y - MAX_LATERAL_TRACK_RISE:
            return False
        if require_capture and point["i"] - above["i"] > fps * 0.45:
            return False
        last_frame = point["i"]
        lowest_y = max(lowest_y, point["y"])
        if require_capture and 0 <= point["y"] <= 0.55 and 0.05 <= point["radius_x"] <= 0.4:
            captured |= _opening_overlap(point["x"], point["radius_x"]) >= MIN_SHALLOW_OPENING_OVERLAP
        if point["y"] >= 0.4:
            below_rim += 1
        if point["y"] >= 1.0:
            return below_rim >= 2 and (captured or not require_capture)
    return False


def _weak_net_exit(frames, rim, tracks, fps):
    """Keep a broken descent reviewable if two actual weak boxes support its exit."""
    max_gap = max(2, round(fps * 0.1))
    for track in tracks:
        above, shallow = track[-2:]
        if not (
            above["conf"] >= STRONG_BALL_CONF and shallow["conf"] >= STRONG_BALL_CONF
            and -0.85 <= above["y"] < 0 <= shallow["y"] <= 0.4
            and shallow["i"] - above["i"] <= max_gap
            and 0.05 <= shallow["radius_x"] <= 0.4
            and abs(shallow["x"]) + shallow["radius_x"] <= RIM_OPENING_HALF_WIDTH
        ):
            continue
        last = shallow
        observed = 0
        stop = min(len(frames), shallow["i"] + max(3, round(fps * 0.2)) + 1)
        for index in range(shallow["i"] + 1, stop):
            if index - last["i"] > max_gap:
                break
            balls = _dedupe_balls([_frame_balls(frames[index], rim, MIN_RECOVERY_BALL_CONF)])[0]
            nearby = [ball for ball in balls if abs(ball["x"]) <= 1.0 and -0.2 <= ball["y"] <= 1.6]
            if not nearby:
                continue
            if len(nearby) != 1:
                break
            ball = nearby[0]
            if not (
                ball["y"] > last["y"] + 0.04
                and abs(ball["x"] - last["x"]) <= 0.25
                and 0.6 * shallow["radius_x"] <= ball["radius_x"] <= 1.4 * shallow["radius_x"]
            ):
                break
            observed += ball["conf"] < MIN_BALL_CONF
            if observed >= 2 and ball["y"] >= 0.8:
                return shallow["i"]
            last = {**ball, "i": index}
    return None


def _net_exit_during_rise(bottom, rising, tracks):
    """Find the observed falling ball when the linked track switches to a rising one."""
    if not 1.0 <= bottom["y"] <= 1.2 or rising["i"] != bottom["i"] + 1:
        return []
    exits = []
    for track in tracks:
        for index, (falling, lower) in enumerate(zip(track, track[1:])):
            if (falling["i"] != rising["i"] or lower["i"] != falling["i"] + 1
                    or abs(falling["x"]) > MAX_EXIT_OFFSET or not lower["y"] > falling["y"] > 1.2):
                continue
            if index:
                overlap = track[index - 1]
                if (overlap["i"] != bottom["i"] or abs(overlap["x"] - bottom["x"]) > .25
                        or abs(overlap["y"] - bottom["y"]) > .25):
                    continue
            elif hypot(falling["x"] - bottom["x"], falling["y"] - bottom["y"]) > .65:
                # A single deduplicated box can represent both balls just
                # before they separate. Accept only a nearby, immediate exit.
                continue
            exits.append(track[index:])
    return exits[0] if len(exits) == 1 else []


def _opening_overlap(x, radius):
    inside = min(RIM_OPENING_HALF_WIDTH, x + radius) - max(-RIM_OPENING_HALF_WIDTH, x - radius)
    return round(max(0.0, inside / (2 * radius)), 3)


def _exit_path_evidence(track, cross_index, x_cross, fps):
    """Use actual boxes on this track to distinguish a descent from a rim roll out."""
    cross_frame = track[cross_index]["i"]
    side = 1 if x_cross >= 0 else -1
    outside = []
    near_bottom = []
    for point in track[cross_index:]:
        if point["i"] - cross_frame > round(fps * 0.6) or point["y"] > 1.2:
            break
        x, y, confidence = point["x"], point["y"], point["conf"]
        if (abs(x_cross) > RIM_OPENING_HALF_WIDTH and y >= 0.4
                and side * x > MAX_EXIT_OFFSET and confidence >= STRONG_BALL_CONF):
            outside.append(point)
        if (abs(x_cross) <= RIM_OPENING_HALF_WIDTH / 2 and y >= 0.6
                and abs(x) + point["radius_x"] <= RIM_OPENING_HALF_WIDTH
                and confidence >= MIN_NET_BOTTOM_EDGE_CONF):
            near_bottom.append(point)
    outward_descent = (
        len(outside) >= 2 and outside[-1]["y"] > outside[0]["y"]
        and side * outside[-1]["x"] >= side * outside[0]["x"] > abs(x_cross)
    )
    # The center of the final visible ball can sit just above the bottom
    # threshold even though its lower edge is already through the net.
    bottom_edge = (
        len(near_bottom) >= 2
        and near_bottom[-1]["y"] > near_bottom[-2]["y"]
        and near_bottom[-1]["y"] >= NET_BOTTOM_Y - min(0.1, near_bottom[-1]["radius_x"] / 2)
    )
    return outward_descent, bottom_edge


def _track_crossings(track, tracks, fps):
    others = [other for other in tracks if other is not track]
    for k in range(len(track) - 1):
        above, below = track[k], track[k + 1]
        if not (above["y"] < 0 <= below["y"]):
            continue
        ratio = -above["y"] / (below["y"] - above["y"])
        x_cross = above["x"] + ratio * (below["x"] - above["x"])
        entry = any(
            -1.2 <= point["y"] <= -0.1 and point["i"] >= above["i"] - 15
            for point in track[:k + 1]
        )
        after = _continuation(track[k + 1:], below, others)
        rebound = False
        lowest = below
        for index, point in enumerate(after):
            if point["y"] > 1.2:
                break
            if point["y"] < lowest["y"] - 0.3:
                exit_path = []
                if entry and abs(x_cross) <= MAX_CROSS_OFFSET:
                    exit_path = _net_exit_during_rise(lowest, point, others)
                if exit_path:
                    after = after[:index] + exit_path
                else:
                    rebound = True
                break
            if point["y"] > lowest["y"]:
                lowest = point
        exits = [point for point in after if point["y"] >= 0.4 and point["i"] - below["i"] <= 20]
        deep = [point for point in after if point["y"] >= NET_BOTTOM_Y and point["i"] - below["i"] <= 30]
        last_above = max(
            (point["i"] for point in track[:k + 1] if point["y"] < -0.1),
            default=above["i"],
        )
        first_below = min(
            (point["i"] for point in after if point["y"] >= 0.6),
            default=below["i"],
        )
        path = track[:k + 1] + after
        radii = [point["radius_x"] for point in path
                 if abs(point["i"] - below["i"]) <= 2
                 and point["conf"] >= STRONG_BALL_CONF
                 and 0.05 <= point.get("radius_x", 0.0) <= 0.4]
        overlap = _opening_overlap(x_cross, median(radii)) if radii else None
        seen = {point["i"]: point["conf"] for point in path}
        hidden = sum(
            1 for index in range(last_above + 1, first_below)
            if seen.get(index, 0.0) < STRONG_BALL_CONF
        )
        x_exit = round(exits[0]["x"], 3) if exits else None
        outward_descent, bottom_edge = _exit_path_evidence(track, k + 1, x_cross, fps)
        yield {
            "x_cross": round(x_cross, 3),
            "entry": entry,
            "x_exit": x_exit,
            "exit_radius_per_rim": round(exits[0]["radius_x"], 3) if exits else None,
            "reached_net_bottom": bool(deep),
            "rebound": rebound,
            "hidden_frames": hidden,
            "track_points": k + 1 + len(after),
            "track_span": round(max(point["y"] for point in path) - min(point["y"] for point in path), 3),
            "cross_frame": below["i"],
            "crossing_anchors": [
                [point["i"], point["x"], point["y"]] for point in (above, below)
            ] if (abs(x_cross) <= RIM_OPENING_HALF_WIDTH
                  and below["i"] - above["i"] <= max(3, round(fps * 0.1))
                  and min(above["conf"], below["conf"]) >= STRONG_BALL_CONF) else None,
            "opening_overlap": overlap,
            "outward_descent": outward_descent,
            "net_bottom_edge": bottom_edge,
            "observed_lateral_descent": bool(
                x_exit is not None and deep and MAX_EXIT_OFFSET < abs(x_exit) <= MAX_EXIT_OFFSET + MAX_EXIT_REVIEW_MARGIN
                and overlap == 1.0 and _observed_lateral_descent(track, k, fps=fps)
            ),
            "captured_side_descent": bool(
                x_exit is not None and MAX_EXIT_OFFSET + MAX_EXIT_REVIEW_MARGIN < abs(x_exit) <= MAX_OBSERVED_SIDE_EXIT
                and deep and overlap == 1.0 and above["conf"] >= STRONG_BALL_CONF
                and _observed_lateral_descent(track, k, fps=fps, require_capture=True)
            ),
        }


def _ball_approached(tracks):
    """Whether a ball fell toward the rim from above, close to its center."""
    for track in tracks:
        above = [point for point in track if abs(point["x"]) <= 1.5 and -2.5 <= point["y"] <= -0.1]
        if len(above) >= 3 and above[-1]["y"] - above[0]["y"] >= 0.3:
            return True
    return False


def rejection_reason(crossing):
    """Return why a crossing is not a make, or ``None`` for a make."""
    if crossing is None:
        return "no_crossing"
    if not crossing["entry"]:
        return "no_entry"
    if abs(crossing["x_cross"]) > MAX_CROSS_OFFSET:
        return "off_center"
    if crossing["x_exit"] is None or not crossing["reached_net_bottom"]:
        return "no_exit"
    if abs(crossing["x_exit"]) > MAX_EXIT_OFFSET:
        return "exit_off_center"
    if crossing["rebound"]:
        return "rebound"
    if crossing["hidden_frames"] < MIN_HIDDEN_FRAMES:
        return "not_occluded"
    return None


def _rank(crossing):
    # Rejection reasons are ordered by how far the evidence got; any fragment
    # that proves a make wins over a closer-to-center fragment that lost the
    # ball (rim rollers often split into several fragments).
    order = ["no_entry", "off_center", "no_exit", "exit_off_center", "rebound", "not_occluded", None]
    return (-order.index(rejection_reason(crossing)), abs(crossing["x_cross"]))


def _best_crossing(tracks, fps):
    return min(
        (crossing for track in tracks for crossing in _track_crossings(track, tracks, fps)),
        key=_rank, default=None,
    )


def skipped_result(reason, rim_width=None):
    return {
        "version": RIM_CHECK_VERSION,
        "status": "skipped",
        "reason": reason,
        "rim_width_px": round(float(rim_width), 2) if rim_width is not None else None,
    }


def net_motion_score(series, cross_frame):
    """Net motion right after the crossing minus the motion before it.

    ``series[k]`` is the change of the net from frame k-1 to frame k. The top
    five changes after the crossing count, so a short push is enough.
    """
    before_start = max(1, cross_frame - 24)
    before_end = cross_frame - 5
    if before_end <= before_start:
        return None
    before = [value for value in series[before_start:before_end] if value is not None]
    after = sorted(value for value in series[cross_frame + 1:cross_frame + 21] if value is not None)
    if not before or not after:
        return None
    return round(sum(after[-5:]) / len(after[-5:]) - median(before), 3)


def _local_net_response_ratio(series, cross_frame):
    """Measure a new net push against the immediately preceding five frames.

    An earlier rim bounce can move the net inside the long baseline used by
    net_motion_score. Keep that score for replay, but do not infer an inert
    net from it when a well-sampled new push starts at the final crossing.
    Missing recent frames provide no positive evidence.
    """
    before = [value for value in series[max(1, cross_frame - 5):cross_frame]
              if value is not None]
    after = sorted(value for value in series[cross_frame + 1:cross_frame + 21]
                   if value is not None)
    if len(before) < 3 or len(after) < 5:
        return None
    baseline = median(before)
    push = sum(after[-5:]) / 5
    return round((push - baseline) / max(baseline, 0.05), 3)


def _net_response(series, crossing):
    if not crossing or not series:
        return None, None, None
    frame = crossing["cross_frame"]
    motion = net_motion_score(series, frame)
    before = [value for value in series[max(1, frame - 24):frame - 5] if value is not None]
    response = motion / max(median(before), 0.05) if motion is not None and before else None
    return motion, response, _local_net_response_ratio(series, frame)


def assess_rim_crossing(frames, rim, net_motion_series=None, *, fps=30.0):
    """Judge one candidate from per-frame detections in source coordinates.

    ``frames`` is the ordered list of consecutive source frames; each item is
    a list of detections ``{"name", "confidence", "xyxy"}``.
    ``net_motion_series`` comes from ``net_motion.net_motion_series``.
    """
    rim_width = float(rim["width"])
    if rim_width < MIN_RIM_WIDTH_PX:
        return skipped_result("small_rim", rim_width)
    if not frames:
        return skipped_result("no_frames", rim_width)
    frames_balls = _dedupe_balls([_frame_balls(detections, rim) for detections in frames])
    filtered = _drop_static(frames_balls)
    tracks = _build_tracks(filtered)
    approached = _ball_approached(tracks)
    best = _best_crossing(tracks, fps)
    reason = rejection_reason(best)
    motion, response, local_response = _net_response(net_motion_series, best)
    recovery = None
    if (reason == "no_exit" and best["net_bottom_edge"] and not best["rebound"]
            and approached and response is not None and local_response is not None
            and min(response, local_response) > 0
            and max(response, local_response) >= MIN_NET_RESPONSE_RATIO):
        reason, recovery = None, "observed_net_bottom_edge"

    # Six dense frames are 0.12 seconds at 50 fps. Retry only missing entry
    # evidence with the original 0.2-second duration and require a central
    # crossing, a central exit and a new net push before changing the verdict.
    static_frames = round(fps * 0.2)
    if (reason in ("no_crossing", "no_entry") and static_frames > 6 and net_motion_series
            and any(len(before) != len(after) for before, after in zip(frames_balls, filtered))):
        retry_tracks = _build_tracks(_drop_static(frames_balls, min_frames=static_frames))
        retry = _best_crossing(retry_tracks, fps)
        if (rejection_reason(retry) is None and abs(retry["x_cross"]) <= RIM_OPENING_HALF_WIDTH / 2
                and abs(retry["x_exit"]) <= RIM_OPENING_HALF_WIDTH):
            retry_motion, retry_response, retry_local = _net_response(net_motion_series, retry)
            if (retry_response is not None and retry_local is not None
                    and min(retry_response, retry_local) >= MIN_NET_RESPONSE_RATIO):
                best, tracks = retry, retry_tracks
                approached = _ball_approached(tracks)
                motion, response, local_response = retry_motion, retry_response, retry_local
                reason, recovery = None, "observed_slow_approach"

    weak_cross = _weak_net_exit(frames, rim, tracks, fps) if reason in UNSEEN_REASONS else None
    weak_motion = _local_net_response_ratio(net_motion_series or [], weak_cross) if weak_cross is not None else None
    recovered_weak_exit = weak_motion is not None and weak_motion >= MIN_NET_RESPONSE_RATIO
    return {
        "version": RIM_CHECK_VERSION,
        "status": "unsure" if recovered_weak_exit else "made" if reason is None else "rejected",
        "reason": "weak_net_exit" if recovered_weak_exit else reason,
        "rim_width_px": round(rim_width, 2),
        "frames": len(frames),
        "ball_approached": approached,
        **(best or {}),
        **({"recovery": recovery} if recovery else {}),
        "net_motion": motion,
        "net_response_ratio": round(response, 3) if response is not None else None,
        "net_local_response_ratio": local_response,
    }


def keep_unless_seen(result, refined):
    """Turn a rejection that no detection proves into "unsure".

    ``refined`` tells whether the refine stage saw a crossing.
    """
    if result.get("status") != "rejected":
        return result
    reason = result.get("reason")
    if reason in UNSEEN_REASONS:
        proven = not refined and not result.get("ball_approached")
    elif reason == "off_center":
        proven = (
            result.get("track_points", 0) >= MIN_OFF_CENTER_TRACK_POINTS
            and result.get("track_span", 0.0) >= MIN_OFF_CENTER_TRACK_SPAN
        )
    elif reason == "not_occluded":
        proven = (result.get("occluded_share") or 0.0) >= STRONG_OCCLUDED_SHARE
    elif reason == "exit_off_center":
        # A tilted net and a ball-sized detection box make a few pixels of
        # lateral exit an unreliable negative. Require independent positive
        # evidence, a central entry and no rebound before deferring to review.
        width = result.get("rim_width_px") or 0.0
        radius = result.get("exit_radius_per_rim") or 0.0
        exit_offset = result.get("x_exit")
        cross_offset = result.get("x_cross")
        margin = min(MAX_EXIT_REVIEW_MARGIN, max(2.0 / width, radius)) if width > 0 and radius > 0 else 0.0
        boundary_conflict = (
            refined and margin > 0 and exit_offset is not None
            and MAX_EXIT_OFFSET < abs(exit_offset) <= MAX_EXIT_OFFSET + margin
            and cross_offset is not None and abs(cross_offset) <= 0.5
            and result.get("entry") is True
            and result.get("reached_net_bottom") is True
            and result.get("rebound") is False
            and (result.get("net_motion") or 0.0) > MIN_NET_MOTION
        )
        proven = not boundary_conflict
    else:
        proven = True
    return result if proven else {**result, "status": "unsure"}


def apply_video_occlusion(results):
    """Drop the occlusion rule for a video whose net does not hide the ball.

    ``results`` are the rim checks of every candidate of one video. Central
    crossings are those that passed every rule except possibly occlusion.
    Without the occlusion rule a central crossing must move the net instead.
    """
    central = [
        result for result in results
        if result.get("status") in ("made", "rejected") and result.get("reason") in (None, "not_occluded")
        and not result.get("recovery")
    ]
    share = sum(1 for result in central if result["reason"] is None) / len(central) if central else None
    use_rule = len(central) < MIN_OCCLUSION_SAMPLES or share >= MIN_OCCLUDED_SHARE
    judged = []
    for result in results:
        if result.get("status") not in ("made", "rejected"):
            judged.append(result)
            continue
        result = {
            **result,
            "occluded_share": round(share, 3) if share is not None else None,
            "occlusion_rule": use_rule,
        }
        captured_lateral_exit = (
            result.get("reason") == "exit_off_center"
            and result.get("ball_approached") is True and result.get("entry") is True
            and result.get("reached_net_bottom") is True and result.get("rebound") is False
            and (result.get("opening_overlap") or 0.0) >= MIN_CAPTURE_OVERLAP
            and (result.get("net_response_ratio") or 0.0) >= MIN_NET_RESPONSE_RATIO
            and (result.get("net_local_response_ratio") or 0.0) >= MIN_NET_RESPONSE_RATIO
            and result.get("track_points", 0) >= MIN_OFF_CENTER_TRACK_POINTS
        )
        if captured_lateral_exit:
            if result.get("observed_lateral_descent") or result.get("captured_side_descent"):
                result.update(status="made", reason=None, net_lateral_capture=True)
            else:
                result.update(status="unsure", reason="net_lateral_capture", net_lateral_capture=True)
            judged.append(result)
            continue
        if not use_rule and result["reason"] in (None, "not_occluded"):
            motion = result.get("net_motion")
            if motion is None or motion == MIN_NET_MOTION:
                # A missing measurement is not evidence that the net moved.
                # Preserve a make supported by occlusion, but leave a fully
                # visible crossing for review until motion can be observed.
                if result["reason"] == "not_occluded":
                    reason = "net_motion_unavailable" if motion is None else "net_motion_inconclusive"
                    result.update(status="unsure", reason=reason)
            else:
                still = motion < MIN_NET_MOTION
                result.update(status="rejected" if still else "made", reason="net_still" if still else None)
        if result["status"] == "made" and result.get("outward_descent"):
            result.update(status="unsure", reason="outward_descent")
        judged.append(result)
    return judged
