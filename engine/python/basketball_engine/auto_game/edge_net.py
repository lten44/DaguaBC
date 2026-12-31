"""Independent edge-crossing evidence for the optional review reel only."""
from __future__ import annotations

import cv2
import numpy as np

from .media import frames
from .second_look import _reason


def _crossing(event):
    x = event.get("cross_x")
    if (event["result"] != "review" or event["reason"] != "edge_or_side"
            or x is None or not abs(x) <= .36 or "ball" not in event["channels"]
            or event.get("clear_net") or event.get("projection") or event["conflicts"]
            or _reason(event, preferred=True, lost=False)):
        return False
    path = event["path"]
    # A rebound can hit the net from underneath after crossing in front.
    high = -float("inf")
    for _, _, y, *_ in path:
        if high >= .9 and high - y >= .25:
            return False
        high = max(high, y)
    return len(path) >= 3 and min(p[2] for p in path) < 0 < high


def _measure(tools, video, event):
    left, y, right, _ = event["box"]
    w, x = right-left, (left+right)/2
    x0, x1 = round(x-1.5*w), round(x+1.5*w)
    y0, y1 = round(y-.35*w), round(y+1.65*w)
    if (min(x0, y0) < 0 or x1 > video.width or y1 > video.height
            or min(x1-x0, y1-y0) < 32 or x1-x0 > 4096):
        return None
    t = event["pts"]
    before, after = [], []
    for frame in frames(tools, video, t-video.ticks(650), t+video.ticks(550),
                        width=4096, crop=(x0, y0, x1-x0, y1-y0)):
        delta = float((frame.pts-t)*video.base)
        if -.65 <= delta < -.30 or .28 < delta < .55:
            roi = cv2.resize(frame.image, (180, 120))
            (before if delta < 0 else after).append(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)[40:80])
    if min(len(before), len(after)) < 4:
        return None
    change = np.abs(np.asarray(after) - np.median(before, axis=0))
    center, left, right = (np.median(change[:, :, i:i+50].mean(axis=(1, 2))) for i in (65, 5, 125))
    score = round(float(center-max(left, right)), 2)
    if score >= 8:
        return dict(residual=score, before=len(before), after=len(after))


def annotate(events, roles, coverage, motion, tools, video, lo, hi, check):
    """Keep detector verdicts, event IDs and candidate count unchanged."""
    if not video.square:
        return
    pad = video.ticks(1000)
    for event in events:
        key, t = event["hoop"], event["pts"]
        if roles.get(key) != "suggested" or not _crossing(event):
            continue
        # A prompt on this net's response already shows the crossing.
        # Preserve both records; do not ask for the same decision twice.
        if any(other["hoop"] == key and other["epoch"] == event["epoch"]
               and t <= other["pts"] <= t+video.ticks(550)
               and other["reason"] == "motion_only"
               and _reason(other, preferred=True, lost=False) for other in events):
            continue
        if (t-video.ticks(650) < lo or t+video.ticks(550) > hi
                or any(a <= t+pad and b >= t-pad for a, b, *_ in motion)
                or not any(span["state"] == "sampled" and span["epoch"] == event["epoch"] and key in span["hoops"]
                           and span["start"] <= t-video.ticks(650)
                           and t+video.ticks(550) <= span["end"] for span in coverage)):
            continue
        check()
        evidence = _measure(tools, video, event)
        if evidence:
            event["edge_net_review"] = evidence
