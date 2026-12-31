"""Optional navigation between nearby baskets. No phase, score or identity decisions."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import hypot
from statistics import mean

import numpy as np

from .vision import Box


@dataclass(frozen=True)
class Roster:
    ms: int
    epoch: int
    rim: tuple[float, float, float]
    standing: int
    colours: tuple[int, ...]


def _tone(b, g, r) -> int:
    spread = max(b, g, r) - min(b, g, r)
    if spread > 30 and b > r + 16 and g > r + 12 and abs(b - g) < 12:
        return 7
    if spread > 32 and g > r + 8 and g >= b + 6:
        return 6
    if spread > 32 and r > b + 24 and r > g + 22:
        return 5
    if spread > 27 and b > r + 18 and b >= g + 12:
        return 4
    return sum(b * .114 + g * .587 + r * .299 >= cut for cut in (63, 105, 151))


def sample(ms: int, epoch: int, rim, image, people: list[Box]) -> Roster:
    """Reuse the crowd detector. Keep only a bag of coarse jersey/shorts colours per second."""
    x, y, w = rim
    height, width = image.shape[:2]
    colours = []
    standing = 0
    for p in people:
        if not (p.conf > .36 and p.h >= 3.4 * w and abs(p.x - x) <= 16 * w
                and 6 * w <= p.b - y <= 17 * w and .20 < p.w / p.h < 1.05):
            continue
        left, right = max(0, round(p.x - .23 * p.w)), min(width, round(p.x + .23 * p.w))
        pair = []
        for lo, hi in ((.20, .44), (.48, .64)):
            top, bottom = max(0, round(p.t + lo * p.h)), min(height, round(p.t + hi * p.h))
            if (right <= left or bottom <= top or (right - left) * (bottom - top) < 8):
                break
            patch = image[top:bottom, left:right].reshape(-1, 3)
            pair.append(_tone(*map(int, np.median(patch, axis=0))))
        if len(pair) == 2:
            colours.append(8 * pair[0] + pair[1])
            standing += int(p.h >= 4 * w)
    return Roster(ms, epoch, rim, standing if len(colours) >= 2 else 0, tuple(colours))


def _evidence(rows, start, end):
    nearby = [p for p in rows if start - 77000 <= p.ms <= end + 77000]
    if not nearby:
        return None
    anchor = min(nearby, key=lambda row: abs(row.ms - start))
    if abs(anchor.ms - start) > 1600:
        return None
    x, y, w = anchor.rim
    # A brief loss of the detector ID is harmless only for the same fixed board.
    nearby = [p for p in nearby if .88 * w <= p.rim[2] <= 1.12 * w
              and hypot(p.rim[0] - x, p.rim[1] - y) <= .20 * w]
    sides = ([p for p in nearby if p.ms < start - 7000], [p for p in nearby if p.ms > end + 7000])
    middle = [p for p in nearby if start - 5500 <= p.ms <= end + 14500]
    if min(map(len, sides)) < 16 or len(middle) < 8 or middle[-1].ms < end - 1600:
        return None
    counts = [Counter(k for p in side for k in p.colours) for side in sides]
    n, m = (sum(c.values()) for c in counts)
    if min(n, m) < 50:
        return None
    left, right = counts
    change = .5 * sum(abs(left[k] / n - right[k] / m) for k in left.keys() | right.keys())
    # Compare to the visible players here, never require six or eight simultaneous detections.
    normal = mean(mean(p.standing for p in side) for side in sides)
    trough = min((mean(p.standing for p in middle[i:i+8]) for i in range(len(middle) - 7)
                  if middle[i+7].ms - middle[i].ms <= 8500), default=None)
    if normal < 2 or trough is None:
        return None
    return change, trough / normal


def hints(events: list[dict], samples: list[Roster]) -> list[dict]:
    """Rank review shortcuts. A normal possession can also look like a change of players."""
    by_epoch = defaultdict(list)
    for row in samples:
        by_epoch[row.epoch].append(row)
    groups = []
    for e in events:
        if e["result"] != "likely" or e.get("conflicts"):
            continue
        values = _evidence(by_epoch[e["epoch"]], e["ms"], e["ms"])
        if not values:
            groups.append([(e, 0, 1)])
            continue
        change, ratio = values
        # Keep successive possessions apart unless each has its own change in kit.
        can_join = False
        if groups:
            first, last = groups[-1][0][0], groups[-1][-1][0]
            can_join = (all(e[k] == last[k] for k in ("epoch", "hoop"))
                        and min(change, groups[-1][-1][1]) >= .30
                        and 600 <= e["ms"] - last["ms"] <= 30000
                        and e["ms"] - first["ms"] <= 75000)
        if not can_join:
            groups.append([])
        groups[-1].append((e, change, ratio))

    ranked = []
    since = 0
    last_board = None
    for group in groups:
        shots, changes, ratios = zip(*group)
        change, ratio = max(changes), min(ratios)
        fast = any(b["ms"] - a["ms"] <= 6000 for a, b in zip(shots, shots[1:]))
        if (change >= .40 or (change >= .30 and len(shots) >= 2 and (ratio <= .60 or fast or len(shots) >= 3))
                or (change >= .25 and ratio <= .40)):
            # With 2s and 3s, either side can reach 11 in 4 baskets or 13 in 5.
            # A plausible game length is a tie-break, never a required score.
            board = shots[0]["epoch"], shots[0]["hoop"]
            plausible = board == last_board and any(
                (target + 2) // 3 <= since <= 2 * ((target - 1) // 2) + 1 for target in (11, 13))
            tier = int(ratio <= .60) + int(len(shots) >= 3)
            item = dict(ids=[e["id"] for e in shots], change=round(change, 3), ratio=round(ratio, 3))
            ranked.append(((-tier, not plausible, -change), item))
            last_board = board
            since = 0
        else:
            if last_board != (shots[0]["epoch"], shots[0]["hoop"]):
                last_board = None
            since += len(group)
    return [data for _, data in sorted(ranked, key=lambda item: item[0])]
