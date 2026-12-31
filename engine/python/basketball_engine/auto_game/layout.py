"""Advisory grouping of repeated image positions. No inference of person identity."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations

import numpy as np


@dataclass(eq=False)
class Position:
    hoop: dict
    rank: int
    center: np.ndarray
    neighbors: set[str]
    stamps: tuple[int, ...]


def _stationary(h, rows, base):
    if (len(rows) < 15 or len(rows) < .62*h["samples"] or
            len({r for _, r, _, _ in rows}) != 1):
        return None
    duration = h["last"]-h["start"]
    stamps = sorted(t for t, *_ in rows)
    if ((stamps[-1]-stamps[0])*base < 8 or
            any(not any(i*duration <= 3*(t-h["start"]) < (i+1)*duration for t in stamps)
                for i in range(3))):
        return None
    shapes = np.stack([shape for _, _, shape, _ in rows])
    center = np.median(shapes, axis=0)
    error = np.abs((shapes-center)/center[:, 2:])
    if (np.quantile(error, .95, axis=0) > [.16, .12, .21]).any():
        return None
    # One large excursion in a short but otherwise stable shot can hide a
    # temporary swap. Check the actual target independently of the medians.
    rank = rows[0][1]
    if (error[:, rank, :].max(axis=0) > [.42, .27, .44]).any():
        return None
    counts = Counter(k for _, _, _, ids in rows for k in ids if k != h["id"])
    continuous = {k for k, n in counts.items() if n >= .70*len(rows)}
    return Position(h, rank, center, continuous, tuple(stamps))


def _pair(a: Position, b: Position, lookup: dict):
    x, y = a.hoop, b.hoop
    if (x["epoch"] != y["epoch"] or a.rank != b.rank or
            max(x["start"], y["start"]) <= min(x["verified"], y["verified"])):
        return False
    # At least one other independently observed landmark must actually span
    # both fragments, not just occupy a similar position in a later shot.
    if not any(lookup[k]["start"] <= min(a.stamps[0], b.stamps[0]) and
               lookup[k]["last"] >= max(a.stamps[-1], b.stamps[-1])
               for k in a.neighbors & b.neighbors):
        return False
    delta = a.center-b.center
    widths = np.minimum(a.center[:, 2], b.center[:, 2])
    if (np.abs(delta)/widths[:, None] > [.33, .15, .21]).any():
        return False
    # Bound differential motion between the three actual rim positions.
    residual = delta[:, :2]-np.median(delta[:, :2], axis=0)
    return bool(np.all(np.abs(residual)/widths[:, None] <= [.13, .10]))


def positions(hoops: list[dict], moving: set[int], base) -> dict:
    """Use synchronized observations only. Never read candidate or shot counts."""
    lookup = {h["id"]: h for h in hoops}
    samples = defaultdict(list)
    for key, h in lookup.items():
        if (h["epoch"] in moving or h["manual"] or h["conflicts"] or h["median_conf"] < .42
                or (h["last"]-h["start"])*base < 6):
            continue
        local = set(h["local_updates"])
        for t, l, top, r, _, conf in h["observations"]:
            if conf >= .35 and t not in local and r-l >= 12:
                samples[h["epoch"], t].append(((l+r)/2, top, r-l, key))
    records = defaultdict(list)
    for (_, t), row in samples.items():
        if len(row) != 3:
            continue
        row.sort()
        if any(b[0]-a[0] < 2*max(a[2], b[2]) for a, b in zip(row, row[1:])):
            continue
        shape = np.array([point[:3] for point in row])
        ids = tuple(point[3] for point in row)
        for rank, key in enumerate(ids):
            records[key].append((t, rank, shape, ids))
    candidates = defaultdict(list)
    for key, rows in records.items():
        h = lookup[key]
        if h["competition_ready"] and (p := _stationary(h, rows, base)):
            candidates[h["epoch"], p.rank].append(p)
    result = {}
    for items in candidates.values():
        if len(items) > 96:
            continue
        neighbors = {p: {p} for p in items}
        for a, b in combinations(items, 2):
            if _pair(a, b, lookup):
                neighbors[a].add(b)
                neighbors[b].add(a)
        for p, peers in neighbors.items():
            if len(peers) < 2 or any(neighbors[q] != peers for q in peers):
                continue
            first = min(peers, key=lambda q: q.hoop["start"])
            result[p.hoop["id"]] = dict(id="area-"+first.hoop["id"], rank=p.rank,
                                        observed=len(p.stamps), first=p.stamps[0], last=p.stamps[-1],
                                        anchors=sorted(p.neighbors), layout=p.center.round(2).tolist())
    return result


def choices(hoops, areas: dict, fixtures: dict) -> dict:
    """Keep the two independent kinds of advice separate, never concatenate them."""
    return {h["id"]: areas.get(h["id"], fixtures.get(h["id"], {})).get("id", h["id"])
            for h in hoops}


def recommend(hoops, slots, roles, events, rapid, base):
    """Suggest a region only where regular crowd observations and ball evidence agree.

    A busy second court is a reason to ask. A long-lived or centrally placed
    basket, a cluster of warm-up shots or an unobserved lane gets no bonus.
    """
    result = dict(roles)
    members = defaultdict(list)
    for h in hoops:
        members[h["epoch"], slots[h["id"]]].append(h)
    busy, evidence = {}, {}
    quick = {r[k] for r in rapid for k in ("first", "second")}
    for key, group in members.items():
        ids = {h["id"] for h in group}
        windows = defaultdict(Counter)
        for h in group:
            for row in h["activity"]["windows"]:
                windows[row["bin"]].update(row)
        active = {b for b, r in windows.items() if r["samples"] >= 6 and r["occupied"] >= 4
                  and r["active"] >= 3}
        observed = {b for b, r in windows.items() if r["samples"] >= 6}
        busy[key] = active
        evidence[key] = observed
        arrivals = sorted(e["pts"] for e in events if e["hoop"] in ids and
                          e["result"] == "likely" and not e["conflicts"] and e["id"] not in quick)
        independent = []
        for t in arrivals:
            if not independent or (t-independent[-1])*base >= 10:
                independent.append(t)
        qualifies = (len(active) >= 3 and len({b % 2 for b in active}) == 2 and
                     len(active)*6 >= len(observed) and len(independent) >= 2 and
                     all(h["competition_ready"] and not h["conflicts"] and
                         h["median_conf"] >= .45 for h in group))
        for h in group:
            h["role_evidence"] = dict(active_windows=len(active), observed_windows=len(observed),
                                      independent_arrivals=len(independent), supported=qualifies)
    sides = set()
    for key, group in members.items():
        if not group[0]["role_evidence"]["supported"]:
            continue
        rivals = [other for other in members if other[0] == key[0] and other != key and
                  evidence[other] & evidence[key]]
        # Do not use a shooter's visibility on one court to label another.
        contested = any(len(busy[other] & evidence[key]) >= 2 for other in rivals)
        if contested:
            for other in [key, *rivals]:
                for h in members[other]:
                    if result[h["id"]] == "suggested":
                        result[h["id"]] = "choose"
            continue
        for h in group:
            result[h["id"]] = "suggested"
        for other in rivals:
            for h in members[other]:
                k = h["id"]
                if result[k] == "suggested":
                    result[k] = "choose"
                if (result[k] == "choose" and not h["conflicts"] and not busy[other] and
                        len(evidence[other] & busy[key]) >= 3 and
                        len(evidence[other] & evidence[key]) >= .8*len(evidence[other]) and
                        not h["role_evidence"]["independent_arrivals"]):
                    sides.add(k)
    return result, sorted(sides)


def _before_loss(h, tracks, base, origin):
    """A separate observation slice. Never clear a track's conflict or extend a lock."""
    loss = h.get("first_conflict")
    if (not loss or h["conflicts"] != 1 or len(loss["detections"]) != 1 or len(loss["rivals"]) != 1
            or h["manual"] or not h["competition_ready"] or h.get("rescans") or h.get("rim_checks")
            or h["local_updates"] or h["verified"] != h["last"] or loss["pts"] <= h["verified"]):
        return None
    # A real second track, even one that later dies, is not a duplicate. Require
    # a one-exposure rival which also stopped at this very dispute.
    rival = tracks.get(next(iter(loss["rivals"])))
    if (rival is None or rival.epoch != h["epoch"] or rival.samples != 1 or rival.conflicts != 1
            or not rival.first_conflict or rival.first_conflict[0] != loss["pts"]
            or set(rival.first_conflict[2]) != {h["id"]} or len(rival.first_conflict[1]) != 1
            or rival.first != rival.verified or rival.first != h["last"]
            or (loss["pts"]-rival.first)*base > .56):
        return None
    raw = [row for row in h["observations"] if row[0] < rival.first]
    if len(raw) < 15 or (rival.first-raw[-1][0])*base > .56:
        return None
    last = raw[-1][0]
    # Only complete, independent activity bins on this side of the loss.
    windows = [w for w in h["activity"]["windows"]
               if (h["start"]-origin)*base <= w["bin"]*15 and (w["bin"]+1)*15 <= (last-origin)*base]
    return dict(id=h["id"], epoch=h["epoch"], start=h["start"], last=last, verified=last,
                observations=raw, samples=len(raw), median_conf=float(np.median([v[-1] for v in raw])),
                local_updates=[], manual=False, competition_ready=True, conflicts=0,
                activity=dict(windows=windows))


def replay_prefixes(hoops, all_tracks, roles, moving, events, rapid, base, origin):
    """Recover *playback* only after an independently supported stationary re-lock.

    Test the clipped interval against the same three-landmark geometry as the
    later recommendation, with its own crowd and ball evidence. Never hand the
    derived slice to selection, event recognition, player assignment or export.
    """
    tracks = {t.key: t for t in all_tracks}
    recorded = {h["id"] for h in hoops}
    proposals = {}
    for h in hoops:
        if (roles[h["id"]] != "choose" or h["epoch"] in moving or not h.get("first_conflict")
                or not recorded.isdisjoint(h["first_conflict"]["rivals"])):
            continue
        part = _before_loss(h, tracks, base, origin)
        if part:
            proposals[h["id"]] = part
    if not proposals:
        return {}
    # Avoid indirect matches through another recovered interval. Roles for
    # this counter-check start empty, and no two fragments pool their votes.
    trial = [proposals.get(h["id"], h.copy()) for h in hoops]
    areas = positions(trial, moving, base)

    def within(e):
        part = proposals.get(e["hoop"])
        return not part or (not e.get("projection") and part["start"] <= e["pts"] < part["last"]
                            and all(part["start"] <= t[0] < part["last"] for t in e["path"]))

    scoped = [e for e in events if within(e)]
    keys = {h["id"]: h["id"] for h in trial}
    advice, _ = recommend(trial, keys, dict.fromkeys(keys, "choose"), scoped, rapid, base)
    result = {}
    for h in hoops:
        key = h["id"]
        if key not in proposals or key not in areas or advice[key] != "suggested":
            continue
        part, site, loss = proposals[key], areas[key], h["first_conflict"]["pts"]
        peers = [q for q in hoops if q["epoch"] == h["epoch"] and q["id"] != key
                 and areas.get(q["id"], {}).get("id") == site["id"]]
        if not peers or not all(q["start"] > loss and roles[q["id"]] == "suggested"
                                and q.get("role_evidence", {}).get("supported") for q in peers):
            continue
        resume = min(q["start"] for q in peers)
        if (resume-loss)*base > 15 or any(
                q["epoch"] == h["epoch"] and roles[q["id"]] == "suggested"
                and q["start"] < resume and part["start"] <= q["verified"] for q in hoops):
            continue
        result[key] = dict(start=part["start"], end=part["last"], loss=loss,
                           resume=resume, matches=sorted(q["id"] for q in peers),
                           position=site, evidence=part["role_evidence"])
    return result
