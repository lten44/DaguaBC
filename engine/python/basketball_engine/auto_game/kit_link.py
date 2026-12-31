"""Second, independent test for an anonymous link between two verified lifts.

Both must match the same other body with their print masked. The competitors
include non-shooters and low confidence people, not just other released shots.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import hypot

import cv2
import numpy as np

from . import motif, sleeve
from .appearance import clothes
from .tracks import Scene, Person
from .media import frames
from .vision import Box, is_repeat


@dataclass(eq=False)
class Query:
    event: dict
    samples: list[sleeve.Sample]
    plain: np.ndarray
    hem: np.ndarray
    top: np.ndarray
    points: list

    @property
    def batch(self):
        return self.event["shooter"]["batch"]


def _keypoints(mark):
    # Only the complete two-component patch; never surrounding people or heads.
    stamp = (mark.pattern*255).astype(np.uint8)
    image = cv2.resize(cv2.copyMakeBorder(stamp, 5, 5, 5, 5, cv2.BORDER_CONSTANT), (100, 115))
    points, desc = cv2.SIFT_create(contrastThreshold=.035).detectAndCompute(image, None)
    if len(points) < 5:
        return None
    return np.array([p.pt for p in points]), desc


def _overlap(a, b):
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    def pairs(q, r):
        return {(m.queryIdx, m.trainIdx) for m, n in matcher.knnMatch(q[1], r[1], k=2)
                if m.distance < .75*n.distance}
    back = pairs(b, a)
    hits = [(a[0][i], b[0][j]) for i, j in pairs(a, b)
            if (j, i) in back and np.linalg.norm(a[0][i]-b[0][j]) < 14]
    # Several SIFT angles at one physical corner are only one observation.
    return all(len({(int(x//15), int(y//15)) for x, y in side}) >= 5
               for side in zip(*hits)) if hits else False


def _coherent(values, max_light, max_color):
    center = np.median(values, axis=0)
    return all(abs(v[0]-center[0]) <= max_light and np.linalg.norm(v[1:]-center[1:]) <= max_color
               for v in values)


def query(event, samples, base):
    if not samples or not hasattr(cv2, "SIFT_create"):
        return None
    legs = [s for s in samples if s.mark.hem is not None]
    if len(legs) < 3 or (legs[-1].pts-legs[0].pts)*base < .09:
        return None
    top, hem = [s.mark.top for s in samples], [s.mark.hem for s in legs]
    if not _coherent(top, 16, 5) or not _coherent(hem, 18, 5):
        return None
    points = [_keypoints(s.mark) for s in samples]
    if any(x is None for x in points):
        return None
    plain = np.stack([s.mark.plain for s in samples])
    if np.linalg.norm(plain-plain.mean(axis=0), axis=1).max() > .25:
        return None
    return Query(event, samples, plain, np.median(hem, axis=0), np.median(top, axis=0), points)


def agrees(a, b):
    if (not _coherent([a.hem, b.hem], 10, 3.5) or not _coherent([a.top, b.top], 9, 3)
            or np.linalg.norm(a.plain.mean(axis=0)-b.plain.mean(axis=0)) > .28
            or a.samples[0].mark.order != b.samples[0].mark.order
            or a.samples[0].mark.side != b.samples[0].mark.side):
        return False
    matches = np.array([[motif.compatible(s.mark, t.mark) for t in b.samples] for s in a.samples])
    if min((matches.sum(axis=0) >= 3).sum(), (matches.sum(axis=1) >= 3).sum()) < 3:
        return False
    shape = np.array([[_overlap(p, q) for q in b.points] for p in a.points])
    return bool(min(shape.sum(axis=0).min(), shape.sum(axis=1).min()) >= 3)


@dataclass
class Frame:
    pts: int
    boxes: list
    looks: np.ndarray


def see(image, t, people, sx, sy):
    """Also keep low-confidence competing clothes. Never feed them to the tracker."""
    boxes, looks = [], []
    for p in people:
        b = p.box
        if b.conf < .12 or b.h < 110:
            continue
        look = p.look if p.look is not None else clothes(image, b.scale(1/sx, 1/sy))
        if look is not None:
            boxes.append(b)
            looks.append(look)
    if len(boxes) >= 2:
        return Frame(t, boxes, np.stack(looks))


def scores(q, frame):
    return np.median(np.linalg.norm(q.plain[:, None, :]-frame.looks[None, :, :], axis=2), axis=0)


def _nested(p, q):
    outer, inner = sorted((p, q), key=lambda z: z.w*z.h, reverse=True)
    return (outer.conf > inner.conf and inner.conf < .35 and outer.l <= inner.l
            and outer.r >= inner.r and outer.t <= inner.t and outer.b >= inner.b
            and abs(outer.x-inner.x) < .22*outer.w)


def choose(a, b, frame, verified=()):
    left, right = scores(a, frame), scores(b, frame)
    # A second plausible kit is a veto even at a lower detector score. The
    # only partial-box exception needs this exposure's verified print.
    possible = np.flatnonzero(np.minimum(left, right) <= .385)
    for i, j in combinations(possible, 2):
        p, q = frame.boxes[i], frame.boxes[j]
        if p.iou(q) >= .82:
            continue
        if _nested(p, q) and any(p.l < x < p.r and q.l < x < q.r and
                                 p.t < y < p.b and q.t < y < q.b for x, y in verified):
            continue
        return False
    i = int(left.argmin())
    if i != right.argmin() or len(left) < 3 or frame.boxes[i].conf < .40:
        return None
    cost = max(left[i], right[i])
    margins = [np.partition(s, 1)[1]-s[i] for s in (left, right)]
    if cost <= .38 and min(margins) >= .09:
        return frame.boxes[i], float(cost), float(min(margins))
    return None


def _visible(mark, image, origin, scene, box, shots, base):
    """Verify another garment view. It must not claim a shot, old name or group."""
    x, y = mark.center+origin
    if not (abs(x-box.x) <= .28*box.w and .22 <= (y-box.t)/box.h <= .51):
        return False
    for release in shots:
        if abs(release["pts"]-scene.pts)*base <= .65:
            actual = Box(*release["box"])
            if abs(actual.x-x) <= max(.60*box.w, .54*actual.w):
                return False
    for p in scene.balls:
        if p.conf < .18 or hypot(x-p.x, y-p.y) > 5.4*mark.size:
            continue
        if p.y >= box.t-.12*box.h:
            return False
        ball = (p.x-origin[0], p.y-origin[1], p.d, p.conf)
        if sleeve._connected(mark, image, ball, np.full(image.shape[:2], 255, dtype=np.uint8)):
            return False
    return True


def _verify(block, shots, scenes, left, right, tools, video):
    """The same complete print must move through every off-ball exposure."""
    boxes = [b for t, b, _, _ in block]
    x = max(0, 2*round(min(b.x-1.55*b.w for b in boxes)/2))
    y = max(0, 2*round(min(b.t-.58*b.h for b in boxes)/2))
    r = min(video.width, 2*round(max(b.x+1.55*b.w for b in boxes)/2))
    z = min(video.height, 2*round(max(b.b for b in boxes)/2))
    shots_at = {t: b for t, b, _, _ in block}
    previous = last = before = None
    seen = {}
    for f in frames(tools, video, block[0][0], block[-1][0]+1, crop=(x, y, r-x, z-y), width=4096):
        if previous is not None and is_repeat(previous, f.image):
            continue
        previous = f.image
        marks = motif.read(f.image) if f.pts in shots_at else []
        if len(marks) > 1:
            return None
        if not marks:
            last = None
            seen.clear()
            continue
        mark = marks[0]
        if (not _visible(mark, f.image, (x, y), scenes[f.pts], shots_at[f.pts], shots, video.base)
                or any(sum(motif.compatible(mark, s.mark) for s in q.samples) < 2 for q in (left, right))):
            return None
        gray = cv2.cvtColor(f.image, cv2.COLOR_BGR2GRAY)
        if last is not None and not sleeve._follow(last, mark, before, gray):
            return None
        last, before = mark, gray
        seen[f.pts] = mark
        if len(seen) >= 3 and (f.pts-next(iter(seen)))*video.base >= .09:
            return seen
    return None


def _runs(frameset, scenes, a, b, base, reserved):
    """An unobserved instant, competitor or tracking break interrupts a run."""
    verified = {s.pts: [s.mark.center] for q in (a, b) for s in q.samples}
    spans, block = [], []
    rows = {f.pts: f for f in frameset}
    for t in scenes:
        m = choose(a, b, rows[t], verified.get(t, ())) if t in rows else None
        if m is False:
            return None
        if reserved:
            continue
        if not m or min(abs(t-s.samples[0].pts)*base for s in (a, b)) < 3:
            block = []
            continue
        box, cost, gap = m
        if block and ((t-block[-1][0])*base > .078 or box.iou(block[-1][1]) < .66):
            block = []
        block.append((t, box, cost, gap))
        while (t-block[0][0])*base > .32:
            block.pop(0)
        if len(block) >= 3 and (t-block[0][0])*base >= .09:
            if spans and block[0][0] == spans[-1][0][0]:
                spans[-1] = block.copy()
            elif not spans or block[0][0] > spans[-1][-1][0]:
                spans.append(block.copy())
    return spans


def independent(a, b, gallery, reserved, contexts, releases, tools, video, check):
    """Both masked searches must win on the same visible person in two other windows."""
    lo = min(a.samples[0].pts, b.samples[0].pts)
    hi = max(a.event["pts"], b.event["pts"])
    ranked = []
    for batch, frameset in gallery.items():
        check()
        scenes = {s.pts: s for s in contexts[batch] if lo <= s.pts <= hi}
        spans = _runs(frameset, scenes, a, b, video.base, batch in reserved)
        if spans is None:
            return None
        for block in spans:
            ranked.append((min(p[3] for p in block), batch, block, scenes))
    witnesses = []
    # No quadratic video reread for long matches or dozens of similar shirts.
    attempts = {}
    for _, batch, block, scenes in sorted(ranked, key=lambda record: -record[0]):
        if attempts.get(batch, 0) >= 2 or sum(attempts.values()) >= 6:
            continue
        attempts[batch] = attempts.get(batch, 0)+1
        check()
        seen = _verify(block, releases, scenes, a, b, tools, video)
        if not seen:
            continue
        marks = list(seen.values())
        block = [row for row in block if row[0] in seen]
        record = dict(batch=batch, start=block[0][0], end=block[-1][0],
                      hits=[dict(pts=t, box=r.rounded(), cost=round(c, 3), margin=round(m, 3))
                            for t, r, c, m in block])
        for earlier, other in witnesses:
            lag = max(earlier["start"], record["start"])-min(earlier["end"], record["end"])
            if (earlier["batch"] != batch and lag*video.base >= 3
                    and all(any(motif.compatible(m, n) for n in other) for m in marks)
                    and all(any(motif.compatible(n, m) for m in marks) for n in other)):
                return [earlier, record]
        witnesses.append((record, marks))
        attempts[batch] = 2
    return None


def certify(z, guard, tracks, strict, reverse):
    """A lost track after release is tolerable; a disputed possession is not."""
    a = z.selected
    b = guard.selected if guard else None
    if (not a or not b or len(z.choices) != 1 or len(guard.choices) != 1 or a.score < .90
            or (a.pts, a.ball, a.held, a.depart) != (b.pts, b.ball, b.held, b.depart)
            or len(a.held) < 4 or len(a.depart) < 3):
        return None
    original = tracks.traces[a.key].points
    second = strict.traces[b.key].points
    key = next((j for j, p in reverse.at[-a.pts].items() if p is original[a.pts]), None)
    if key is None:
        return None
    back = reverse.traces[key].points
    result = {}
    for t in [*a.held, a.pts]:
        if (t not in original or second.get(t) is not original[t] or back.get(-t) is not original[t]
                or (t, a.key) in tracks.ambiguous or (t, b.key) in strict.ambiguous
                or (-t, key) in reverse.ambiguous):
            return None
        result[t] = original[t].box
    return result


def eligible(e, direct):
    s, ident = e["shooter"], e["identity"]
    r = s.get("release")
    if (not r or e["result"] != "likely" or e["conflicts"] or ident.get("group")
            or ident["reason"] not in ("unclear_kit", "track_disagreement")
            or s.get("print_conflict") or s.get("ownership", {}).get("hidden_owner")
            or s.get("diagnostics", {}).get("arrivals") != 1 or not s.get("path")
            or any(s.get(k) for k in ("challenge", "phases", "edge", "first_impact", "pre_cover"))
            or s.get("diagnostics", {}).get("competing_ball")
            or any(e.get(k) for k in ("projection", "shot_anchor", "launch_probe"))):
        return False
    if r.get("method") == "elevated_arm":
        # The original search counts all rejected lifts. The independently
        # verified elevated arm has exact flanks and a measured first wrist.
        reach = s.get("reach", {})
        return bool(reach.get("separated") and reach.get("before") and reach.get("first_wrist"))
    return (not r.get("method") and bool(direct) and not s["diagnostics"].get("disputed_hold")
            and not any(s["ownership"].get(k) for k in ("split", "missing")))


def _on_body(mark, box):
    x, y = mark.center
    return (box.conf >= .4 and 6.5 <= box.h/mark.size <= 13.
            and abs(x-box.x) <= .32*box.w and .20 <= (y-box.t)/box.h <= .54)


def belongs(samples, event, direct, scenes):
    points = {s.pts: s.mark for s in samples}
    if event["shooter"]["release"].get("method") != "elevated_arm":
        return (direct and set(direct) == points.keys()
                and all(_on_body(points[t], box) for t, box in direct.items()))
    # The elevated position has no trusted body box. It can only use the
    # earlier separated bodies from that same verified arm's motion.
    reach = event["shooter"]["reach"]
    stamps = reach["separated"][0]
    if len(stamps) < 3 or [p["pts"] for p in reach["before"]] != stamps:
        return False
    for p in reach["before"]:
        t, box = p["pts"], Box(*p["box"])
        if (t not in points or not _on_body(points[t], box)
                or _on_body(points[t], Box(*p["rival"]))
                or not any(body.box.rounded() == p["box"] for body in scenes[t].people)):
            return False
    return True


def covered(game, key, start, end):
    epoch, hoop = key
    until = start
    for row in game["coverage"]:
        if row["end"] <= start or row["start"] > end:
            continue
        if (row["state"] != "sampled" or row["epoch"] != epoch or hoop not in row["hoops"]
                or row["start"] > until):
            return False
        until = row["end"]
    return until > end


def _supporting(q):
    return dict(frames=[dict(pts=s.pts, xy=[round(float(x), 2) for x in s.mark.center],
                             hem=s.mark.hem is not None, arm=sorted(s.sides)) for s in q.samples])


def _related(a, b):
    return (np.linalg.norm(a.plain.mean(axis=0)-b.plain.mean(axis=0)) <= .38
            or any(motif.compatible(s.mark, t.mark) for s in a.samples for t in b.samples))


def assign(game, queries, gallery, contexts, tools, video, check, entries):
    """No greedy bridges. Only a complete compatible component may receive a suggestion."""
    releases = [r for e in game["events"] if (r := e["shooter"].get("release"))]
    base = video.base
    pending = list(queries)
    while pending:
        check()
        component = [pending.pop()]
        for member in component:
            for q in pending[:]:
                if _related(member, q):
                    component.append(q)
                    pending.remove(q)
        if len(component) < 2:
            continue
        key = (component[0].event["epoch"], component[0].event["hoop"])
        start = min(q.samples[0].pts for q in component)
        end = max(q.event["pts"] for q in component)
        if ((end-start)*base > 150 or not covered(game, key, start, end)
                or any((q.event["epoch"], q.event["hoop"]) != key
                       or q.event["identity"].get("group") for q in component)):
            continue
        if any(entry.epoch == key[0] and entry.hoop == key[1] and
               min(np.median(np.linalg.norm(q.plain-entry.style.vector, axis=1))
                   for q in component) <= .38 for entry in entries):
            continue
        reserved = {q.batch for q in component}
        proof = []
        for a, b in combinations(component, 2):
            if (a.batch == b.batch or abs(a.samples[0].pts-b.samples[0].pts)*base < 3
                    or not agrees(a, b)):
                break
            witnesses = independent(a, b, gallery, reserved, contexts, releases, tools, video, check)
            if not witnesses:
                break
            proof.append(dict(events=sorted((a.event["id"], b.event["id"])), views=witnesses))
        else:
            key_id = min(component, key=lambda q: (q.event["pts"], q.event["id"])).event["id"]
            for q in component:
                q.event["shooter"]["kit_validation"] = dict(**_supporting(q), matches=proof)
                q.event["identity"] = dict(group="g-"+key_id, reason="kit_print")


class Survey:
    """The current run only. Reuse existing person detections, including weak rivals."""

    def __init__(self, work):
        batches = {}
        for i, (h, _, _, events) in enumerate(work):
            if (len(work) >= 4 and h["competition_ready"] and not h.get("conflicts") and not h.get("rim_checks")
                    and any(e["result"] == "likely" and not e["conflicts"] for e in events)):
                batches.setdefault((h["epoch"], h["id"]), []).append(i)
        self.scopes = {key: ids for key, ids in batches.items() if len(ids) >= 4}
        self.gallery = {i: [] for ids in self.scopes.values() for i in ids}
        self.scenes = {}
        self.direct = {}

    def collect(self, batch, scenes):
        # Do not keep appearance vectors twice, or store raw frames.
        if batch in self.gallery:
            self.scenes[batch] = [Scene(s.pts, [Person(p.box) for p in s.people], s.balls, s.rim)
                                  for s in scenes]

    def evaluate(self, game, tools, video, check, entries):
        for ids in self.scopes.values():
            gallery = {i: self.gallery[i] for i in ids}
            selected = [e for e in game["events"] if e["shooter"].get("batch") in gallery
                        and eligible(e, self.direct.get(e["id"]))]
            if len(selected) < 2:
                continue
            probes = []
            for e in selected:
                check()
                batch = e["shooter"]["batch"]
                scenes = self.scenes[batch]
                balls = sleeve.interval(e, scenes, video.base)
                if not balls:
                    continue
                wrist = e["shooter"].get("reach", {}).get("first_wrist")
                samples = sleeve.burst(tools, video, balls, wrist)
                q = query(e, samples, video.base)
                if q and belongs(samples, e, self.direct.get(e["id"]), {s.pts: s for s in scenes}):
                    probes.append(q)
            assign(game, probes, gallery, self.scenes, tools, video, check, entries)
