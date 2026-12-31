"""Re-read a possible make at native resolution. Coordinates are in rim widths.

A bright net by itself proves nothing. Look for *new* fine, neutral strands
inside the tracked disk, the same ball leaving, and a persistent displacement
of the resting mesh. Preserve the source PTS of every piece of evidence.
"""
from __future__ import annotations

from math import hypot
from statistics import median

import cv2
import numpy as np

from . import rim_roll
from .events import Ball


def _texture(green, width):
    return green-cv2.GaussianBlur(green, (0, 0), .04*width)


def _rail(image, dx, dy, width):
    b, g, r = cv2.split(image)
    red = (r-g > 24) & (r-b > 15) & (r > 55)
    band = (abs(dx) < .39) & (dy > -.34) & (dy < .04)
    rows = np.flatnonzero((red & band).sum(1) >= .5*width)
    if len(rows) < .05*width or np.max(np.diff(rows)) > .10*width:
        return None
    return [int(rows[0]), int(rows[-1])]


def _components(img, ref, rim, region, *, above=False):
    """Independent color silhouettes, only when separable from the background."""
    x, y, w = rim
    b, g, r = cv2.split(img)
    change = np.abs(img-ref).mean(2)
    orange = ((r-g > 10) & (r-b > 21) & (g > 21) & (r < 205) & (change > 12) if above else
              (r-g > 12) & (r-b > 23) & (g > 22) & (r < 217) & (change > 14))
    mask = cv2.morphologyEx((region & orange).astype(np.uint8), cv2.MORPH_CLOSE,
                            np.ones((3, 3), np.uint8))
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    return [(float((u-x)/w), float((v-y)/w), float(area/w**2))
            for (*_, area), (u, v) in zip(stats[1:], centers[1:]) if area > .055*w*w]


def _wires(series, ref, dx, dy, w, event, base):
    found = []
    for t, x, y, size, _ in event["path"]:
        if not (-.04 <= (t-event["pts"])*base <= .16 and .12 <= y <= .76
                and abs(x) <= .62 and .34 <= size <= .70 and t in series):
            continue
        disk = (np.hypot(dx-x, dy-y) < size*.34) & (dy > .055)
        img = series[t].astype(np.float32)
        b, g, r = cv2.split(img)
        change = np.abs(img-ref).mean(2) > 15
        strands = disk & (g > 95) & (_texture(g, w) > 16) & (r-b < 61) & (b > 70)
        rows, cols = np.where(strands)
        if (len(rows) < max(8, .005*w*w) or np.ptp(rows) < .12*w or np.ptp(cols) < .15*w
                or np.mean(change[disk]) < .55 or np.mean(change[strands]) < .45):
            continue
        found.append([t, len(rows), int(np.ptp(cols)), int(np.ptp(rows)), int(change[strands].sum())])
    return found


def _displacement(series, ref, dx, dy, w, dt):
    # Check the *texture* of the resting lower net after the ball has gone.
    # Compare two intervals so an isolated bright object cannot qualify.
    hem = (abs(dx) < .27) & (dy > .39) & (dy < .75)
    side = (abs(dx) > .65) & (abs(dx) < 1.22) & (dy > -.56) & (dy < .62)
    texture = _texture(ref[:, :, 1], w)
    threads = (texture > 8) & hem
    if threads.sum() < .02*w*w or not side.any():
        return None
    scores = []
    for lo, hi in ((-.60, -.39), (-.33, -.14), (.32, .52), (.53, .72)):
        values = []
        for t in series:
            if not lo <= dt[t] < hi:
                continue
            img = series[t].astype(np.float32)
            delta = _texture(img[:, :, 1], w)-texture
            values.append([(delta[threads] < -6).mean(), np.abs(delta[hem]).mean(),
                           np.abs((img-ref)[side]).mean()])
        if len(values) < 4:
            return None
        scores.append(np.median(values, axis=0))
    old, new = np.max(scores[:2], axis=0), np.min(scores[2:], axis=0)
    if (old[0] > .22 or new[0] < max(.30, old[0]+.17) or new[1] < 1.42*old[1]
            or max(s[2] for s in scores) > 10):
        return None
    return [[round(float(x), 3) for x in row] for row in scores]


def covered_drop(series, rim, event, base, ref, dt, overlap, body, lip):
    """Recover the middle of a central descent missing from the detector.

    Do not interpolate a ball behind the threads. Measure a single changing
    warm region against *both* backgrounds, then count fine strands over
    that region in native images. Its bottom must meet the independent exit.
    """
    x, y, w = rim
    route = {p[0]: p[1:] for p in event["path"]}
    hits = [u for u, cx, cols in overlap if abs(cx) < .28 and len(cols) >= .25*w]
    seen = [hypot(a-route[u][0], b+(lip-y)/w-route[u][1]) for u, a, b, _ in body if u in route]
    if (len(hits) < 3 or max(hits) < event["pts"]-round(.04/base)
            or any(abs(a) > .34 for _, a, _, _ in body)
            or len(seen) < 4 or max(seen) > .17):
        return None
    yy, xx = np.indices(ref.shape[:2])
    dx, dy = (xx-x)/w, (yy-y)/w
    response = _displacement(series, ref, dx, dy, w, dt)
    if response is None:
        return None
    after = np.median([im for u, im in series.items() if .69 <= dt[u] < .97], axis=0).astype(np.float32)
    region = (abs(dx) < .32) & (dy > .055) & (dy < .95)
    path, wires = [], []
    for u, im in series.items():
        if not 0 <= dt[u] <= .25:
            continue
        frame = im.astype(np.float32)
        b, g, r = cv2.split(frame)
        mask = region.copy()
        for bg in (ref, after):
            mask &= (np.abs(frame-bg).mean(2) > 12) & (r-b > 10+bg[:, :, 2]-bg[:, :, 0])
        blobs = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        _, labels, stats, centers = cv2.connectedComponentsWithStats(blobs)
        ids = np.flatnonzero(stats[1:, -1] > .05*w*w)+1
        if not len(ids):
            continue
        if len(ids) != 1:
            return None
        idx, = ids
        cx, cy = centers[idx]
        area = int(stats[idx, -1])
        path.append([u, round(float((cx-x)/w), 4), round(float((cy-y)/w), 4), area])
        strands = ((labels == idx) & (g > 95) & (_texture(g, w) > 16)
                   & (r-b < 61) & (b > 70) & (np.abs(frame-ref).mean(2) > 15))
        rows, cols = np.where(strands)
        if len(rows) >= max(8, .003*w*w) and np.ptp(rows) > .06*w and np.ptp(cols) > .18*w:
            wires.append([u, len(rows), int(np.ptp(cols)), int(np.ptp(rows))])
    if (len(wires) < 2 or len(path) < 5 or path[0][2] > .45 or path[-1][2] < .75
            or (path[0][0]-hits[-1])*base > .075 or path[-1][0] < body[0][0]
            or abs(path[-1][1]-body[0][1]) > .16
            or any(a > .25*w*w or abs(cx) > .22 for _, cx, _, a in path)
            or any((q[0]-p[0])*base > .043 or abs(q[1]-p[1]) > .12 or not -.02 < q[2]-p[2] < .30
                   for p, q in zip(path, path[1:]))):
        return None
    return dict(mesh=wires, response=response, trace=path, rail_hits=hits)


def _outlet(series, ref, rim, dy, dt, event, wire):
    """Follow one connected orange body beyond the hem, or require an
    independently re-observed detector exit for a dim/occluded ball.
    """
    t = wire[0]
    route = {p[0]: p[1:] for p in event["path"]}
    start = route[t]
    chain = []
    for u, image in series.items():
        if u < t or dt[u] > .59:
            continue
        blobs = _components(image.astype(np.float32), ref, rim, dy > .14)
        if len(blobs) > 1:
            return None
        if not blobs:
            if chain:
                break
            continue
        x, y, area = blobs[0]
        if not chain:
            if dt[u]-dt[t] > .05:
                # A delayed, partially lit exit may already be measured by
                # the detector. A body elsewhere is affirmative counterevidence.
                if u not in route or hypot(x-route[u][0], y-route[u][1]) > .18:
                    return None
                break
            if hypot(x-start[0], y-start[1]) > .21:
                return None
        else:
            _, px, py, _ = chain[-1]
            if hypot(x-px, y-py) > .41 or y-py < -.10:
                return None
        if u in route and hypot(x-route[u][0], y-route[u][1]) > .18:
            return None
        if area > .39:
            return None
        chain.append([u, round(x, 4), round(y, 4), round(area, 4)])
        if y > 1.12 and len(chain) >= 4:
            if y-start[1] < .64 or any(q[3] < .08 for q in chain[-3:]):
                return None
            return dict(body=chain)
    # Occlusion through the mesh can interrupt the color detector. Demand
    # two mesh exposures and a coherent lower track in the very same view.
    lower = [p for p in event["path"] if p[0] in dt and 0 < dt[p[0]] < .38 and p[2] > .82]
    if (chain or len(lower) < 4 or lower[0][0] <= t or dt[lower[0][0]]-dt[t] > .18
            or abs(lower[0][1]-start[0]) > .38 or lower[-1][2] < 1.28
            or any(abs(x) > .54 or not .35 <= d <= .71 for _, x, y, d, _ in lower)
            or any(dt[v[0]]-dt[u[0]] > .075 or v[2] < u[2]-.03 or abs(u[1]-v[1]) > .18
                   for u, v in zip(lower, lower[1:]))):
        return None
    # A delayed colour match does not excuse a second body later.
    # Test every intervening frame. Interpolate only between measurements
    # on the same already-validated short section of the track.
    anchors = [p for p in event["path"] if t <= p[0] <= lower[-1][0]]
    for u, image in series.items():
        if not t < u <= lower[-1][0]:
            continue
        blobs = _components(image.astype(np.float32), ref, rim, dy > .14)
        if not blobs:
            continue
        if len(blobs) != 1 or blobs[0][2] > .39:
            return None
        x, y, _ = blobs[0]
        if u in route:
            a, b = route[u][:2]
        else:
            pair = next(((p, q) for p, q in zip(anchors, anchors[1:]) if p[0] < u < q[0]), None)
            if not pair or dt[pair[1][0]]-dt[pair[0][0]] > .075:
                return None
            p, q = pair
            a, b = (p[j]+(q[j]-p[j])*(u-p[0])/(q[0]-p[0]) for j in (1, 2))
        if hypot(x-a, y-b) > .18:
            return None
    return dict(track=[p[0] for p in lower])


def measure(series, rim, event, base):
    x, y, w = rim
    t = event["pts"]
    stamps = list(series)
    if (t not in series or not 44 <= w <= 144 or (t-stamps[0])*base < .78
            or (stamps[-1]-t)*base < .85 or any(not 0 < (b-a)*base <= .043
                                                 for a, b in zip(stamps, stamps[1:]))):
        return None
    dt = {u: float((u-t)*base) for u in series}
    yy, xx = np.indices(series[t].shape[:2])
    dx, dy = (xx-x)/w, (yy-y)/w
    spans, refs, rails = [], [], []
    for lo, hi in ((-.86, -.61), (.69, .97)):
        group = [p for p in stamps if lo <= dt[p] < hi]
        if len(group) < 4:
            return None
        spans.append([group[0], group[-1]])
        ref = np.median([series[p] for p in group], axis=0).astype(np.float32)
        rail = _rail(ref, dx, dy, w)
        if not rail:
            return None
        rails.append(rail)
        refs.append(ref)
    if abs(rails[0][0]-rails[1][0]) > .045*w:
        return None
    wires = _wires(series, refs[0], dx, dy, w, event, base)
    if not wires:
        return None
    reaction = _displacement(series, refs[0], dx, dy, w, dt)
    if reaction is None:
        return None
    outlet = _outlet(series, refs[0], rim, dy, dt, event, wires[0])
    if not outlet or ("track" in outlet and len(wires) < 2):
        return None
    return dict(background=spans, rail=rails, mesh=wires, response=reaction, outlet=outlet)


def first_impact(series, rim, event, early, proof, base):
    """Trace an uninterrupted roll back from a verified downward passage.

    The independent silhouette must reverse at opposite sides of the iron,
    rise and return to the measured incoming track. A nearby trigger alone
    is not enough to assign two observations to one attempt.
    """
    t = event["pts"]
    seed, = early["seeds"]
    head = seed["evidence"]
    if (len(head) != 2 or seed.get("track") is None or seed.get("hold")
            or not head[0][0] < head[1][0] == early["pts"] < event["path"][0][0]
            or not .38 < head[0][3] < .70 or head[0][4] < .45 or "body" not in proof["outlet"]):
        return None
    _, y, w = rim
    a, b = proof["background"][-1]
    ref = np.median([im for u, im in series.items() if a <= u <= b], axis=0).astype(np.float32)
    above = (np.indices(ref.shape[:2])[0]-y)/w < -.08
    path = {p[0]: p[1:] for p in event["path"]}
    diameter = float(median(p[3] for p in event["path"]))
    line, overlap = [], []
    for u, image in series.items():
        if not -.71 <= (u-t)*base < 0:
            continue
        components = _components(image.astype(np.float32), ref, rim, above, above=True)
        if len(components) != 1:
            return None
        x, v, area = components[0]
        if not line and v < -.75:
            continue
        if not .085 < area < .32:
            return None
        if u in path:
            if hypot(x-path[u][0], v-path[u][1]) > .13:
                return None
            overlap.append(u)
        line.append(Ball(u, x, v, diameter, 1.))
    turns = rim_roll._turn(line, head[0][0], base)
    if not turns or len(overlap) < 5 or not overlap[0] <= turns[-1] < overlap[-1]:
        return None
    checks = {q.pts: q for q in line}
    if (any(p[0] not in checks or abs(p[1]-checks[p[0]].x) > .14 for p in head)
            or abs(checks[head[0][0]].y-head[0][2]) > .14
            or abs(early["pts"]-turns[1])*base > .09):
        return None
    return dict(turns=turns, shared=overlap, silhouette=[[q.pts, round(q.x, 4), round(q.y, 4)]
                                                      for q in line], descent=t)


def _profile(image, row, cols, step):
    g = image[:, :, 1]
    mid = g[row-1:row+2, cols]
    curve = abs(mid-(g[row-step-1:row-step+2, cols]+g[row+step-1:row+step+2, cols])*.5)
    slope = abs(np.diff(mid, axis=0))
    return [round(float(np.median(a.max(axis=0))), 2) for a in (curve, slope)]


def foreground(series, rim, event, base):
    """Positive evidence of a ball *in front*, even if the net was moving.

    Require an uninterrupted overhang beyond the hoop, erasure of the
    independently located front rail twice, then of the upper and lower
    strands. A failed positive test alone can never demote a shot.
    """
    from .front_of_rim import _front

    x, y, w = rim
    t = event["pts"]
    stamps = list(series)
    if (t not in series or not 44 <= w <= 144 or (t-stamps[0])*base < .78 or (stamps[-1]-t)*base < .85
            or any(not 0 < (b-a)*base <= .043 for a, b in zip(stamps, stamps[1:]))):
        return None
    index = stamps.index(t)
    ticks = stamps[index-1:index+3]
    path = {p[0]: p[1:] for p in event["path"]}
    if len(ticks) != 4 or any(u not in path for u in ticks):
        return None
    disk = [path[u] for u in ticks]
    sign = 1 if disk[1][0] > 0 else -1
    if (not disk[0][1] < 0 <= disk[1][1] < .15 < disk[2][1] < .45 < disk[3][1] < .84
            or any(q[3] < .55 or not .38 < q[2] < .75 or q[0]*sign+.5*q[2] < .56 for q in disk)
            or any(abs(q[0]-p[0]) > .08 or abs(q[2]-p[2]) > .06 for p, q in zip(disk, disk[1:]))):
        return None
    step = max(2, round(.055*w))
    refs, lips = [], []
    for lo, hi in ((-.86, -.61), (.69, .97)):
        group = [im for u, im in series.items() if lo <= (u-t)*base < hi]
        if len(group) < 4:
            return None
        ref = np.median(group, axis=0).astype(np.float32)
        lip = _front(ref, x, y, w, step)
        if lip is None:
            return None
        lips.append(lip)
        refs.append(ref)
    if abs(lips[0]-lips[1]) > 1:
        return None
    yy, xx = np.indices(series[t].shape[:2])
    dx, dy = (xx-x)/w, (yy-y)/w
    control = (abs(dx) > .75) & (abs(dx) < 1.12) & (abs(dy) < .8)
    if not control.any() or np.abs((refs[0]-refs[1])[control]).mean() > 9:
        return None
    iron, strands, overhang = [], [], []
    for i, (u, (a, b, d, _)) in enumerate(zip(ticks, disk)):
        im = series[u].astype(np.float32)
        band = (sign*dx > .515) & (sign*dx < .62) & (abs(dy-b) < .08)
        warm = (im[:, :, 2]-im[:, :, 0] > 42)
        if not band.any():
            return None
        support = min(float((warm & (np.abs(im-ref).mean(2) > 22))[band].mean()) for ref in refs)
        if support < .32:
            return None
        overhang.append(round(support, 3))
        if i < 2:
            cols = (abs(dx[0]-a) < .27*d) & (abs(dx[0]) < .44)
            if cols.sum() < .2*w or abs(y+w*b-lips[0]) > .4*d*w:
                return None
            pairs = [_profile(q, lips[0], cols, step) for q in [*refs, im]]
            if (any(c < 35 or s < 22 for c, s in pairs[:2]) or pairs[2][0] > 12 or pairs[2][1] > 6
                    or any(pairs[2][0] > .25*p[0] for p in pairs[:2])):
                return None
            iron.append([u, *pairs])
        else:
            mask = (abs(dx) < .35) & (dy > .09) & (dy < .72) & (np.hypot(dx-a, dy-b) < d*.34)
            visible = [int(((_texture(q[:, :, 1], w) > 13) & mask).sum()) for q in [*refs, im]]
            if (min(visible[:2]) < max(8, .002*w*w) or visible[2] > .10*min(visible[:2])
                    or warm[mask].mean() < .9):
                return None
            strands.append([u, *visible])
    return dict(method="foreground_overhang", previous=event["reason"], lip=lips, iron=iron,
                strands=strands, overhang=overhang)


def screen(series, rim, event, base):
    """Veto a centred *review* prompt only with an observed screen.

    This view has a bright board behind a red front edge. The moving disk
    cuts that edge in two frames, then hides separate regions of the mesh.
    Also require the original texture to reappear and stay in place.
    """
    from .occlusion import _edge, projection

    t = event["pts"]
    x, y, w = rim
    times = list(series)
    if (t not in series or not 44 <= w <= 144 or (t-times[0])*base < .78 or (times[-1]-t)*base < .85
            or any(not 0 < (v-u)*base <= .043 for u, v in zip(times, times[1:]))):
        return None
    images = [series[u] for u in times if -.84 <= (u-t)*base < -.54]
    late = [series[u].astype(np.float32) for u in times if .19 <= (u-t)*base < .80]
    if len(images) < 5 or len(late) < 8:
        return None
    ref = np.median(images, axis=0).astype(np.float32)
    p = projection(ref, (x, y), w)
    end = projection(np.median(late, axis=0), (x, y), w)
    if p is None or end is None or abs(p.lip-end.lip) > 1:
        return None
    dx, dy = p.horizontal, (p.rows-y)/w
    mesh = (abs(dx) < .30) & (dy > .13) & (dy < .69)
    quiet = [float(np.abs(im-ref)[mesh].mean()) for im in late]
    if p.green[mesh].std() < 16 or max(quiet) > 7:
        return None
    rail = []
    chroma = []
    panels = []
    path = {q[0]: q[1:] for q in event["path"]}
    high = _texture(p.green, w) > 12
    for u in times:
        if u not in path or not -.10 <= (u-t)*base <= .13:
            continue
        a, b, d, confidence = path[u]
        if abs(a) > .23 or not .45 <= d <= .80 or confidence < .62:
            continue
        im = series[u].astype(np.float32)
        g, rb = im[:, :, 1], im[:, :, 2]-im[:, :, 0]
        offset = b+(y-p.lip)/w
        if abs(offset) <= .23:
            cols = (abs(dx[0]-a) < .25*d) & (abs(dx[0]) < .30)
            if cols.sum() < .19*w:
                continue
            cut = np.abs(_edge(g, rb, p.step)[p.lip, cols]).mean()
            was = min(p.edge[cols].mean(), end.edge[cols].mean())
            if was < 42 or g[p.lip-2:p.lip+3, cols].std() >= 13:
                continue
            row = [u, offset, round(float(was), 2), round(float(cut), 2)]
            if cut <= min(13, .22*was):
                rail.append(row)
            # A shaded ball can carry a luminance gradient even while the
            # red lip disappears. Require its colour to vanish continuously
            # across the crossing, and later require three hidden net panels.
            band = slice(p.lip+p.step-1, p.lip+p.step+2)
            red = min(float(np.median((plane.red-plane.green)[band, cols])) for plane in (p, end))
            now = float(np.median((im[:, :, 2]-g)[band, cols]))
            if red >= 48 and 8 < now < .40*red and cut < .32*was:
                chroma.append([*row, round(red, 2), round(now, 2)])
        elif .14 <= b <= .69:
            mask = mesh & (np.hypot(dx-a, dy-b) < .305*d)
            threads = int(high[mask].sum())
            seen = int((_texture(g, w)[mask] > 12).sum())
            if (threads >= .005*w*w and seen <= .06*threads and rb[mask].mean() > 12
                    and np.abs(im-ref)[mask].mean() > 18):
                panels.append([u, b, threads, seen])
    if (len(chroma) >= 3 and len(panels) >= 3 and not any(p[3] for p in panels)
            and any(c[0] in {r[0] for r in rail} for c in chroma)
            and all(0 < (b[0]-a[0])*base <= .043 and b[1] > a[1] for a, b in zip(chroma, chroma[1:]))):
        rail = chroma
    for before, after in zip(rail, rail[1:]):
        if (not before[1] < 0 <= after[1] or (after[0]-before[0])*base > .043
                or len(panels) < 2 or not after[0] < panels[0][0] <= t+round(.05/base)
                or panels[0][1] > .30 or panels[-1][1] < .49
                or any(q[1] <= a[1] or (q[0]-a[0])*base > .043 for a, q in zip(panels, panels[1:]))):
            continue
        return dict(method="foreground_screen", previous=event["reason"], lip=[p.lip, end.lip],
                    iron=[before, after], strands=panels, recovery=round(max(quiet), 2))
    return None


def stationary_rail(series, rim, t, base):
    """A duplicate detector box may outlast the official hoop lock.

    Require the measured red lip and both independently textured ends of
    the same backboard to stay put in *every* post-crossing frame.
    """
    x, y, w = rim
    group = [a for u, a in series.items() if -.85 <= (u-t)*base <= -.61]
    if len(group) < 4:
        return None
    ref = np.median(group, axis=0).astype(np.float32)
    yy, xx = np.indices(ref.shape[:2])
    dx, dy = (xx-x)/w, (yy-y)/w
    rail = _rail(ref, dx, dy, w)
    parts = [(dx*s > .36) & (dx*s < .69) & (dy > -.36) & (dy < .22) for s in (-1, 1)]
    if not rail or any(ref[part].std() < 16 for part in parts):
        return None
    checks = []
    for u, frame in series.items():
        if (u-t)*base < .06:
            continue
        img = frame.astype(np.float32)
        current = _rail(img, dx, dy, w)
        if not current or max(abs(a-b) for a, b in zip(current, rail)) > .06*w:
            return None
        scores = []
        for part in parts:
            a, b = ref[part], img[part]
            if b.std() < 12 or np.abs(a-b).mean() > 22:
                return None
            score = float(((a-a.mean())*(b-b.mean())).mean()/(a.std()*b.std()))
            if score < .73:
                return None
            scores.append(round(score, 3))
        checks.append([u, *current, *scores])
    if not checks or (checks[-1][0]-checks[0][0])*base < .72:
        return None
    return checks


def _covered_transit(series, rim, t, base, path, pair, ref, dx, dy, mesh, threads):
    """A fast foreground transit can have two very weak detector rows.

    Reconstruct the intervening disks from confident observations on
    either side. Check every intervening frame against the original
    texture and require a clear second sighting below the entire net.
    """
    w = rim[2]
    first, last = pair
    if max(z[3]/z[2] for z in pair) > .18 or min(z[2] for z in pair) < 48:
        return None
    lead = next(p for p in path if p[0] == last[0])
    if not -.16 <= lead[2] <= .08 or abs(lead[1]) > .26:
        return None
    lower = [p for p in path if .41 <= p[2] <= .70 and p[-1] >= .52 and 0 < (p[0]-lead[0])*base <= .10]
    if not lower:
        return None
    tail = lower[0]
    clear = next((u for u, x, b, d, c in path if .94 <= b <= 1.36 and abs(x-tail[1]) < .16
                  and c >= .50 and 0 < (u-tail[0])*base <= .085), None)
    if clear is None:
        return None
    if (tail[2]-lead[2] < .44 or abs(tail[1]-lead[1]) > .18
            or max(lead[3], tail[3]) > .70 or min(lead[3], tail[3]) < .40):
        return None
    points = {q[0]: q[1:] for q in path}
    if len(points) != len(path):
        return None
    samples = []
    for u, frame in series.items():
        if first[0] <= u and (u-t)*base < .22:
            exposed = mesh
            if u in points:
                a, b = points[u][:2]
                exposed = mesh & (np.hypot(dx-a, dy-b) > .39)
            delta = np.abs(frame-ref).mean(2)[exposed]
            if len(delta) < .08*w*w or delta.mean() > 6 or (delta > 18).mean() > .02:
                return None
        if first[0] <= u <= clear:
            if u not in points:
                return None
            a, b, d, _ = points[u]
            if abs(a) > .40 or not .32 <= d <= .78:
                return None
            frame = frame.astype(np.float32)
            blue, green, red = cv2.split(frame)
            core = np.hypot(dx-a, dy-b) < min(.32, .45*d)
            cord = core & (_texture(green, w) > 10) & (_texture(blue, w) > 9) & (green > 118)
            cord &= (abs(red-green) < 32) & (abs(blue-green) < 32) & (np.abs(frame-ref).mean(2) > 12)
            if cord.sum() >= .002*w*w:
                return None
        if not lead[0] < u <= tail[0]:
            continue
        z = (u-lead[0])/(tail[0]-lead[0])
        a, b, d = (lead[j]+(tail[j]-lead[j])*z for j in (1, 2, 3))
        if u not in points or hypot(points[u][0]-a, points[u][1]-b) > .13:
            return None
        core = mesh & (np.hypot(dx-a, dy-b) < .29*d)
        n = int(threads[core].sum())
        im = frame.astype(np.float32)
        if (n < .009*w*w or (_texture(im[:, :, 1], w)[core] > 12).any()
                or (im[:, :, 2]-im[:, :, 0])[core].mean() <= 12
                or np.abs(im-ref)[core].mean() < 23):
            return None
        samples.append([u, round(b, 4), n, 0])
    if len(samples) >= 3 and samples[-1][1]-samples[0][1] >= .30:
        return samples
    return None


def still_mesh(series, rim, event, base):
    """A ball hides the lip, then masks the net without pulling it.

    Use two independent backgrounds in the same native pixel grid. A
    quiet net or a trajectory alone is never enough to skip a prompt.
    """
    from .occlusion import _edge, projection

    x, y, w = rim
    t = event["pts"]
    ts = list(series)
    if (t not in series or not 44 <= w <= 144 or (t-ts[0])*base < .78 or (ts[-1]-t)*base < .85
            or any(not 0 < (v-u)*base <= .043 for u, v in zip(ts, ts[1:]))):
        return None
    early = [series[u] for u in ts if -.84 <= (u-t)*base < -.52]
    late = [series[u] for u in ts if .57 <= (u-t)*base < .89]
    if min(len(early), len(late)) < 6:
        return None
    ref = np.median(early, axis=0).astype(np.float32)
    p = projection(ref, (x, y), w)
    end = projection(np.median(late, axis=0), (x, y), w)
    if not p or not end or abs(p.lip-end.lip) > 1:
        return None
    dx, dy = p.horizontal, (p.rows-y)/w
    mesh = (abs(dx) < .35) & (dy > .12) & (dy < .76)
    threads = _texture(p.green, w) > 12
    quiet = [float(np.abs(frame.astype(np.float32)-ref)[mesh].mean()) for u, frame in series.items()
             if .22 <= (u-t)*base < .80]
    if len(quiet) < 10 or threads[mesh].sum() < .07*w*w:
        return None
    # A hand can briefly cover the bottom of the mesh. For a single
    # trailing frame, require a longer, completely opaque sweep and a
    # stronger recovery on *all* remaining frames.
    delayed = max(quiet) > 7
    if delayed and (quiet[0] > 11 or max(quiet[1:]) > 6):
        return None
    path = [pt for pt in event["path"] if pt[0] in series and -.14 <= (pt[0]-t)*base <= .16]
    rail, panels = [], []
    for u, a, b, d, conf in path:
        if conf < .48 or abs(a) > .40 or not .34 <= d <= .84:
            continue
        im = series[u].astype(np.float32)
        g = im[:, :, 1]
        shift = b+(y-p.lip)/w
        if abs(shift) <= .24:
            cols = (abs(dx[0]-a) < .205*d) & (abs(dx[0]) < .32) & (p.edge > 20) & (end.edge > 20)
            if cols.sum() < .12*w:
                continue
            band = slice(p.lip+p.step-1, p.lip+p.step+2)
            before = min(p.edge[cols].mean(), end.edge[cols].mean())
            red = min(np.median((z.red-z.green)[band, cols]) for z in (p, end))
            now = np.median((im[:, :, 2]-g)[band, cols])
            cut = np.abs(_edge(g, im[:, :, 2]-im[:, :, 0], p.step)[p.lip, cols]).mean()
            if (before >= 36 and red >= 42 and 4 <= now <= .52*red and cut < .34*before
                    and g[p.lip-2:p.lip+3, cols].std() < 16):
                rail.append([u, shift, *[round(float(k), 2) for k in (before, cut, red, now)]])
        if .10 <= b <= .78:
            core = mesh & (np.hypot(dx-a, dy-b) < .31*d)
            n = int(threads[core].sum())
            if n < .004*w*w:
                continue
            seen = int((_texture(g, w)[core] > 12).sum())
            if (seen <= .12*n and (im[:, :, 2]-im[:, :, 0])[core].mean() > 12
                    and np.abs(im-ref)[core].mean() > 19):
                panels.append([u, b, n, seen])
    # Stop at the first completed screen. The rebounder may catch the ball
    # immediately below the mesh, reversing the detector's vertical track.
    for i, (before, after) in enumerate(zip(rail, rail[1:])):
        if not (before[1] < 0 and after[1] >= 0 and after[1]-before[1] > .025
                and 0 < (after[0]-before[0])*base <= .043):
            continue
        if (not delayed and max(quiet) <= 6 and event["reason"] == "unknown_geometry"
                and all(p["direction"] in {"center", "unknown"} for p in event.get("pixels", ()))):
            samples = _covered_transit(series, rim, t, base, path, [before, after], ref, dx, dy, mesh, threads)
            if samples:
                return dict(method="opaque_transit", previous=event["reason"], lip=[p.lip, end.lip],
                            iron=[before, after], strands=samples, recovery=round(max(quiet), 2))
        body = []
        for row in panels:
            if row[0] <= after[0]:
                continue
            if (not body and ((row[0]-after[0])*base > .125 or row[1] > .40)
                    or body and (not 0 < (row[0]-body[-1][0])*base <= .043 or row[1] <= body[-1][1])):
                break
            body.append(row)
            if len(body) >= 2 and row[1] >= .42 and row[1]-body[0][1] >= .24:
                iron = [before, after]
                if delayed:
                    if (len(body) < 3 or row[1]-body[0][1] < .45 or any(q[3] for q in body)
                            or i+2 >= len(rail) or not after[1] < rail[i+2][1]
                            or not 0 < (rail[i+2][0]-after[0])*base <= .043
                            or rail[i+2][0] >= body[0][0]):
                        continue
                    iron.append(rail[i+2])
                return dict(method="still_mesh", previous=event["reason"], lip=[p.lip, end.lip],
                            iron=iron, strands=body, recovery=round(max(quiet), 2),
                            settled=round(max(quiet[1:]), 2))
    return _opaque_drop(series, rim, event, base, ref, p, end, mesh, threads, quiet)


def _upper_rebound(series, ref, plane, width, t, base):
    """Positive evidence of a return above the lip, in original frame order."""
    positions = []
    for u, frame in series.items():
        if not -.105 <= (u-t)*base <= .125:
            continue
        im = frame.astype(np.float32)
        b, g, r = cv2.split(im)
        area = ((abs(plane.horizontal) < .64) & (plane.rows <= plane.lip)
                & (np.abs(im-ref).mean(2) > 25) & (r-b > 14) & (r-g > 4))
        stats = cv2.connectedComponentsWithStats(area.astype(np.uint8))[2]
        bodies = [[(x+.5*w)/width, (y+.5*h-plane.lip)/width] for x, y, w, h, n in stats[1:]
                  if .25*width <= w <= .64*width and .10*width <= h <= .58*width
                  and n >= .045*width**2 and n >= .50*w*h]
        if len(bodies) > 1:
            return None
        if bodies:
            positions.append([u, *bodies[0]])
    if len(positions) < 7:
        return None
    peak = max(range(len(positions)), key=lambda i: positions[i][2])
    if (peak < 3 or len(positions)-peak < 4 or abs(positions[peak][0]-t)*base > .043
            or positions[peak][2] < -.16 or max(positions[0][2], positions[-1][2]) > -.46):
        return None
    for i, ((u, a, b), (v, x, y)) in enumerate(zip(positions, positions[1:])):
        if ((v-u)*base > .043 or abs(x-a) > .22
                or (y-b if i < peak else b-y) < -.03):
            return None
    return [[u, round(float(a-positions[peak][1]), 3), round(float(b), 3)] for u, a, b in positions]


def uninterrupted(series, rim, t, base, *, rebound):
    """Verify an intact photographed barrier across an isolated partial cue.

    With a ball seed require a tracked return *and* continuously visible
    strands below it. With a motion seed require the whole strip above the
    net and the lip itself to stay clear while motion passes below them.
    """
    from .occlusion import projection

    x, y, w = rim
    ts = list(series)
    if (t not in series or not 44 <= w <= 144 or (t-ts[0])*base < .8 or (ts[-1]-t)*base < .89
            or any(not 0 < (v-u)*base <= .025 for u, v in zip(ts, ts[1:]))):
        return None
    early = [series[u] for u in ts if -.84 <= (u-t)*base < -.60]
    late = [series[u] for u in ts if .66 < (u-t)*base <= .90]
    if min(len(early), len(late)) < 9:
        return None
    ref = np.median(late, axis=0).astype(np.float32)
    p = projection(ref, (x, y), w)
    start = projection(np.median(early, axis=0), (x, y), w)
    if not p or not start or abs(p.lip-start.lip) > 1:
        return None
    dx, dy = p.horizontal, (p.rows-p.lip)/w
    strip = (abs(dx) < .52) & (dy < .16) & (dy > -.38)
    lip = strip & (abs(dy) < .07)
    mesh = (abs(dx) < .32) & (dy > .33) & (dy < .80)
    threads = mesh & (_texture(p.green, w) > 12)
    if (threads.sum() < .07*w*w or
            ((p.edge > 24) & (start.edge > 24) & (abs(dx[0]) < .32)).sum() < .36*w):
        return None
    rise = _upper_rebound(series, ref, p, w, t, base) if rebound else None
    if rebound and not rise:
        return None
    readings, moving = [], []
    for u, frame in series.items():
        if 1000*abs(u-t)*base > 600:
            continue
        diff = np.abs(frame-ref).mean(2)
        if rebound:
            loss = (_texture(frame[:, :, 1].astype(np.float32), w)[threads] < 6).mean()
            if diff[mesh].mean() > 8 or (diff[mesh] > 25).mean() > .02 or loss > .08:
                return None
            readings.append([u, float(diff[mesh].mean()), float(loss)])
        else:
            changed = (diff[lip] > 25).mean()
            if diff[strip].mean() > 5 or (diff[strip] > 25).mean() > .01 or changed > .005:
                return None
            readings.append([u, float(diff[strip].mean()), float(changed)])
            if abs(u-t)*base <= .18 and (diff[mesh] > 25).mean() > .12:
                moving.append(u)
    if not rebound and len(moving) < 3:
        return None
    return dict(method="rebound" if rebound else "below",
                lip=[start.lip, p.lip], threads=int(threads.sum()), rise=rise, moving=moving,
                observations=[[u, round(a, 3), round(b, 4)] for u, a, b in readings])


def _opaque_drop(series, rim, event, base, ref, p, end, mesh, threads, quiet):
    """Two separate sightings across a hidden rail and an opaque transit.

    The detector can miss a single exposure. Interpolate at most one centre
    and check the actual pixels there. Never interpolate the observations.
    """
    from .occlusion import _edge

    if (event["reason"] != "unknown_geometry" or max(quiet) > 7 or p.lip != end.lip
            or not {"motion", "ball"}.issubset(event.get("channels", ()))
            or not event.get("pixels") or any(q["direction"] != "center" for q in event["pixels"])):
        return None
    x, y, w = rim
    dx, dy = p.horizontal, (p.rows-y)/w
    t = event["pts"]
    path = [row for row in event["path"] if -.18 <= (row[0]-t)*base <= .16]
    low = next((i for i, row in enumerate(path) if row[2] > -.56), None)
    last = next((i for i, row in enumerate(path) if row[2] > .89 and row[4] >= .55), None)
    if low is None or last is None or last-low < 5 or path[low][2] > -.35:
        return None
    line = path[low:last+1]
    if (any(abs(a) > .40 or not .40 < d < .75 or u not in series for u, a, _, d, _ in line)
            or any(not 0 < (q[0]-r[0])*base <= .043 or abs(q[1]-r[1]) > .16
                   or not .045 < q[2]-r[2] < .38 for r, q in zip(line, line[1:]))):
        return None
    stamps = [u for u in series if line[0][0] <= u <= line[-1][0]]
    if any((v-u)*base > .024 for u, v in zip(stamps, stamps[1:])):
        return None
    # Adjacent exposures must lose the same independently visible rail.
    iron = []
    for u, a, b, d, confidence in line:
        shift = b+(y-p.lip)/w
        if abs(shift) > .22 or confidence < .55:
            continue
        cols = (abs(dx[0]-a) < .22*d) & (abs(dx[0]) < .38) & (p.edge > 20) & (end.edge > 20)
        if cols.sum() < .12*w:
            continue
        im = series[u].astype(np.float32)
        blue, green, red = cv2.split(im)
        band = slice(p.lip+p.step-1, p.lip+p.step+2)
        old = min(z.edge[cols].mean() for z in (p, end))
        cut = np.abs(_edge(green, red-blue, p.step)[p.lip, cols]).mean()
        colour = min(np.median((z.red-z.green)[band, cols]) for z in (p, end))
        now = np.median((red-green)[band, cols])
        hidden = np.max(np.abs(np.diff(green[p.lip-2:p.lip+3, cols], axis=0)), axis=0)
        if old > 52 and cut < .34*old and colour >= 40 and 4 < now < .50*colour and (hidden < 12).mean() > .82:
            iron.append([u, round(shift, 4), round(float(old), 2), round(float(cut), 2)])
    if not any(0 < (v[0]-u[0])*base <= .024 and u[1] < .06 and v[1] > .08
               and v[1]-u[1] > .10 for u, v in zip(iron, iron[1:])):
        return None
    rows = {u: (a, b, d) for u, a, b, d, _ in line}
    samples, missing = [], []
    for u, image in series.items():
        if not iron[0][0] <= u <= line[-1][0]:
            continue
        if u not in rows:
            if missing:
                return None
            left = max(k for k in rows if k < u)
            right = min(k for k in rows if k > u)
            a, b, d = (i+(j-i)*(u-left)/(right-left) for i, j in zip(rows[left], rows[right]))
            missing.append(u)
        else:
            a, b, d = rows[u]
        im = image.astype(np.float32)
        delta = np.abs(im-ref).mean(2)
        dist = np.hypot(dx-a, dy-b)
        exposed = mesh & (dist > max(.39, .59*d))
        if (exposed.sum() < .06*w*w or delta[exposed].mean() > 7
                or (delta[exposed] > 20).mean() > .02):
            return None
        blue, green, red = cv2.split(im)
        # A second moving object must not be attributed to the foreground ball.
        outside = (dist > max(.43, .66*d)) & (abs(dx) < 1.10) & (abs(dy) < 1.38)
        disk = (red-blue > 15) & (red-green > 8) & (delta > 17)
        k = round(.25*w) | 1
        disk |= _close_seams(disk, w)
        if cv2.blur(disk.astype(np.float32), (k, k))[outside].max() > .55:
            return None
        tex = _texture(green, w)
        wire = ((tex > 10) & (_texture(blue, w) > 9) & (green > 118)
                & (abs(red-green) < 32) & (abs(blue-green) < 32) & (delta > 12))
        if (wire & (dist < .32*d)).sum() >= .002*w*w:
            return None
        if not .16 <= b <= .76:
            continue
        core = mesh & (dist < .31*d)
        n = int(threads[core].sum())
        if (n < .006*w*w or (tex[core] > 12).any() or (red-blue)[core].mean() < 14
                or delta[core].mean() < 19):
            return None
        samples.append([u, b, n])
    if any(np.abs(im-ref)[mesh].mean() > 7 for u, im in series.items() if line[-1][0] < u < t+.22/base):
        return None
    if (len(samples) < 2 or samples[-1][1] < .44 or samples[-1][1]-samples[0][1] < .16
            or sum(q[2] for q in samples) < .04*w*w):
        return None
    return dict(method="opaque_drop", previous=event["reason"], lip=[p.lip, end.lip], iron=iron,
                strands=samples, interpolated=missing, recovery=round(max(quiet), 2))


def _close_seams(mask, width):
    """A dark seam through a second ball must not break up its warm disk."""
    k = max(5, round(.10*width) | 1)
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)).astype(bool)
