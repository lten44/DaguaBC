"""Resolve fine mesh in front of a high-contrast backboard, at native PTS."""
from __future__ import annotations

from math import hypot

import cv2
import numpy as np

from .front_of_rim import _front
from .net_weave import _close_seams, _outlet, _texture, _wires, stationary_rail
from .vision import is_repeat


def _references(series, rim, t, base):
    stamps = list(series)
    x, y, w = rim
    if (t not in series or not 44 <= w <= 144
            or (t-stamps[0])*base < .78 or (stamps[-1]-t)*base < .88
            or any(not 0 < (b-a)*base <= .043 for a, b in zip(stamps, stamps[1:]))):
        return None
    yy, xx = np.indices(series[t].shape[:2])
    dx, dy = (xx-x)/w, (yy-y)/w
    refs = []
    for a, b in ((-.84, -.61), (.66, .93)):
        group = [im for u, im in series.items() if a <= (u-t)*base <= b]
        if len(group) < 5:
            return None
        refs.append(np.median(group, axis=0).astype(np.float32))
    return dx, dy, refs


def _edge_strength(image, lip, cols):
    band = image[lip-2:lip+3, cols, 1]
    return float(np.median(np.max(np.abs(np.diff(band, axis=0)), axis=0)))


def _late_mesh(series, dx, dy, refs, t, base, *, start=.28):
    """Always measure the same exposure interval, even on truncated tracks."""
    mid = (abs(dx) < .33) & (dy > .22) & (dy < .77)
    quiet = [max(float(np.abs(image[mid]-q[mid]).mean()) for q in refs)
             for u, image in series.items() if start <= (u-t)*base < .86]
    return max(quiet) if len(quiet) >= 12 else None


def in_front(series, rim, event, base, *, passage=False):
    """A descending ball covers a rail and both levels of the still mesh.

    Require a continuous track, consistent with the original rim clock,
    two independently visible reference edges and an opaque disk. A quiet
    or unlit net alone never downgrades a detection.
    """
    if passage:
        if not _simple_passage(event):
            return None
    elif event.get("passage") or event["reason"] != "observed_descent":
        return None
    t = event["pts"]
    measured = _references(series, rim, t, base)
    if not measured:
        return None
    dx, dy, refs = measured
    x, y, w = rim
    lips = [_front(q, x, y, w, round(.05*w)) for q in refs]
    if None in lips or abs(lips[0]-lips[1]) > 1:
        return None
    mid = (abs(dx) < .33) & (dy > .22) & (dy < .77)
    sides = (abs(dx) > .72) & (abs(dx) < 1.13) & (abs(dy) < .90)
    if mid.sum() < .3*w*w or sides.sum() < w*w:
        return None
    recovery = _late_mesh(series, dx, dy, refs, t, base, start=.33 if passage else .28)
    for u, image in series.items():
        dt = (u-t)*base
        if -.16 <= dt < .64 and np.abs(image[sides]-refs[0][sides]).mean() > 7:
            return None
    if recovery is None or recovery > (7 if passage else 10):
        return None
    if passage and any(_thread_at_contact(series, r, dx, dy, w, t) for r in refs):
        return None
    path = {p[0]: p[1:] for p in event["path"]}
    ticks = [u for u in series if -.105 <= (u-t)*base <= .14]
    if len(ticks) < 7 or not all(u in path for u in ticks):
        return None
    # A copied exposure is not a new observation, nor is it a reversal.
    # Permit exactly one on the direct track, only with an opaque exit and an
    # unchanged net immediately afterwards. Keep the original PTS in the evidence.
    repeated = []
    if not passage:
        for u, v in zip(ticks, ticks[1:]):
            if is_repeat(series[u], series[v]):
                if (repeated or path[v][3] < .55 or
                        any(abs(a-b) > .01 for a, b in zip(path[u][:3], path[v][:3]))):
                    return None
                repeated.append(v)
    if repeated:
        if recovery > 8:
            return None
        ticks.remove(repeated[0])
        recovery = _late_mesh(series, dx, dy, refs, t, base, start=.14)
        if (len(ticks) < 7 or recovery is None or recovery > 5
                or any(_thread_at_contact(series, q, dx, dy, w, t) for q in refs)):
            return None
    weaker = [u for u in ticks if path[u][3] < .55]
    if weaker:
        if (passage or repeated or weaker != [t] or path[t][3] < .44 or abs(path[t][0]) > .20
                or abs(path[t][1]) > .15 or lips[0] != lips[1] or recovery > 6
                or any(p["direction"] != "center" for p in event.get("pixels", ()))
                or not event.get("pixels") or any(path[u][3] < .70 for u in ticks if u != t)):
            return None
        strong = _opaque_center(series, refs, dx, dy, w, ticks, path)
        if not strong:
            return None
    prev, iron, cover, opaque = None, [], [], []
    zone = (abs(dx) < .38) & (dy > .02) & (dy < .73)
    for u in ticks:
        a, b, d, conf = path[u]
        if (abs(a) > .42 or not .40 <= d <= .75
                or prev and (abs(a-prev[0]) > .14 or not 0 < b-prev[1] < .40
                             or abs(d-prev[2]) > .10)):
            return None
        prev = a, b, d
        im = series[u].astype(np.float32)
        lip = sum(lips)/2 if repeated else lips[0]
        if abs(b+(y-lip)/w) <= .24:
            cols = (abs(dx[0]-a) < .28*d) & (abs(dx[0]) < .405)
            if cols.sum() < .19*w:
                return None
            old = min(_edge_strength(q, lip, cols) for q, lip in zip(refs, lips))
            now = _edge_strength(im, lips[0], cols)
            band = im[lips[0]-2:lips[0]+3, cols]
            if old >= 29 and now <= min(16, .5*old) and (band[:, :, 2]-band[:, :, 1]).mean() > 30:
                iron.append([u, round(old, 2), round(now, 2)])
        if repeated and -.20 <= b <= 1.:
            core = np.hypot(dx-a, dy-b) < .30*d
            red = im[:, :, 2]-im[:, :, 1]
            texture = _texture(im[:, :, 1], w)
            if (not core.any() or (red[core] > 36).mean() < .94
                    or ((red < 38) & (texture > 12) & core).any()
                    or min(np.abs(im[core]-q[core]).mean() for q in refs) < 30
                    or _second_disk(im, refs[0], dx, dy, w, close=True)):
                return None
            opaque.append([u, b])
        if not -.02 <= b <= .65:
            continue
        core = zone & (np.hypot(dx-a, dy-b) < .32*d)
        if passage:
            # A weak prior passage still needs stronger, fully opaque counterevidence.
            tex = _texture(im[:, :, 1], w)
            red = im[:, :, 2]-im[:, :, 1]
            if not core.any() or ((tex > 12) & (red < 38) & core).any() or red[core].mean() <= 40:
                return None
            n, m, seen = [int((_texture(z[:, :, 1], w)[core] > 18).sum()) for z in [*refs, im]]
            if min(n, m) >= .008*w*w and seen <= .10*min(n, m):
                cover.append([u, b, n, m, seen])
            continue
        n, m, seen = [int((_texture(z[:, :, 1], w)[core] > 10).sum()) for z in [*refs, im]]
        if (min(n, m) >= .007*w*w and seen <= .15*min(n, m)
                and (im[:, :, 2]-im[:, :, 1])[core].mean() > 30):
            cover.append([u, b, n, m, seen])
    if repeated:
        if (path[ticks[0]][1] > -.35 or path[ticks[-1]][1] < .90 or len(iron) < 2 or len(cover) < 2
                or len(opaque) < 4 or opaque[0][1] > 0 or opaque[-1][1] < .55
                or cover[-1][1]-cover[0][1] < .20 or cover[-1][0] <= iron[-1][0]
                or any(min(a, b) < .014*w*w or seen > .07*min(a, b) for _, _, a, b, seen in cover)
                or any(ticks.index(q[0]) != ticks.index(p[0])+1
                       for seq in (iron, cover, opaque) for p, q in zip(seq, seq[1:]))):
            return None
        trace = [[u, *path[u][:2], path[u][2], path[u][2], 0] for u in ticks]
        if any(_moving_cords(series, q, dx, dy, w, trace) for q in refs):
            return None
        return dict(method="opaque_repeat", previous=event["reason"], lip=lips, iron=iron,
                    strands=cover, opaque=opaque, repeated=repeated, recovery=round(recovery, 3))
    if not weaker and not passage and "ball" in event.get("channels", ()):
        proof = _outside_arc(series, refs, dx, dy, w, event, base, ticks, path, lips)
        if proof:
            return proof
    if recovery > 8:
        if weaker or passage or event["channels"] != ["gap", "motion"]:
            return None
        return _drifting_mesh(series, refs, dx, dy, w, t, base, ticks, path, lips, iron, cover)
    if (path[ticks[0]][1] > -.20 or path[ticks[-1]][1] < .80
            or len(iron) < 2 or len(cover) < 3 or cover[-1][1]-cover[0][1] < .35
            or cover[-1][1] < .43 or cover[-1][0] <= iron[-1][0]
            or any((b[0]-a[0])*base > .043 for seq in [iron, cover] for a, b in zip(seq, seq[1:]))):
        return None
    if weaker:
        if any(min(a, b) < .014*w*w or seen > .07*min(a, b) for _, _, a, b, seen in cover):
            return None
        # The original recovery interval starts later than the measured
        # outlet. A brief tug immediately after it must still force review.
        release = _late_mesh(series, dx, dy, refs, t, base, start=.14)
        if release is None:
            return None
        return dict(method="opaque_center", previous=event["reason"], lip=lips, iron=iron,
                    strands=cover, opaque=strong, weak_center=t, recovery=round(recovery, 3),
                    outlet_change=round(release, 3), disputed=release > 7)
    return dict(method="opaque_passage" if passage else "rail_and_mesh", previous=event["reason"], lip=lips,
                iron=iron, strands=cover, recovery=round(recovery, 3))


def _simple_passage(event):
    passage = event.get("passage")
    return (event["reason"] == "net_passage" and event["result"] == "likely" and bool(passage)
            and passage.get("contact") == event["pts"] and passage.get("previous") == "edge_or_side"
            and not any(passage.get(k) for k in (
                "alternate", "dwell", "corroboration", "lead_in", "supporting_records"))
            and not event.get("supporting_records") and not passage.get("mesh", {}).get("lateral"))


def _lip(ref, dx, dy, w):
    from .front_of_rim import _ridge

    b, g, r = cv2.split(ref)
    segment = abs(dx[0]) < .40
    search = (dy[:, 0] >= -.24) & (dy[:, 0] < .04)
    red = ((r-b)[:, segment] > 20).mean(1) > .58
    score = np.clip(_ridge(g, round(.05*w))[:, segment], 0, 80).mean(1)*red*search
    return int(np.argmax(score)) if score.max() > 32 else None


def _bodies(im, ref, rim, dx, dy, *, upper=False):
    x, y, w = rim
    b, g, r = cv2.split(im)
    active = (abs(dx) < 1.22) & ((dy > -.95) & (dy < -.15) if upper else (dy > .12) & (dy < 1.90))
    orange = (r-b > 34) & (r-g > 24) & (np.abs(im-ref).mean(2) > 16)
    k = 2*round(.03*w)+1
    filled = cv2.morphologyEx((active & orange).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    stats = cv2.connectedComponentsWithStats(filled)[2]
    return [tuple(map(float, ((i+m*.5-x)/w, (j+n*.5-y)/w, m/w, n/w, a/(w*w))))
            for i, j, m, n, a in stats[1:] if a >= (.052 if upper else .09)*w*w]


def _second_disk(image, ref, dx, dy, w, *, close=False):
    """Do not split an extra ball across the two sides of the rim band."""
    b, g, r = cv2.split(image)
    active = (abs(dx) < 1.22) & (dy > -.95) & (dy < 1.90)
    mask = active & (r-b > 34) & (r-g > 24) & (np.abs(image-ref).mean(2) > 16)
    raw = mask.astype(np.uint8)
    if close:
        k = max(3, round(.07*w) | 1)
        closed = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        if _separate_disks(closed, w):
            return True
    return _separate_disks(raw, w)


def _separate_disks(mask, w):
    stats = cv2.connectedComponentsWithStats(mask)[2]
    disks = [(x+m*.5, y+n*.5) for x, y, m, n, area in stats[1:]
             if area > .066*w*w and min(m, n) > .21*w and area >= .35*m*n]
    return any(hypot(a-x, b-y) > .32*w for i, (x, y) in enumerate(disks) for a, b in disks[:i])


def _outline(series, dx, dy, ref, rim, t, base, *, mouth=None, clipped=False, held=False):
    """Follow the only exposed orange disk, even when the detector loses it."""
    upper, lower = [], []
    for u, frame in series.items():
        dt = (u-t)*base
        if not -.20 <= dt <= .65:
            continue
        image = frame.astype(np.float32)
        # A second ball can rise back through the lip while the first
        # is descending. Check the upper half through the entire outlet.
        if _second_disk(image, ref, dx, dy, rim[2]):
            return None
        above = _bodies(image, ref, rim, dx, dy, upper=True)
        if len(above) > 1 or above and u > t:
            return None
        if above and -.13 < dt <= 0:
            upper.append([u, *above[0]])
        below = _bodies(image, ref, rim, dx, dy)
        if not below:
            continue
        if len(below) != 1 or u < t:
            return None
        a, b, m, n, area = below[0]
        if (not .27 <= m <= .72 or not .23 <= n <= .84 or area > .31 or area < .40*m*n
                or lower and ((u-lower[-1][0])*base > .043 or abs(a-lower[-1][1]) > .21
                              or not -.018 < b-lower[-1][2] <= .34)):
            return None
        lower.append([u, a, b, m, n, area])
    if (len(upper) < 2 or len(lower) < 6 or not -.39 < upper[-1][2] <= -.12
            or (t-upper[-1][0])*base > .075 or (lower[0][0]-t)*base > (.20 if held else .16)
            or abs(lower[0][1]) > .38 or lower[0][2] > .51 or lower[-1][2] < (.80 if clipped else 1.16)
            or abs(lower[0][1]-upper[-1][1]) > (.44 if mouth else .36)
            or any((q[0]-p[0])*base > .043 or abs(q[1]-p[1]) > .42 or q[2]-p[2] < -.05
                   for p, q in zip(upper, upper[1:]))):
        return None
    if mouth:
        # Fast diagonal arrivals must also project across the actual cord
        # between the earlier and later disk, on the correct native frame.
        u, x, y = upper[-1][:3]
        v, a, b = lower[0][:3]
        if (not u < t <= v or (v-u)*base > .12 or abs(x+(a-x)*(t-u)/(v-u)-mouth[-1]) > .17
                or y >= -.15 or b <= .20):
            return None
    clear = [p for p in lower if .72 <= p[2] <= 1.36]
    if (len(clear) < (2 if clipped else 3) or clear[-1][2]-clear[0][2] < (.06 if clipped else .30)
            or any(not .35 <= min(m, n) <= max(m, n) <= .68 or area < .57*m*n
                   for _, _, _, m, n, area in clear)):
        return None
    return upper, lower


def _strands(series, ref, dx, dy, w, lower):
    """New light filaments across the middle of a warm disk, then a clear exit."""
    texture = _texture(ref[:, :, 1], w)
    covered, bare = [], []
    for u, a, b, *_ in lower:
        radius = np.hypot(dx-a, dy-b)
        core = (radius < .21) & (dy > .14)
        blue, green, red = cv2.split(series[u].astype(np.float32))
        exposed = ((red-green > 25) & (red-blue > 35))[core].mean()
        crossing = ((_texture(green, w) > 14) & (green > 92) & (red-green < 40)
                    & (texture < 9) & core)
        n = int(crossing.sum())
        inside = int((crossing & (radius < .145)).sum())
        if (.28 < b < .65 and exposed > .65 and n >= .011*w*w and inside >= .005*w*w
                and np.ptp(dx[crossing]) > .28 and np.ptp(dy[crossing]) > .25):
            covered.append([u, n, inside, round(float(exposed), 3)])
        if .72 <= b < 1.4 and exposed > .90 and n < .005*w*w:
            bare.append(u)
    if not covered or len(bare) < 3 or covered[-1][0] >= bare[0]:
        return None
    return covered, bare


def _return_motion(series, ref, dx, dy, w, t, base, clear, *, registration_only=False):
    """Require lateral landmarks to remain visible while the hanging net swings."""
    from .front_of_rim import _corr

    left = (abs(dx) > .78) & (abs(dx) < 1.29) & (dy > -.35) & (dy < .50)
    sides = [left & (dx*sign > 0) for sign in (-1, 1)]
    gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    if any(s.sum() < .39*w*w or gray[s].std() < 18 for s in sides):
        return None
    low = (abs(dx) < .32) & (dy > .29) & (dy < .77)
    texture = _texture(ref[:, :, 1], w)
    thread = low & (texture > 9)
    if thread.sum() < .045*w*w:
        return None
    lip = _lip(ref, dx, dy, w)
    cols = np.flatnonzero(abs(dx[0]) < .52)
    radius = round(.22*w)
    if lip is None or lip < 4 or cols[0] < radius or cols[-1]+radius >= gray.shape[1]:
        return None
    anchor = ref[lip-2:lip+3, cols[0]:cols[-1]+1, 1]
    swing, stable, settling, alignment = [], [], [], []
    core = (abs(dx) < .45) & (dy > .21) & (dy < .76)
    for u, frame in series.items():
        dt = (u-t)*base
        if not -.12 <= dt <= .82:
            continue
        im = frame.astype(np.float32)
        current = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        for region in sides:
            if np.abs(im[region]-ref[region]).mean() > 13 or _corr(current[region], gray[region]) < .90:
                return None
        if dt >= .10:
            line = _lip(im, dx, dy, w)
            if line is None or abs(line-lip) > 1:
                return None
            band = im[lip-3:lip+4, cols[0]-radius:cols[-1]+radius+1, 1]
            scores = cv2.matchTemplate(band, anchor, cv2.TM_CCOEFF_NORMED)
            registered = float(scores[:, radius-1:radius+2].max())
            if not registered >= .86 or scores.max() > registered+.025:
                return None
            alignment.append([u, line, round(registered, 3)])
        stable.append(u)
        if registration_only or dt < .42 or dt > .81 or u <= clear[0]:
            continue
        settling.append(current[core])
        tex = _texture(im[:, :, 1], w)
        loss = float((tex[thread] < 4).mean())
        shift = float(np.abs(im-ref)[low].mean())
        new = (abs(dx) < .72) & (dy > .05) & (dy < .88) & (tex > 12) & (texture < 5)
        if loss > .20 and shift > 9 and new.sum() > .027*w*w:
            swing.append([u, round(loss, 3), round(shift, 2), int(new.sum())])
    if registration_only:
        if len(alignment) < 15 or (alignment[-1][0]-alignment[0][0])*base < .60:
            return None
        return dict(board=[stable[0], stable[-1], len(stable)], alignment=alignment)
    if len(swing) < 5 or (swing[-1][0]-swing[0][0])*base < .13:
        return None
    differences = [float(np.abs(b-a).mean()) for a, b in zip(settling, settling[1:])]
    if sum(d > 4 for d in differences) < 4 or max(differences) < 7:
        return None
    return dict(swing=swing, board=[stable[0], stable[-1], len(stable)], alignment=alignment,
                settling=[round(d, 2) for d in differences])


def discharge(series, rim, t, base):
    """Approach, newly overlapping strands, descending exit, motion after release."""
    measured = _references(series, rim, t, base)
    if not measured:
        return None
    dx, dy, refs = measured
    w = rim[2]
    edges = [_lip(r, dx, dy, w) for r in refs]
    if None in edges or abs(edges[0]-edges[1]) > 1:
        return None
    ref = refs[0]
    trajectory = _outline(series, dx, dy, ref, rim, t, base)
    if not trajectory:
        return None
    above, lower = trajectory
    covering = _strands(series, ref, dx, dy, w, lower)
    if not covering:
        return None
    mesh, clear = covering
    motion = _return_motion(series, ref, dx, dy, w, t, base, clear)
    if not motion:
        return None
    recovery = _late_mesh(series, dx, dy, refs, t, base)
    if recovery is None:
        return None
    return dict(method="thread_exit", rail=edges, above=above, mesh=mesh,
                settled=recovery <= 8, recovery=round(recovery, 3),
                outlet=dict(body=lower, clear=clear), **motion)


def _single_trace(e, proof, side, maps, video, *, alias):
    # Project each independent observation onto the original exposure.
    # Vertical positions near the rail may be clipped by either metal edge.
    upper = {p[0]: p[1:3] for p in proof["above"]}
    lower = {p[0]: p[1:3] for p in proof["outlet"]["body"]}
    rows = {p[0]: p[1:] for p in e["path"]}
    if e["pts"] not in rows or len(rows) != len(e["path"]):
        return None
    joined = []
    for samples, minimum in ((upper, 2), (lower, 2)):
        hits = []
        for u, (a, b) in samples.items():
            if u not in rows:
                continue
            x, y, d, conf = rows[u]
            if (not .28 < d < .82 or abs(x-a) > .19 or hypot(a-x, b-y) > .24):
                return None
            if conf >= .40:
                hits.append(u)
        if len(hits) < minimum:
            return None
        joined.extend(hits)
    if (abs(rows[e["pts"]][0]) > .36 or not -.10 < rows[e["pts"]][1] <= .22
            or any(not .32 <= d <= .82 or abs(a) > .45 or not -.45 < b < .39
                   for u, (a, b, d, _) in rows.items() if max(upper) < u < min(lower))):
        return None
    # Reject a detector tail turning back upward even if each individual
    # box could be matched to a different part of the descending silhouette.
    best = None
    for u in sorted(rows):
        x, y, _, conf = rows[u]
        if u < e["pts"] or conf < .40:
            continue
        if best is not None and y < best-.08:
            return None
        best = max(best, y) if best is not None else y
    proof["shared"] = joined
    if not alias:
        return True
    return _duplicate_rim(e, side, rows, lower, maps, video)


def _duplicate_rim(e, other, rows, lower, maps, video):
    """Verify the same disk at both times on a short-lived rim hypothesis."""
    from .vision import Box

    if (not video.square or e["hoop"] == other["hoop"] or e["conflicts"] != [other["id"]]
            or other["conflicts"] != [e["id"]] or other["reason"] != "competing_hoop"
            or other["path"] or other["channels"] != ["ball"] or len(other["seeds"]) != 1):
        return None
    main, side = maps[e["hoop"]], maps[other["hoop"]]
    if (main["samples"] < 7 or side["manual"] or side["samples"] != 1 or side["competition_ready"]
            or side["conflicts"] or side["median_conf"] >= .45):
        return None
    a, b, w = Box(*e["box"]).rim(video.width, video.height)
    x, y, d = Box(*other["box"]).rim(video.width, video.height)
    if not .40*w < d < .72*w or hypot(a-x, b-y) > .45*w:
        return None
    data = other["seeds"][0]["evidence"]
    if (len(data) != 2 or data[0][0] != other["pts"] or data[1][4] < .55
            or not .06 <= (data[1][0]-data[0][0])*video.base <= .21):
        return None
    projections = []
    for u, i, j, size, confidence in data:
        if u not in rows or u not in lower or confidence < .28:
            return None
        lx, ly, ds, score = rows[u]
        if score < .50 or abs(size*d-ds*w) > .22*ds*w:
            return None
        px, py = (x+d*i-a)/w, (y+d*j-b)/w
        gap = hypot(px-lx, py-ly)
        if gap > .24*ds or hypot(px-lower[u][0], py-lower[u][1]) > .25:
            return None
        projections.append([u, round(gap*w, 3), round(size*d, 3), round(ds*w, 3)])
    return dict(alias=other["id"], shared=projections)


def _sandwich(event, other, proof, base):
    """Keep both detector records. Require one arrival and one measured exit."""
    if (event["path"] or event["channels"] != ["motion"] or len(event["seeds"]) != 1
            or any(o["reason"] != "no_crossing" or o["path"] or o["channels"] != ["ball"]
                   or len(o["seeds"]) != 1 or len(o["box"]) != 4
                   or any(abs(v-z) > .5 for v, z in zip(o["box"], event["box"])) for o in other)):
        return False
    before, after = other
    entry, leave = [o["seeds"][0]["evidence"] for o in other]
    pulse = event["seeds"][0]["evidence"]
    if len(entry) != 2 or len(leave) != 2 or len(pulse) != 3:
        return False
    t = event["pts"]
    if (pulse[1][0] != t or pulse[0][0] != entry[-1][0] or pulse[2][0] != leave[0][0]
            or pulse[0][0] != before["pts"] or pulse[2][0] != after["pts"]
            or not 0 < (t-before["pts"])*base <= .12 or not 0 < (after["pts"]-t)*base <= .12
            or pulse[0][1] < .16 or pulse[1][2] < .10 or pulse[2][3] < .16):
        return False
    upper = {u: (a, b) for u, a, b, *_ in proof["above"]}
    lower = {u: (a, b) for u, a, b, *_ in proof["outlet"]["body"]}

    def matches(pt, coords):
        u, x, y = pt[:3]
        return u in coords and hypot(coords[u][0]-x, coords[u][1]-y) < .15

    if (not matches(entry[-1], upper) or not all(matches(p, lower) for p in leave)
            or entry[0][0] >= entry[-1][0] or entry[0][2] > entry[-1][2]-.55
            or leave[-1][2] < leave[0][2]+.32
            or any(p[4] < .55 or not .32 < p[3] < .69 for p in [entry[-1], *leave])):
        return False
    for e in [event, *other]:
        for p in e["pixels"]:
            if p["direction"] == "unknown":
                continue
            evidence = p.get("evidence", {})
            if p["direction"] != "edge" or "edge" not in evidence or set(evidence)-{"edge", "side"}:
                return False
            for line in evidence.values():
                if (len(line) != 3 or not matches(line[0], upper) or not matches(line[-1], lower)
                        or not t <= line[1][0] < line[-1][0] or line[1][0] not in lower
                        or abs(line[1][1]-lower[line[1][0]][0]) > .25):
                    return False
    proof["shared"] = [entry[-1][0], leave[0][0], leave[-1][0]]
    proof["support_ids"] = [before["id"], after["id"]]
    return True


def corroborate(e, others, proof, maps, video):
    if e["reason"] == "motion_only":
        return _sandwich(e, others, proof, video.base)
    alias = e["reason"] == "competing_hoop"
    return _single_trace(e, proof, others[0] if alias else None, maps, video, alias=alias)


def _thread_at_contact(series, ref, dx, dy, w, t):
    """A reference strand splits a newly visible warm surface at the mouth."""
    k = round(.047*w)

    def ridge(z):
        return z-np.maximum(np.roll(z, k, 1), np.roll(z, -k, 1))

    b, g, r = cv2.split(series[t].astype(np.float32))
    original = ridge(ref[:, :, 1])
    warm = (r-g > 24) & (r-b > 30) & (np.abs(series[t]-ref).mean(2) > 15)
    valid = ((abs(dx) < .38) & (dy > -.05) & (dy < .25) & (original > 20)
             & (ridge(g) > 18) & np.roll(warm, -k, 1) & np.roll(warm, k, 1))
    if valid.sum() < .004*w*w or np.ptp(dy[valid]) < .16:
        return None
    if (np.median((r-g)[valid]) > 50 or np.median((r-b)[valid]) > 69
            or np.abs(series[t][valid]-ref[valid]).mean() > 28):
        return None
    # The strand must be connected. Arbitrary points all over the rim
    # cannot be assembled into a thread by projecting onto one axis.
    height = max(cv2.connectedComponentsWithStats(valid.astype(np.uint8))[2][1:, 3])
    if height < .10*w:
        return None
    return [t, int(valid.sum()), int(height), round(float(np.median(dx[valid])), 4)]


def _moving_cords(series, ref, dx, dy, w, lower):
    """Require hanging strands to move outside the entire descending ball."""
    texture = _texture(ref[:, :, 1], w)
    evidence = []
    for u, a, b, width, height, _ in lower:
        if not .50 < b < 1.40:
            continue
        radius = max(.39, .60*max(width, height))
        free = (np.hypot(dx-a, dy-b) > radius) & (dy > .08) & (dy < .63) & (abs(dx) < .43)
        im = series[u].astype(np.float32)
        current = _texture(im[:, :, 1], w)
        delta = np.abs(im-ref).mean(2)
        changed = free & (delta > 13)
        fresh = changed & (current > 14) & (texture < 6) & (im[:, :, 2]-im[:, :, 1] < 37)
        former = changed & (current < 6) & (texture > 14)
        if (fresh.sum() >= .006*w*w and former.sum() >= .014*w*w
                and min((fresh & (dx*sg > 0)).sum() for sg in (-1, 1)) >= .001*w*w
                and delta[free].mean() > 10):
            evidence.append([u, int(fresh.sum()), int(former.sum())])
    return evidence


def quick_drop(series, rim, t, base):
    """An isolated sampled pulse without a ball track needs a full pixel witness."""
    measured = _references(series, rim, t, base)
    if not measured:
        return None
    dx, dy, refs = measured
    ref, w = refs[0], rim[2]
    lips = [_lip(q, dx, dy, w) for q in refs]
    if None in lips or abs(lips[0]-lips[1]) > 1:
        return None
    cord = _thread_at_contact(series, ref, dx, dy, w, t)
    if not cord:
        return None
    trace = _outline(series, dx, dy, ref, rim, t, base, mouth=cord)
    if not trace:
        return None
    upper, lower = trace
    if (len(upper) < 2 or upper[-1][2]-upper[-2][2] < .18 or upper[-2][2] > -.55
            or lower[0][2] < .28 or (lower[0][0]-t)*base > .045 or len(lower) < 7):
        return None
    clear = []
    for u, a, b, *_ in lower:
        if not .70 <= b <= 1.43:
            continue
        body = np.hypot(dx-a, dy-b) < .18
        blue, green, red = cv2.split(series[u].astype(np.float32))
        if ((red-green > 25) & (red-blue > 35))[body].mean() < .90:
            return None
        clear.append(u)
    if len(clear) < 3 or (clear[-1]-clear[0])*base < .06:
        return None
    displaced = _moving_cords(series, ref, dx, dy, w, lower)
    if len(displaced) < 3:
        return None
    motion = _return_motion(series, ref, dx, dy, w, t, base, clear)
    recovery = _late_mesh(series, dx, dy, refs, t, base)
    if not motion or recovery is None or recovery <= 10 or len(motion["swing"]) < 7:
        return None
    return dict(method="brief_arrival", rail=lips, above=upper, displaced=displaced, mesh=[cord], trigger=t,
                outlet=dict(body=lower, clear=clear), recovery=round(recovery, 3), **motion)


def _closing_trace(path, upper, lower):
    """The tracked and visible portions must agree through the final frame."""
    by_time = {p[0]: p for p in path}
    if (len(by_time) != len(path) or any(u not in by_time for u, *_ in upper+lower)
            or path[-1][0] != lower[-1][0] or path[-1][2] < .85
            or any(q[2] <= p[2] or q[0] <= p[0] for p, q in zip(path, path[1:]))):
        return False
    for u, x, y, *_ in upper+lower:
        _, a, b, d, _ = by_time[u]
        if not .36 < d < .65 or hypot(x-a, y-b) > .16:
            return False
    return (sum(q[4] > .60 and q[2] < -.40 for q in path) >= 2
            and all(by_time[u][4] > .60 for u, *_ in lower[1:]))


def at_boundary(series, rim, event, base, end):
    """At the scan's right boundary use only complete in-range frame evidence."""
    t = event["pts"]
    times = list(series)
    if (not times or t not in series or not .15 <= (end-t)*base <= .32
            or (t-times[0])*base < .78 or not 0 < (end-times[-1])*base <= .043
            or any(not 0 < (b-a)*base <= .043 for a, b in zip(times, times[1:]))):
        return None
    x, y, w = rim
    yy, xx = np.indices(series[t].shape[:2])
    dx, dy = (xx-x)/w, (yy-y)/w
    refs = []
    for a, b in ((-.84, -.61), (-.60, -.36)):
        group = [im for u, im in series.items() if a <= (u-t)*base <= b]
        if len(group) < 5:
            return None
        refs.append(np.median(group, axis=0).astype(np.float32))
    ref = refs[0]
    lips = [_lip(r, dx, dy, w) for r in refs]
    cords = [_thread_at_contact(series, r, dx, dy, w, t) for r in refs]
    if (None in lips or abs(lips[0]-lips[1]) > 1 or None in cords
            or abs(cords[0][-1]-cords[1][-1]) > .04):
        return None
    traced = _outline(series, dx, dy, ref, rim, t, base, mouth=cords[0], clipped=True)
    if not traced:
        return None
    upper, lower = traced
    if (lower[0][0] != t or lower[-1][0] != times[-1]
            or not _closing_trace(event["path"], upper, lower)):
        return None
    sides = (abs(dx) > .72) & (abs(dx) < 1.13) & (abs(dy) < .90)
    mid = (abs(dx) < .33) & (dy > .22) & (dy < .77)
    if sides.sum() < w*w or min(ref[sides & (sign*dx > 0), 1].std() for sign in (-1, 1)) < 16:
        return None
    texture = _texture(ref[:, :, 1], w)
    covered, clear, motion = [], [], []
    for u, a, b, *_ in lower:
        image = series[u].astype(np.float32)
        lip = _lip(image, dx, dy, w)
        if lip is None or abs(lip-lips[0]) > 1 or np.abs(image[sides]-ref[sides]).mean() > 6:
            return None
        blue, green, red = cv2.split(image)
        body = (np.hypot(dx-a, dy-b) < .185) & (dy > .16)
        wire = (_texture(green, w) > 12) & (_texture(blue, w) > 10) & (texture < 10) & body
        count = int(wire.sum())
        warm = ((red-green > 25) & (red-blue > 35))[body].mean()
        shift = float(np.abs(image[mid]-ref[mid]).mean())
        if (warm < .80 or count >= .012*w*w and
                (np.median((red-green)[wire]) > 52 or np.median((red-blue)[wire]) > 70)):
            return None
        if (.30 <= b < .65 and count >= .012*w*w and shift >= 18
                and np.ptp(dx[wire]) >= .20 and np.ptp(dy[wire]) >= .17):
            covered.append([u, count])
        if b >= .72 and count < .004*w*w and warm > .90:
            clear.append(u)
        motion.append([u, lip, round(shift, 2)])
    shift = _moving_cords(series, ref, dx, dy, w, lower)
    if (len(shift) < 3 or shift[-1][0] != times[-1]
            or not any((q[0]-p[0])*base <= .043 for p, q in zip(covered, covered[1:]))
            or clear[-2:] != times[-2:] or covered[-1][0] >= clear[0]):
        return None
    return dict(method="boundary_exit", rail=lips, above=upper, mesh=covered, cord=cords,
                outlet=dict(body=lower, clear=clear), motion=motion, displaced=shift, end=end)


def brief_arrivals(obs, resets, base):
    """Recheck a short upper arrival followed by a sustained moving net."""
    for j in range(5, len(obs)-4):
        t, top, mid, bottom = obs[j]
        if top < .06 or max(mid, bottom) > .06:
            continue
        rows = obs[j-5:j+5]
        if (any(u in resets for u, *_ in rows)
                or any(not .03 < (b[0]-a[0])*base < .085 for a, b in zip(rows, rows[1:]))
                or sum(max(q[1:]) < .06 for q in rows[:5]) < 4):
            continue
        first, drop, *after = rows[6:]
        if (first[2] < .07 or first[3] > .06 or drop[3] < .10 or drop[2] < .15
                or any(q[2] < .12 or q[1] > .10 or q[3] > .10 for q in after)):
            continue
        yield first[0], [[u, *(round(float(q), 4) for q in p)] for u, *p in rows]


def _cradle(series, ref, dx, dy, w, t, base, lower, entry):
    """A warm disk, constrained by the seed, remains wrapped before release."""
    texture = _texture(ref[:, :, 1], w)
    x0, y0 = entry[1:3]
    waiting = []
    side = round(.25*w) | 1
    outside = (abs(dx) < 1.2) & (abs(dy) < .90) & (np.hypot(dx-x0, dy-y0) > .35)
    for u, frame in series.items():
        if not t <= u < lower[0][0]:
            continue
        im = frame.astype(np.float32)
        b, g, r = cv2.split(im)
        delta = np.abs(im-ref).mean(2)
        # A second ball can be joined to this one by a thin rail of the
        # same hue. Test the density of the second core before closing.
        disk = (r-b > 30) & (r-g > 22) & (delta > 16)
        if cv2.blur(disk.astype(np.float32), (side, side))[outside].max() > .65:
            return None
        valid = (r-b > 38) & (r-g > 26) & (delta > 18) & (g > 62)
        core = np.hypot(dx-x0, dy-y0) < .155
        wires = core & (_texture(g, w) > 12) & (_texture(b, w) > 9) & (texture < 9) & (g > 90) & (r-g < 45)
        warm = float(valid[core].mean())
        if warm < .48 or wires.sum() < .002*w*w:
            return None
        waiting.append([u, int(wires.sum()), round(warm, 3)])
    if len(waiting) < 3 or (waiting[-1][0]-t)*base < .065:
        return None
    covered, clear = [], []
    for u, x, y, *_ in lower:
        image = series[u].astype(np.float32)
        b, g, r = cv2.split(image)
        d = np.hypot(dx-x, dy-y)
        body = d < .195
        strand = body & (_texture(g, w) > 12) & (_texture(b, w) > 9) & (texture < 9) & (g > 90) & (r-g < 45)
        n = int(strand.sum())
        warm = ((r-g > 25) & (r-b > 35))[body].mean()
        if (.20 < y < .55 and n > .007*w*w and (strand & (d < .13)).sum() > .003*w*w
                and warm > .72 and np.ptp(dx[strand]) > .16 and np.ptp(dy[strand]) > .14):
            covered.append([u, n])
        if .75 < y < 1.40 and n < .003*w*w and warm > .91:
            clear.append(u)
    if (len(covered) < 3 or (covered[-1][0]-covered[0][0])*base < .06 or len(clear) < 3
            or any((b-a)*base > .043 for a, b in zip(clear, clear[1:]))):
        return None
    return waiting, covered, clear


def held_exit(series, rim, seed, base):
    """A verified rail can bridge a detector split during a prolonged entry."""
    t = seed["pts"]
    measured = _references(series, rim, t, base)
    if not measured or len(seed.get("evidence") or ()) != 2:
        return None
    dx, dy, refs = measured
    ref, w = refs[0], rim[2]
    first, last = seed["evidence"]
    if (len(first) != 5 or len(last) != 5 or last[0] != t
            or not .04 <= (t-first[0])*base < .20 or first[4] < .56 or last[4] < .36
            or not -.60 < first[2] < -.22 or not .02 < last[2] < .24
            or abs(first[1]) > .28 or abs(last[1]) > .28 or abs(last[1]-first[1]) > .36
            or not all(.38 < q[3] < .68 for q in (first, last))):
        return None
    lips = [_lip(q, dx, dy, w) for q in refs]
    if None in lips or abs(lips[0]-lips[1]) > 1:
        return None
    outline = _outline(series, dx, dy, ref, rim, t, base, held=True)
    if not outline:
        return None
    upper, lower = outline
    if (not .08 < (lower[0][0]-t)*base <= .20 or abs(lower[0][1]-last[1]) > .16
            or lower[0][2]-last[2] > .27 or lower[0][2] <= last[2] or len(lower) < 9
            or not any(abs(u-first[0])*base <= .04 and hypot(x-first[1], y-first[2]) < .12
                       for u, x, y, *_ in upper)):
        return None
    if first[0] not in series or last[0] not in series:
        return None
    for u, image in series.items():
        if not first[0] <= u <= last[0]:
            continue
        fraction = (u-first[0])/(last[0]-first[0])
        x = first[1]+fraction*(last[1]-first[1])
        y = first[2]+fraction*(last[2]-first[2])
        core = np.hypot(dx-x, dy-y) < .15
        frame = image.astype(np.float32)
        b, g, r = cv2.split(frame)
        mask = (r-b > 34) & (r-g > 24) & (np.abs(frame-ref).mean(2) > 16)
        if mask[core].mean() < .48:
            return None
    wrap = _cradle(series, ref, dx, dy, w, t, base, lower, last)
    if not wrap:
        return None
    waiting, covered, clear = wrap
    displaced = _moving_cords(series, ref, dx, dy, w, lower)
    if (len(displaced) < 3 or displaced[-1][0] < clear[1]
            or not any(u >= clear[0] and min(n, m) >= .012*w*w for u, n, m in displaced)):
        return None
    board = _return_motion(series, ref, dx, dy, w, t, base, clear, registration_only=True)
    if not board:
        return None
    return dict(method="caught_exit", above=upper, rail=lips, mesh=covered, waiting=waiting,
                outlet=dict(body=lower, clear=clear), displaced=displaced, **board)


def outside_edge(series, rim, event, base):
    """Two measured rail occlusions, loss of mesh and a quiet uncovered net."""
    t = event["pts"]
    measured = _references(series, rim, t, base)
    if not measured:
        return None
    dx, dy, refs = measured
    x, y, w = rim
    lips = [_front(q, x, y, w, round(.05*w)) for q in refs]
    if None in lips or abs(lips[0]-lips[1]) > 1:
        return None
    late = _late_mesh(series, dx, dy, refs, t, base, start=.19)
    sides = (abs(dx) > .72) & (abs(dx) < 1.13) & (abs(dy) < .90)
    if (late is None or late > 6 or sides.sum() < w*w
            or any(abs(im[sides]-refs[0][sides]).mean() > 6 for u, im in series.items()
                   if -.12 <= (u-t)*base < .65)):
        return None
    path = {point[0]: point[1:] for point in event["path"]}
    ticks = [u for u in series if -.105 <= (u-t)*base <= .18]
    if (len(path) != len(event["path"]) or len(ticks) < 8 or not all(u in path for u in ticks)
            or path[ticks[0]][1] > -.30 or path[ticks[-1]][1] < 1.05):
        return None
    iron, cover, previous = [], [], None
    zone = (abs(dx) < .43) & (dy > 0) & (dy < .72)
    for u in ticks:
        a, b, d, conf = path[u]
        if (not .42 < d < .66 or conf < .41 or abs(a) > .68
                or previous and (abs(a-previous[0]) > .19 or not -.012 <= b-previous[1] < .38
                                 or abs(d-previous[2]) > .07)):
            return None
        previous = a, b, d
        im = series[u].astype(np.float32)
        blue, green, red = cv2.split(im)
        body = np.hypot(dx-a, dy-b) < .185
        warm = (red-green > 30) & (red-blue > 41)
        if (warm[body].mean() < .93 or (red-green)[body].mean() < 42
                or _second_disk(im, refs[0], dx, dy, w)):
            return None
        if abs(b+(y-lips[0])/w) < .17:
            cols = (abs(dx[0]-a) < .31*d) & (abs(dx[0]) < .44)
            if cols.sum() < .08*w:
                return None
            old = min(_edge_strength(q, lip, cols) for q, lip in zip(refs, lips))
            now = _edge_strength(im, lips[0], cols)
            if old > 36 and now < min(13, .34*old):
                iron.append([u, round(old, 2), round(now, 2)])
        if not 0 <= b <= .70:
            continue
        core = zone & body
        n, m, seen = [int((_texture(q[:, :, 1], w)[core] > 10).sum()) for q in [*refs, im]]
        if (core & (_texture(green, w) > 12) & (red-green < 36)).any():
            return None
        if min(n, m) > .013*w*w and seen <= .09*min(n, m):
            cover.append([u, b, n, m, seen])
    if (len(iron) < 2 or len(cover) < 2 or cover[0][0] <= iron[-1][0]
            or cover[-1][1]-cover[0][1] < .22 or cover[-1][1] < .28
            or any((b[0]-a[0])*base > .043 for seq in [iron, cover] for a, b in zip(seq, seq[1:]))):
        return None
    # A quick displacement outside the ball can be over before the
    # late reference window. Preserve the original check in that case.
    trace = [[u, *path[u][:2], path[u][2], path[u][2], 0] for u in ticks]
    if len(_moving_cords(series, refs[0], dx, dy, w, trace)) >= 2:
        return None
    return dict(method="side_rail", previous=event["reason"], lip=lips, iron=iron,
                strands=cover, recovery=round(late, 3))


def interrupted(series, rim, event, base, stop):
    """Ball caught by the net, then visible below it just as the camera is blocked.

    Use no pixels beyond the first motion sample. A newly arriving obstruction
    may cover one side only on that sample. The ball, the moving cords and the
    opposite edge of the board must remain separately visible.
    """
    ticks, t = list(series), event["pts"]
    if (not ticks or ticks[-1] != stop or t not in series or (t-ticks[0])*base < .78
            or not .05 <= (stop-t)*base <= .16
            or any(not 0 < (b-a)*base <= .043 for a, b in zip(ticks, ticks[1:]))):
        return None
    x, y, w = rim
    yy, xx = np.indices(series[t].shape[:2])
    dx, dy = (xx-x)/w, (yy-y)/w
    refs = []
    for lo, hi in ((-.84, -.61), (-.60, -.36)):
        frames = [frame for u, frame in series.items() if lo <= (u-t)*base < hi]
        if len(frames) < 5:
            return None
        refs.append(np.median(frames, axis=0).astype(np.float32))
    rail = [_lip(q, dx, dy, w) for q in refs]
    if None in rail or abs(rail[0]-rail[1]) > 1:
        return None
    ref = refs[0]
    times = [u for u in ticks if (u-t)*base >= -.23]
    mouth = times[times.index(t)-1]
    cords = [_thread_at_contact(series, r, dx, dy, w, mouth) for r in refs]
    if None in cords or abs(cords[0][-1]-cords[1][-1]) > .04:
        return None
    path = {u: (a, b, d, c) for u, a, b, d, c in event["path"]}
    sides = [(dx*s > .64) & (dx*s < 1.22) & (abs(dy) < .92) for s in (-1, 1)]
    texture = _texture(ref[:, :, 1], w)
    upper, lower, covered = [], [], []
    previous = None
    for u in times:
        im = series[u].astype(np.float32)
        delta = np.abs(im-ref).mean(2)
        quiet = [delta[side].mean() <= 7 for side in sides]
        if u != stop and (not all(quiet) or _second_disk(im, ref, dx, dy, w, close=True)):
            return None
        if u == stop and (sum(quiet) != 1 or not any(
                stable and ref[region, 1].std() > 18 for stable, region in zip(quiet, sides))):
            return None
        bodies = _bodies(im, ref, rim, dx, dy)
        if u == mouth:
            if bodies:
                return None
            continue
        if u not in path:
            return None
        a, b, d, confidence = path[u]
        if not (.38 <= d <= .64 and abs(a) < .42):
            return None
        blue, green, red = cv2.split(im)
        warm = (red-green > 24) & (red-blue > 32)
        if u < mouth:
            if (b > .03 or confidence < .50 or bodies
                    or upper and (not -.01 <= b-upper[-1][2] <= .32 or abs(a-upper[-1][1]) > .12)
                    or warm[np.hypot(dx-a, dy-b) < .15].mean() < .80):
                return None
            upper.append([u, a, b])
            continue
        if len(bodies) != 1 or (u != t and confidence < .55):
            return None
        cx, cy, width, height, area = bodies[0]
        if (not .32 < min(width, height) <= max(width, height) < .68
                or not .10 < area < .30 or abs(cx) > .28 or hypot(cx-a, cy-b) > .12
                or lower and (not .07 <= cy-lower[-1][2] <= .30 or abs(cx-lower[-1][1]) > .15)):
            return None
        radius = np.hypot(dx-cx, dy-cy)
        core = radius < .20
        wires = ((_texture(green, w) > 12) & (_texture(blue, w) > 9) & (texture < 10)
                 & (green > 90) & (red-green < 45) & core)
        n = int(wires.sum())
        if u != stop:
            lip = _lip(im, dx, dy, w)
            if (lip is None or abs(lip-rail[0]) > 1 or not .20 < cy < .63
                    or warm[core].mean() < .78 or n < .009*w*w
                    or (wires & (radius < .15)).sum() < .005*w*w
                    or min(np.ptp(dx[wires]), np.ptp(dy[wires])) < .22):
                return None
            # Bright seams fixed to a ball can mimic two strands. Reject a
            # pattern that moves as one with the disk across consecutive frames.
            wire = {(row-round(cy*w), col-round(cx*w)) for row, col in zip(*np.where(wires))}
            if previous and len(wire & previous) > .60*min(len(wire), len(previous)):
                return None
            previous = wire
            covered.append([u, n])
        else:
            # An unrelated disk on the unobscured side must not borrow the outlet.
            outside = (abs(dx) < 1.22) & (dy > -.45) & (dy < 1.6) & (radius > .35)
            k = round(.25*w) | 1
            density = cv2.blur((warm & (delta > 16)).astype(np.float32), (k, k))
            if (density[outside].max() > .60 or cy < .65 or warm[core].mean() < .94 or n > .003*w*w
                    or any(q[1] > -.55 for q in _bodies(im, ref, rim, dx, dy, upper=True))):
                return None
        lower.append([u, cx, cy, width, height, area])
    if (len(upper) < 4 or upper[0][2] > -.62 or upper[-1][2] < -.22 or len(covered) < 2
            or lower[-1][2]-lower[0][2] < .29 or abs(upper[-1][1]-lower[0][1]) > .22):
        return None
    movement = _moving_cords(series, ref, dx, dy, w, lower)
    if not movement or movement[-1][0] != stop:
        return None
    return dict(method="interrupted_exit", rail=rail, above=upper, mesh=covered, cord=cords,
                outlet=dict(body=lower, clear=[stop]), displaced=movement, end=stop)


def _separated_disk(frame, ref, dx, dy, w, a, b):
    # Measure the full crop instead of splitting a second ball at the lip.
    blue, green, red = cv2.split(frame)
    visible = ((red-blue > 28) & (red-green > 20) & (np.abs(frame-ref).mean(2) > 15)
               & (abs(dx) < 1.24) & (dy > -.90) & (dy < 1.66))
    # A blurred ball can have almost the same hue as the painted rim.
    # Look for a dense independent patch *before* masking the rail.
    radius = np.hypot(dx-a, dy-b)
    k = round(.27*w) | 1
    warm = cv2.blur((visible & (radius > .32)).astype(np.float32), (k, k))
    if ((warm > .75) & (radius > .43) & (abs(dx) < 1.2) & (abs(dy) < .26)).any():
        return True
    # On the rim the red paint is also warm. Require chroma apart
    # from the painted steel, or a disk extending outside that band.
    visible &= (abs(dy) > .20) | (abs(dx) > .51) | (green-blue > 15)
    side = round(.23*w) | 1
    disk = cv2.blur(_close_seams(visible, w).astype(np.float32), (side, side)) > .68
    return (disk & (radius > .41)).sum() >= .008*w*w


def _crossing_cord(im, dx, dy, w, a, b):
    """Count narrow, light ridges flanked by the ball's colour on both sides."""
    blue, green, red = cv2.split(im)
    warm = (red-blue > 26) & (red-green > 23)
    radius = np.hypot(dx-a, dy-b)
    if (warm & (radius < .155)).sum() < .045*w*w:
        return None
    edge = np.zeros_like(warm)
    k, h = max(2, round(.05*w)), max(1, round(.033*w))
    for sx, sy in ((k, 0), (0, k), (h, h), (h, -h)):
        du, dv = (sy, sx), (-sy, -sx)
        ridge = green-np.maximum(np.roll(green, du, axis=(0, 1)), np.roll(green, dv, axis=(0, 1)))
        edge |= (np.roll(warm, du, axis=(0, 1)) & np.roll(warm, dv, axis=(0, 1)) & (ridge > 11))
    cord = edge & (red-green < 41) & (green > 82) & (radius < .22) & (dy > -.095)
    return cord, radius


def _opaque_center(series, refs, dx, dy, w, ticks, path, *, minimum=.90):
    """Allow one weaker localization only when the full transit is opaque."""
    covered = []
    trace = []
    for u in ticks:
        a, b, d, _ = path[u]
        im = series[u].astype(np.float32)
        if _separated_disk(im, refs[0], dx, dy, w, a, b):
            return None
        if not -.20 <= b <= 1.25:
            continue
        trace.append([u, a, b, d, d, 0])
        core = np.hypot(dx-a, dy-b) < .30*d
        red = im[:, :, 2]-im[:, :, 1]
        contrast = min(float(np.abs(im[core]-q[core]).mean()) for q in refs)
        if (contrast < 28 or (red[core] > 36).mean() < .96
                or ((red < 38) & (_texture(im[:, :, 1], w) > 12) & core).any()):
            return None
        covered.append([u, round(contrast, 2)])
    if (len(covered) < 5 or trace[0][2] > 0 or trace[-1][2] < minimum
            or any(_moving_cords(series, ref, dx, dy, w, trace) for ref in refs)):
        return None
    return covered


def _bridged_roll(series, rim, ref, dx, dy, previous, path, base):
    """The previous seed must remain one visible ball all the way to this track."""
    start = previous["pts"]
    last = path[0][0]
    if start not in series or not 0 < (last-start)*base <= .44:
        return None
    above = []
    for u, frame in series.items():
        if not start <= u <= last:
            continue
        im = frame.astype(np.float32)
        upper = _bodies(im, ref, rim, dx, dy, upper=True)
        if len(upper) != 1 or _bodies(im, ref, rim, dx, dy):
            return None
        a, b, *_ = upper[0]
        if (abs(a) > .56 or _separated_disk(im, ref, dx, dy, rim[-1], a, b)
                or above and hypot(a-above[-1][1], b-above[-1][2]) > .28):
            return None
        above.append([u, a, b])
    evidence = previous["seeds"][0]["evidence"]
    if (not above or not evidence or evidence[-1][0] != start
            or hypot(above[0][1]-evidence[-1][1], above[0][2]-evidence[-1][2]) > .18
            or hypot(above[-1][1]-path[0][1], above[-1][2]-path[0][2]) > .18):
        return None
    return above


def _fixed_flanks(series, ref, dx, dy, w, lower, drawn):
    """Rigid backboard motion cannot count as moving cords on the ball."""
    centers = {u: (a, b) for u, a, b, *_ in lower}
    sides = (abs(dx) > .65) & (abs(dx) < 1.18) & (dy > -.84) & (dy < .50)
    stable = []
    for u, *_ in drawn:
        a, b = centers[u]
        keep = sides & (np.hypot(dx-a, dy-b) > .47)
        row, col = np.nonzero(keep)
        if len(row) < .63*w*w or ref[row, col, 1].std() < 12:
            return None
        current = series[u][row, col, 1].astype(np.float32)
        costs = [(float(np.abs(ref[row+j, col+i, 1]-current).mean()), i, j)
                 for j in range(-2, 3) for i in range(-3, 4)]
        best, x, y = min(costs)
        if x or y or best > 8 or sum(value <= best+.03 for value, _, _ in costs) != 1:
            return None
        stable.append([u, round(best, 3)])
    return stable


def _oblique_path(e, base):
    if (e["reason"] != "edge_or_side" or e["result"] != "review" or not e["path"]
            or e.get("cross_x") is None or abs(e["cross_x"]) > .18 or "ball" not in e["channels"]
            or any(p["direction"] not in {"unknown", "edge", "center"} for p in e["pixels"])):
        return None
    t = e["pts"]
    path = [p for p in e["path"] if -.34 <= (p[0]-t)*base <= .49]
    last = next((j for j, p in enumerate(path) if p[2] >= 1.48 and p[4] >= .58), None)
    if last is None:
        return None
    path = path[:last+1]
    sign = 1 if path[-1][1] > 0 else -1
    if (len(path) < 12 or abs(path[-1][1]) < .42 or abs(path[-1][1]) > 1.05
            or any(not .34 < p[3] < .79 for p in path)
            or not any(a*sign < -.20 and b < -.31 and score > .58 for _, a, b, _, score in path)
            or not any(abs(a) < .27 and -.30 < b < .08 and score > .53 for _, a, b, _, score in path)
            or not any(abs(a) < .36 and .02 < b < .38 and score > .52 for _, a, b, _, score in path)
            or any(not 0 < (p[0]-q[0])*base <= .072 or abs(p[1]-q[1]) > .51
                   or not -.035 < p[2]-q[2] < .60 for q, p in zip(path, path[1:]))):
        return None
    return path


def veiled_side(series, rim, event, base, path, previous=None):
    """Require cords across a moving ball before a tangential, bare exit."""
    t = event["pts"]
    measured = _references(series, rim, t, base)
    if not measured:
        return None
    dx, dy, refs = measured
    x, y, w = rim
    lips = [_lip(q, dx, dy, w) for q in refs]
    if None in lips or abs(lips[0]-lips[1]) > 1:
        return None
    ref = refs[0]
    covered, clear, lower = [], [], []
    path_map = {u: (a, b, d, score) for u, a, b, d, score in path}
    if not set(path_map).issubset(series):
        return None
    roll = None
    if previous:
        roll = _bridged_roll(series, rim, ref, dx, dy, previous, path, base)
        if not roll:
            return None
    centers = {u: point[:2] for u, point in path_map.items()}
    rail, gap = [], []
    for u, im0 in series.items():
        if not path[0][0] <= u <= path[-1][0]:
            continue
        im = im0.astype(np.float32)
        if u not in path_map:
            if gap or abs(u-t)*base > .06:
                return None
            before = max(p for p in path if p[0] < u)
            after = min(p for p in path if p[0] > u)
            a, b = [(i+j)*.5 for i, j in zip(before[1:3], after[1:3])]
            centers[u] = a, b
            gap.append(u)
        else:
            a, b, d, score = path_map[u]
        if _separated_disk(im, ref, dx, dy, w, a, b):
            return None
        if b < -.34:
            continue
        if -.24 < b < .12 and abs(a) < .27:
            band = (abs(dx) < .42) & (abs(dx-a) < .22) & (abs(dy-b) < .25)
            blue, green, red = cv2.split(im)
            warm = band & (red-green > 22) & (red-blue > 34) & (np.abs(im-ref).mean(2) > 15)
            if warm.sum() > .062*w*w:
                rail.append([u, round(float(np.median(dx[warm])), 4), int(warm.sum())])
        if u in gap or b < .18:
            continue
        bodies = _bodies(im, ref, rim, dx, dy)
        if len(bodies) != 1:
            return None
        c, h, width, height, area = bodies[0]
        if (abs(c-a) > .21 or abs(h-b) > .19 or not .36 <= width <= .79
                or not .30 <= height <= .78 or area > .31):
            return None
        lower.append([u, c, h, width, height, area])
        witness = _crossing_cord(im, dx, dy, w, a, b)
        if not witness:
            return None
        cord, radius = witness
        n, inner = int(cord.sum()), int((cord & (radius < .155)).sum())
        if (.24 < b < .69 and score >= .58 and n >= .013*w*w and inner >= .006*w*w
                and np.ptp(dx[cord]) > .25 and np.ptp(dy[cord]) > .19):
            covered.append([u, n, inner, round(float(np.median(dx[cord]))-a, 4),
                            round(float(np.median(dy[cord]))-b, 4)])
        if .72 < b < 1.36 and score > .60 and n <= .004*w*w:
            clear.append(u)
    for pixel in event["pixels"]:
        if pixel["direction"] != "edge":
            continue
        points = pixel.get("evidence", {}).get("edge") or []
        if len(points) < 3 or any(u not in centers or hypot(centers[u][0]-a, centers[u][1]-b) > .19
                                  for u, a, b, *_ in points):
            return None
    if (len(rail) < 2 or len(lower) < 6 or len(covered) < 2 or len(clear) < 3
            or not rail[-1][0] < covered[0][0] < covered[-1][0] < clear[0]
            or (covered[0][0]-rail[-1][0])*base > .18
            or (clear[0]-covered[-1][0])*base > .20
            or max(hypot(t[3]-covered[0][3], t[4]-covered[0][4]) for t in covered) < .065
            or any(not 0 < (b[0]-a[0])*base < .045 for a, b in zip(covered, covered[1:]))):
        return None
    drawn = _moving_cords(series, ref, dx, dy, w, lower)
    if (len(drawn) < 3 or (drawn[-1][0]-drawn[0][0])*base < .06
            or drawn[-1][0] < clear[0] or drawn[0][0] < covered[0][0]):
        return None
    flanks = _fixed_flanks(series, ref, dx, dy, w, lower, drawn)
    if not flanks:
        return None
    return dict(method="veiled_side", above=roll, approach_id=previous["id"] if previous else None,
                flanks=flanks,
                lip=lips, rail=rail, mesh=covered, displaced=drawn,
                outlet=dict(body=lower, clear=clear), interpolated=gap)


def _warm_peak(im, ref, dx, dy, kernel, *, bottom=1.63):
    # Cut out the static painted iron only for finding a centre. The
    # simultaneous-ball veto still sees the unmasked frame.
    b, g, r = cv2.split(im)
    paint = (ref[:, :, 2]-ref[:, :, 0] > 28) & (ref[:, :, 2]-ref[:, :, 1] > 21)
    disk = (r-b > 34) & (r-g > 24) & (np.abs(im-ref).mean(2) > 16) & ~paint
    support = cv2.filter2D(disk.astype(np.float32), -1, kernel, borderType=cv2.BORDER_CONSTANT)
    support[(abs(dx) > 1.14) | (dy < -.81) | (dy > bottom)] = 0
    _, score, _, (i, j) = cv2.minMaxLoc(support)
    return float(dx[j, i]), float(dy[j, i]), score


def _loose_mesh(series, ref, dx, dy, w, t, base, free, kernel):
    # A ball in front of a stationary net can obscure the cords while
    # crossing. Require both old knots to move and new ones to appear
    # after the bare ball has left the lower net.
    hanging = (abs(dx) < .38) & (dy > .22) & (dy < .80)
    texture = _texture(ref[:, :, 1], w)
    if (hanging & (texture > 9)).sum() < .045*w*w:
        return None
    recovery, knots = [], []
    for u, image in series.items():
        if u <= free or (u-t)*base > .84:
            continue
        im = image.astype(np.float32)
        # A second ball entering a quiet net cannot be the first one's
        # residual swing. Keep the outgoing tail below the search region.
        if _warm_peak(im, ref, dx, dy, kernel, bottom=.92)[2] >= .32:
            return None
        if (u-t)*base < .31 or recovery and is_repeat(series[recovery[-1][0]], image):
            continue
        shift = np.abs(im-ref).mean(2)
        tex = _texture(im[:, :, 1], w)
        moved = hanging & (shift > 14)
        loss = int((moved & (texture > 12) & (tex < 6)).sum())
        gain = int((moved & (texture < 6) & (tex > 12)).sum())
        if loss >= .004*w*w and gain >= .005*w*w and shift[hanging].mean() > 8:
            recovery.append([u, loss, gain])
            knots.append(im[:, :, 1][hanging])
    if (len(recovery) < 5 or (recovery[-1][0]-recovery[0][0])*base < .12
            or sum(np.abs(a-b).mean() > 3 for a, b in zip(knots, knots[1:])) < 3):
        return None
    return recovery


def _disk_kernel(w):
    radius = round(.22*w)
    yy, xx = np.indices((radius*2+1,)*2)-radius
    kernel = (xx**2+yy**2 <= radius**2).astype(np.float32)
    kernel /= kernel.sum()
    return kernel


def _carried_path(series, ref, dx, dy, w, t, base):
    kernel = _disk_kernel(w)
    points, threads, free = [], [], []
    for u, image in series.items():
        if not -.158 <= (u-t)*base <= .76:
            continue
        im = image.astype(np.float32)
        x, y, score = _warm_peak(im, ref, dx, dy, kernel)
        if not points and u < t and (score < .54 or y > -.25):
            continue
        if (score < .32 or not points and (u >= t or y > -.53)
                or points and hypot(x-points[-1][1], y-points[-1][2]) > .51
                or _separated_disk(im, ref, dx, dy, w, x, y)):
            return None
        ridge = _crossing_cord(im, dx, dy, w, x, y)
        count = 0 if ridge is None else int(ridge[0].sum())
        fresh = not points or not is_repeat(series[points[-1][0]], image)
        if fresh and u >= t and -.10 < y < .72 and count >= .010*w*w:
            threads.append([u, count])
        if fresh and y >= .89 and score >= .79 and count < .004*w*w:
            free.append(u)
        points.append([u, x, y, score])
        if y >= 1.13 and len(free) >= 2:
            break
    if (len(free) < 2 or len(threads) < 2 or free[0] <= threads[-1][0]
            or (free[-1]-free[0])*base < .026 or points[-1][2] < 1.13):
        return None
    return points, threads, free, kernel


def carried_exit(series, rim, e, base, approach, outlet, *, restart=False):
    """Check a single disk across the entry, wrapped turn and release."""
    t = e["pts"]
    measurement = _references(series, rim, t, base)
    if not measurement:
        return None
    dx, dy, refs = measurement
    ref, w = refs[0], rim[2]
    lips = [_lip(im, dx, dy, w) for im in refs]
    if None in lips or abs(lips[1]-lips[0]) > 1:
        return None
    observed = _carried_path(series, ref, dx, dy, w, t, base)
    if not observed:
        return None
    path, threads, free, kernel = observed
    # Start earlier than the first in-crop detection. A ball already
    # falling below the rim can otherwise lend motion to the new arrival.
    incoming = {p[0]: p[1:3] for p in e["path"]}
    for u, im in series.items():
        if (u < path[0][0] and (t-u)*base <= .42
                and _separated_disk(im.astype(np.float32), ref, dx, dy, w,
                                    *incoming.get(u, approach[1:3]))):
            return None
    by_time = {u: (x, y) for u, x, y, _ in path}
    if t not in by_time or max(map(abs, by_time[t])) > .27:
        return None
    for u, a, b, *_ in (approach, outlet):
        if u not in by_time or hypot(by_time[u][0]-a, by_time[u][1]-b) > .19:
            return None
    if any(u in by_time and hypot(x-by_time[u][0], y-by_time[u][1]) > .21
           for u, x, y, *_ in e["path"]):
        return None
    if restart:
        if (not all(abs(x) < .34 for u, x, *_ in path if u >= t)
                or any(y < b-.055 for (_, _, b, _), (_, _, y, _) in zip(path, path[1:]))
                or max(n for _, n in threads) < .022*w*w):
            return None
    else:
        held = [(u, x) for u, x, y, _ in path if u > t and abs(x) > .34 and -.11 < y < .52]
        overlap = {u for u, _ in threads}.intersection(u for u, _ in held)
        if (len(held) < 4 or len(overlap) < 2 or (held[-1][0]-held[0][0])*base < .12
                or any(x*held[0][1] <= 0 for _, x in held)
                or any(y < -.13 for u, _, y, _ in path if u > t)
                or any(held[0][0] < u < held[-1][0] and (abs(x) <= .34 or not -.11 < y < .52)
                       for u, x, y, _ in path)
                or any(hypot(x-a, y-b) > .31 for (u, a, b, _), (_, x, y, _) in zip(path, path[1:])
                       if u >= held[0][0])
                or abs(path[-1][1]) > .69 or (free[0]-t)*base < .25):
            return None
    moving = _loose_mesh(series, ref, dx, dy, w, t, base, free[-1], kernel)
    if not moving:
        return None
    # The very frames providing the residual swing must be registered,
    # even after the tracked ball has left the crop.
    verify = path+[[u, 3., 3.] for u, *_ in moving]
    flanks = _fixed_flanks(series, ref, dx, dy, w, verify, verify)
    if not flanks:
        return None
    return dict(method="caught_drop" if restart else "carried_exit", lips=lips, threads=threads,
                clear=free, flanks=flanks, moving=moving,
                disk=[[u, round(x, 4), round(y, 4), round(z, 4)] for u, x, y, z in path])


def drawn_exit(series, rim, t, base, arrival, exit_pair, path):
    """A continuous ball rolls or reverses at the rim and pulls the mesh sideways.

    Both detector fragments need independent colour, size and timing matches.
    Track the bare surface before the rail, then moving cords on the ball,
    an exposed ball below, and displaced strands separated from the ball.
    """
    measured = _references(series, rim, t, base)
    if not measured:
        return None
    dx, dy, refs = measured
    ref, w = refs[0], rim[2]
    lips = [_lip(q, dx, dy, w) for q in refs]
    if (None in lips or abs(lips[0]-lips[1]) > 1 or arrival[0] not in series
            or not set(p[0] for p in exit_pair+path).issubset(series)):
        return None
    above, rail, bodies, covered, bare = [], [], [], [], []
    lookup = {u: (a, b) for u, a, b, *_ in path}
    for u, raw in series.items():
        if u < arrival[0] or (u-t)*base > .47:
            continue
        im = raw.astype(np.float32)
        if not bodies:
            blue, green, red = cv2.split(im)
            disk = ((red-green > 21) & (red-blue > 34) & (np.abs(im-ref).mean(2) > 15)
                    & (abs(dx) < .66) & (dy > -.90) & (dy < .46))
            if not .085*w*w < disk.sum() < .31*w*w:
                return None
            a, b = float(np.median(dx[disk])), float(np.median(dy[disk]))
            if ((disk & (np.hypot(dx-a, dy-b) < .21)).sum() < .075*w*w or abs(a) > .40
                    or (not above and hypot(a-arrival[1], b-arrival[2]) > .145)
                    or (above and (abs(a-above[-1][1]) > .21 or not -.09 < b-above[-1][2] < .26))):
                return None
            above.append([u, round(a, 4), round(b, 4)])
            if -.25 < b < .12 and abs(a) < .28:
                cols = (abs(dx[0]-a) < .14) & (abs(dx[0]) < .405)
                edge = min(_edge_strength(q, lip, cols) for q, lip in zip(refs, lips))
                now = _edge_strength(im, lips[0], cols)
                if edge > 26 and now < .55*edge:
                    rail.append([u, round(edge, 2), round(now, 2)])
            if b < .13:
                if _separated_disk(im, ref, dx, dy, w, a, b) or _bodies(im, ref, rim, dx, dy):
                    return None
                continue
        balls = _bodies(im, ref, rim, dx, dy)
        if len(balls) != 1:
            return None
        a, b, width, height, area = balls[0]
        if (not .35 <= width <= .71 or not .26 <= height <= .76 or area > .27
                or _separated_disk(im, ref, dx, dy, w, a, b)
                or (not bodies and (not above or abs(a) > .32 or not .18 < b < .41
                                    or hypot(above[-1][1]-a, above[-1][2]-b) > .22))
                or (bodies and (abs(a-bodies[-1][1]) > .21 or not -.06 < b-bodies[-1][2] < .34))):
            return None
        bodies.append([u, a, b, width, height, area])
        cords = _crossing_cord(im, dx, dy, w, a, b)
        if not cords:
            return None
        mask, radius = cords
        n, m = int(mask.sum()), int((mask & (radius < .155)).sum())
        if (b < .69 and n >= .010*w*w and m >= .004*w*w
                and np.ptp(dx[mask]) > .24 and np.ptp(dy[mask]) > .19):
            covered.append([u, n, m, round(float(np.median(dx[mask]))-a, 4),
                            round(float(np.median(dy[mask]))-b, 4)])
        if b >= .69 and n <= .004*w*w:
            bare.append(u)
        if b >= 1.16:
            break
    if (len(above) < 5 or len(rail) < 2 or len(covered) < 4 or len(bare) < 3
            or len(bodies) < 8 or bodies[-1][2] < 1.16 or abs(bodies[-1][1]) < .40
            or not rail[-1][0] < covered[0][0] < covered[-1][0] < bare[0]
            or (covered[0][0]-rail[-1][0])*base > .14 or (bare[0]-covered[-1][0])*base > .21
            or any(not 0 < (v[0]-u[0])*base < .045 for u, v in zip(covered, covered[1:]))
            or max(hypot(p[3]-covered[0][3], p[4]-covered[0][4]) for p in covered) < .065):
        return None
    centers = {u: (a, b) for u, a, b, *_ in [*above, *bodies]}
    if any(u not in centers or hypot(a-centers[u][0], b-centers[u][1]) > .17
           for u, a, b, *_ in exit_pair):
        return None
    if path and any(u in centers and hypot(a-centers[u][0], b-centers[u][1]) > .19
                    for u, (a, b) in lookup.items()):
        return None
    moving = _moving_cords(series, ref, dx, dy, w, bodies)
    if len(moving) < 3 or not covered[0][0] < moving[0][0] or moving[-1][0] < bare[0]:
        return None
    flanks = _fixed_flanks(series, ref, dx, dy, w, bodies, moving)
    if not flanks:
        return None
    if not _distinct_exposures(series, rim, arrival[0], bodies[-1][0]):
        return None
    return dict(method="drawn_exit", lip=lips, above=above, rail=rail, mesh=covered, displaced=moving,
                flanks=flanks, outlet=dict(body=bodies, clear=bare))


def _drifting_mesh(series, refs, dx, dy, w, t, base, ticks, path, lips, iron, cover):
    """Separate slow lighting drift from a pull behind a rolling foreground ball."""
    if (len(iron) < 3 or len(cover) < 3 or path[ticks[0]][1] > -.29
            or path[ticks[-1]][1] < .70 or cover[-1][1]-cover[0][1] < .45
            or cover[-1][0] <= iron[-1][0] or any(path[u][3] < .72 for u in ticks)
            or any((b[0]-a[0])*base > .043 for a, b in zip(iron, iron[1:]))
            or any((b[0]-a[0])*base > .072 for a, b in zip(cover, cover[1:]))
            or any(_thread_at_contact(series, q, dx, dy, w, t) for q in refs)):
        return None
    # Follow past the hem. Exclude the next catch from the contact mask.
    tail = next((u for u in series if u > ticks[-1]), None)
    if tail not in path:
        return None
    a, b, d, conf = path[tail]
    x, y, size, _ = path[ticks[-1]]
    if (b < .94 or not .05 < b-y < .36 or abs(a-x) > .13 or abs(d-size) > .09 or conf < .72
            or (tail-ticks[-1])*base > .043):
        return None
    opaque = _opaque_center(series, refs, dx, dy, w, ticks, path, minimum=.70)
    if not opaque or len(opaque) < 6:
        return None
    mesh = (abs(dx) < .33) & (dy > .22) & (dy < .77)
    settled = [[u, *(round(float(np.abs(q[mesh]-img[mesh]).mean()), 3) for q in refs)]
               for u, img in series.items() if .14 <= (u-t)*base < .86]
    if (len(settled) < 12 or min(row[1] for row in settled[:3]) > 7
            or max(row[2] for row in settled) > 6.5 or max(row[1] for row in settled) > 10
            or max(row[2] for row in settled[-3:]) > 3
            or any(max(abs(u[1]-v[1]), abs(u[2]-v[2])) > 2 for u, v in zip(settled, settled[1:]))):
        return None
    return dict(method="opaque_drift", previous="observed_descent", lip=lips, iron=iron,
                strands=cover, opaque=opaque, tail=tail, settled=settled)


def _distinct_exposures(series, rim, first, last):
    """A new PTS on a copied image adds no evidence of motion."""
    x, y, w = rim
    sample = np.s_[int(y-.48*w):int(y+1.40*w), int(x-.7*w):int(x+.7*w)]
    checked = []
    for u, frame in series.items():
        if first <= u <= last:
            local = frame[sample]
            if not local.size or any(is_repeat(local, other) for other in checked[-3:]):
                return False
            checked.append(local)
    return len(checked) > 2


def _outside_arc(series, refs, dx, dy, w, event, base, ticks, path, lips):
    """An exposed ball continues in free fall beyond the rim while hiding the front rail.

    A painted stripe can look like net texture. Require an uninterrupted warm disk,
    measured protrusion beyond the rim and recovery of the very same iron edge.
    """
    t = event["pts"]
    stamps = list(series)
    around = stamps[stamps.index(ticks[0])-1:stamps.index(ticks[-1])+2]
    if ("ball" not in event.get("channels", ()) or event.get("cross_x") is None
            or len(path) != len(event["path"])
            or not .22 < abs(event["cross_x"]) <= .38 or not -.08 <= path[t][1] <= .14
            or path[ticks[0]][1] > -.28 or path[ticks[-1]][1] < .9
            or any(is_repeat(series[a], series[b]) for a, b in zip(around, around[1:]))
            or any(_thread_at_contact(series, q, dx, dy, w, t) for q in refs)):
        return None
    sign = 1 if event["cross_x"] > 0 else -1
    clock = np.asarray([float((u-t)*base) for u in ticks])
    xs, ys, sizes, confidence = np.asarray([path[u] for u in ticks]).T
    if (min(confidence) < .60 or min(xs*sign) < .18 or np.ptp(sizes) > .12
            or min(xs*sign+.5*sizes) < .50 or abs(event["cross_x"]-path[t][0]) > .06):
        return None
    drift = np.polyfit(clock, xs, 1)
    fall = np.polyfit(clock, ys, 2)
    if (sign*drift[0] < .18 or not 3 < fall[0] < 35
            or max(abs(np.polyval(drift, clock)-xs)) > .03
            or max(abs(np.polyval(fall, clock)-ys)) > .05):
        return None
    rail, clear, exposed, protrusion = [], [], [], []
    for u in ticks:
        a, b, d, _ = path[u]
        image = series[u].astype(np.float32)
        core = np.hypot(dx-a, dy-b) < .30*d
        pigment = image[:, :, 2]-image[:, :, 0]
        change = np.minimum(*(np.abs(image-q).mean(2) for q in refs))
        if (core.sum() < .035*w*w or (pigment[core] > 36).mean() < .98
                or (change[core] > 15).mean() < .60
                or ((pigment < 32) & core).any()
                or any(_second_disk(image, q, dx, dy, w, close=True) for q in refs)):
            return None
        exposed.append([u, round(float(pigment[core].min()), 2)])
        cols = (abs(dx[0]-a) < .21*d) & (abs(dx[0]) < .42)
        if cols.sum() < .16*w:
            return None
        old = min(_edge_strength(q, lip, cols) for q, lip in zip(refs, lips))
        low, high = sorted(_edge_strength(image, lip, cols) for lip in lips)
        if old < 30:
            return None
        if u <= t and high < .40*old:
            rail.append([u, round(old, 2), round(high, 2)])
        if u > t and low >= .78*old:
            clear.append([u, round(low, 2)])
        if .19 <= b <= 1.10:
            beyond = (sign*dx > .52) & (sign*dx < .64) & (abs(dy-b) < .09)
            if not beyond.any():
                return None
            support = ((change[beyond] > 16) & (pigment[beyond] > 30)).mean()
            if support < .15:
                return None
            protrusion.append([u, round(float(support), 3)])
    if (len(rail) < 3 or rail[-1][0] != t or len(clear) < 3 or len(protrusion) < 3
            or len(clear) != sum(u > t for u in ticks)
            or protrusion[-1][1] < .45 or path[protrusion[0][0]][1] > .40
            or any(ticks.index(b[0]) != ticks.index(a[0])+1 for a, b in zip(rail, rail[1:]))):
        return None
    mesh = (abs(dx) < .33) & (dy > .22) & (dy < .77)
    settled = [[u, *(round(float(np.abs(q[mesh]-img[mesh]).mean()), 3) for q in refs)]
               for u, img in series.items() if .14 <= (u-t)*base < .86]
    if (len(settled) < 12 or max(row[1] for row in settled) > 11
            or max(row[2] for row in settled) > 7 or max(row[2] for row in settled[-3:]) > 3
            or any(max(abs(u[1]-v[1]), abs(u[2]-v[2])) > 2 for u, v in zip(settled, settled[1:]))):
        return None
    return dict(method="outside_arc", previous=event["reason"], lip=lips, iron=rail,
                clear=clear, opaque=exposed, protrusion=protrusion, settled=settled)


def _swing_shapes(series, ref, rim, samples):
    """A translated view of the same net is not a new shape."""
    x, y, w = rim
    left, right = round(x-.33*w), round(x+.33*w)
    top, bottom = round(y+.20*w), round(y+.78*w)
    radius = max(3, round(.05*w))
    def tile(im):
        return im[top-radius:bottom+radius, left-radius:right+radius, 1].astype(np.float32)
    patterns = [tile(ref)]
    distinct = []
    for u, *_ in samples:
        patch = tile(series[u])
        mid = patch[radius:-radius, radius:-radius]
        if not mid.size:
            return []
        best = min(cv2.minMaxLoc(cv2.matchTemplate(old, mid, cv2.TM_SQDIFF))[0] for old in patterns)
        if best > mid.size*6**2:
            patterns.append(patch)
            distinct.append(u)
    return distinct


def woven_relock(series, rim, e, base, earlier):
    """Check the actual net during a short detector dropout. Keep the original PTS."""
    t, w = e["pts"], rim[2]
    data = _references(series, rim, t, base)
    if not data:
        return None
    dx, dy, refs = data
    ref = refs[0]
    lips = [_lip(q, dx, dy, w) for q in refs]
    if None in lips or abs(lips[0]-lips[1]) > 1:
        return None
    bridge = _bridged_roll(series, rim, ref, dx, dy, earlier, e["path"], base) if earlier else []
    if bridge is None:
        return None
    wires = _wires(series, ref, dx, dy, w, e, base)
    if not wires:
        return None
    dt = {u: float((u-t)*base) for u in series}
    outlet = _outlet(series, ref, rim, dy, dt, e, wires[0])
    body = (outlet or {}).get("body")
    if not body or len(body) < 5 or body[0][0] != wires[0][0]:
        return None
    # The dense detector can stop at the rim, or disappear behind the net.
    # Follow one visible disk on EVERY exposure, including that gap.
    route = {p[0]: p[1:3] for p in e["path"]}
    start, finish = e["path"][0][0], body[-1][0]
    if (not start < t < finish or e["path"][-1][0] > finish or t not in route
            or len(route) != len(e["path"]) or not route.keys() <= series.keys()
            or any(not a[0] < b[0] for a, b in zip(e["path"], e["path"][1:]))):
        return None
    route.update({p[0]: p[1:3] for p in body})
    points, covered, clear = [], [], []
    kernel = _disk_kernel(w)
    last_cords = None
    for u, frame in series.items():
        if u < start or u > finish:
            continue
        image = frame.astype(np.float32)
        x, y, strength = _warm_peak(image, ref, dx, dy, kernel)
        if (strength < .27 or u in route and hypot(x-route[u][0], y-route[u][1]) > .18
                or points and (hypot(x-points[-1][1], y-points[-1][2]) > .32
                               or y-points[-1][2] < -.10)):
            return None
        # Exposed red brackets can be the same colour as the ball. A second
        # *moving* disk outside the first one vetoes even an excellent exit.
        if u <= e["path"][-1][0] and _separated_disk(image, ref, dx, dy, w, x, y):
            return None
        mask = np.hypot(dx-x, dy-y) < .33
        rest = image.copy()
        rest[mask] = ref[mask]
        if _warm_peak(rest, ref, dx, dy, kernel)[2] >= .25:
            return None
        duplicate = points and is_repeat(series[points[-1][0]], frame)
        if duplicate and (u-points[-1][0])*base > .043:
            return None
        if not duplicate:
            if any(is_repeat(series[q[0]], frame) for q in points[:-1]):
                return None
            ridges = _crossing_cord(image, dx, dy, w, x, y)
            n = int(ridges[0].sum()) if ridges is not None else 0
            if u >= t and -.06 < y < .72 and n >= .010*w*w:
                # A seam painted on the ball can also be bright. The strands
                # must span two dimensions and change in ball coordinates.
                cx, cy = round(rim[0]+w*x), round(rim[1]+w*y)
                r = round(.22*w)
                cords = ridges[0][cy-r:cy+r+1, cx-r:cx+r+1]
                if cords.shape != (2*r+1, 2*r+1) or cords.sum() < .01*w*w:
                    return None
                if (last_cords is not None and (last_cords & cords).sum() >
                        .35*(last_cords | cords).sum()):
                    return None
                last_cords = cords
                if np.linalg.eigvalsh(np.cov(np.nonzero(cords)))[0] >= (.04*w)**2:
                    covered.append([u, n])
            if y >= .88 and strength > .80 and n < .004*w*w:
                clear.append(u)
            points.append([u, x, y, strength])
    if (len(points) < 8 or points[0][2] >= -.18 or points[-1][2] < 1.08
            or len(covered) < 3 or len(clear) < 2 or covered[-1][0] >= clear[0]
            or (covered[-1][0]-covered[0][0])*base < .06
            or not any(abs(x) < .25 and abs(y) < .20 for u, x, y, _ in points if abs(dt[u]) <= .08)):
        return None
    rail = stationary_rail(series, rim, t, base)
    if not rail:
        return None
    swing = _loose_mesh(series, ref, dx, dy, w, t, base, finish, kernel)
    alignment = _return_motion(series, ref, dx, dy, w, t, base, clear, registration_only=True)
    if not swing or not alignment:
        return None
    shapes = _swing_shapes(series, ref, rim, swing)
    if (len(shapes) < 4 or (shapes[-1]-shapes[0])*base < .12
            or (shapes[-1]-finish)*base < .22):
        return None
    return dict(method="woven_relock", shapes=shapes, lip=lips, rail=rail, bridge=bridge, mesh=wires,
                outlet=outlet, strands=covered, clear=clear, swing=swing, disk=points, **alignment)


def screened_glass(series, rim, event, base):
    """Omit a supplemental prompt only for a fully opaque, front-of-rim transit."""
    if (event["reason"] != "edge_or_side" or "motion" not in event["channels"]
            or event.get("clear_net") or not event.get("pixels")
            or any(q["direction"] != "unknown" for q in event["pixels"])):
        return None
    t, w = event["pts"], rim[2]
    data = _references(series, rim, t, base)
    if not data:
        return None
    dx, dy, refs = data
    lips = [_lip(ref, dx, dy, w) for ref in refs]
    if None in lips or lips[0] != lips[1] or any(_thread_at_contact(series, ref, dx, dy, w, t) for ref in refs):
        return None
    quiet = _late_mesh(series, dx, dy, refs, t, base, start=.23)
    if quiet is None or quiet > 6:
        return None
    path = {row[0]: row[1:] for row in event["path"]}
    lip, iron, mesh, route = lips[0], [], [], []
    for u, frame in series.items():
        dt = (u-t)*base
        if not -.105 <= dt < .23:
            continue
        if u not in path:
            return None
        a, b, d, conf = path[u]
        # Guard the gap between the falling disk and the quiet-net test.
        # A following ball can cross the rim before the first rebounds.
        im = frame.astype(np.float32)
        if _separated_disk(im, refs[0], dx, dy, w, a, b):
            return None
        if dt > .11:
            continue
        if abs(a) > .40 or not .41 < d < .68 or conf < .66:
            return None
        if route:
            prev, x, y = route[-1]
            if is_repeat(series[prev], frame):
                if abs(x-a)+abs(y-b) > .025 or (u-prev)*base > .042:
                    return None
                continue
            if not .025 < b-y < .40 or abs(a-x) > .14:
                return None
        route.append([u, a, b])
        if not -.25 <= b <= .70:
            continue
        core = np.hypot(dx-a, dy-b) < .30*d
        if (not core.any() or (im[:, :, 2]-im[:, :, 1] > 36)[core].mean() < .85
                or (_texture(im[:, :, 1], w)[core] > 10).any()):
            return None
        if abs(b+(rim[1]-lip)/w) <= .20:
            cols = (abs(dx[0]-a) < .28*d) & (abs(dx[0]) < .405)
            if cols.sum() < .19*w:
                return None
            old = min(_edge_strength(ref, lip, cols) for ref in refs)
            now = _edge_strength(im, lip, cols)
            if old >= 30 and now <= 10:
                iron.append([u, round(old, 2), round(now, 2)])
        if .18 <= b <= .62:
            count = min(int((_texture(ref[:, :, 1], w)[core] > 10).sum()) for ref in refs)
            if count > .02*w*w:
                mesh.append([u, count])
    if (len(route) < 6 or route[0][2] > -.30 or route[-1][2] < .78 or len(iron) < 2
            or not mesh or iron[-1][0] >= mesh[0][0]):
        return None
    return dict(method="opaque_glass", lip=lip, iron=iron, mesh=mesh, quiet=round(quiet, 3), route=route)
