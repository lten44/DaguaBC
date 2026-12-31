"""Optical confirmation when the ball disappears into a bunched white net.

Use native source frames. A pulse only requests inspection. Require a ball
shadow arriving at the exposed front rail, an occluded rear rail, a sustained
upward fold of the hem, then a compact body leaving and the net recovering.
"""
from __future__ import annotations

from math import hypot
import cv2
import numpy as np

from . import net_weave, occlusion
from .basket_pull import _white
from .events import Ball, Path


def _exit(img, delta, dx, dy, width):
    # The ball may be dull brown under the net, while the lower background
    # and white threads are neutral. All dimensions are in rim widths.
    warm = ((img[:, :, 2]-img[:, :, 0] > 6) & (delta > 12)
            & (abs(dx) < .84) & (dy > .88) & (dy < 1.95))
    binary = warm.astype(np.uint8)
    mask = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    # Closing can bridge a wire through one disk, but can also paste two
    # adjacent balls together. Preserve both raw components, even on a diagonal.
    if any(row[-1] > .11*width**2 for row in stats[1:]):
        _, _, raw_stats, raw_centers = cv2.connectedComponentsWithStats(binary)
        parts = [point for point, row in zip(raw_centers[1:], raw_stats[1:])
                 if row[-1] > .055*width**2]
        if any(hypot(a-x, b-y) > .36*width for i, (a, b) in enumerate(parts)
               for x, y in parts[i+1:]):
            stats, centers = raw_stats, raw_centers
    return [(round(float(dx[0, 0]+u/width), 4), round(float(dy[0, 0]+v/width), 4),
             round(float(area/width**2), 4))
            for (*_, area), (u, v) in zip(stats[1:], centers[1:]) if area > .055*width**2]


def _leaving(rows, base):
    track = []
    for tick, blobs in rows:
        if track and track[-1][2] > 1.50:
            # A second descending silhouette or an upward return can start
            # one frame after a convincing outlet. Check the remaining tail.
            if len(blobs) > 1 or any(y < 1.35 for _, y, _ in blobs):
                return None
            continue
        if not blobs:
            if track:
                break
            continue
        if len(blobs) != 1:
            return None
        x, y, area = blobs[0]
        if area > .34:
            return None
        if track:
            last, u, v, _ = track[-1]
            if (not 0 < (tick-last)*base <= .043 or abs(x-u) > .18
                    or not -.025 <= y-v <= .37):
                return None
        elif abs(x) > .70 or y > 1.17:
            return None
        track.append([tick, x, y, area])

    if (len(track) < 4 or track[-1][2] <= 1.50 or track[-1][2]-track[0][2] < .43
            or sum(p[3] > .09 for p in track) < 3):
        return None
    return track


def _lateral(series, ref, dx, dy, above, contact, body, base):
    """For an off-axis outlet, the net must pull in the same direction."""
    start, x, *_ = body[0]
    sign = 1 if x > 0 else -1
    path = [p for p in above if 0 < (contact-p[0])*base <= .16]
    if (len(path) < 3 or (contact-path[-1][0])*base > .045
            or sign*path[0][1] > -.43 or abs(path[-1][1]) > .35
            or path[-1][2]-path[0][2] < .30
            or any((b[0]-a[0])*base > .043 or b[2] <= a[2] or (b[1]-a[1])*sign <= .025
                   for a, b in zip(path, path[1:]))):
        return None
    return _pull_toward(series, ref, dx, dy, contact, start, sign, base)


def _pull_toward(series, ref, dx, dy, contact, start, sign, base):
    side = sign*dx
    band = (dy > .24) & (dy < .78)
    near, far = band & (side > .38) & (side < .78), band & (side < -.38) & (side > -.78)
    lit = _white(ref)
    if max(lit[near].mean(), lit[far].mean()) > .16:
        return None
    pulls = []
    for u, frame in series.items():
        if u > contact and -.16 <= (u-start)*base <= .06:
            white = _white(frame.astype(np.float32))
            gain = float(white[near].mean()-lit[near].mean())
            opposite = float(white[far].mean()-lit[far].mean())
            if gain >= .14 and opposite < .07:
                pulls.append([u, round(gain, 3), round(opposite, 3)])
    if (len(pulls) < 3 or pulls[0][0] >= start or (start-pulls[-1][0])*base > .08
            or any((b[0]-a[0])*base > .045 for a, b in zip(pulls, pulls[1:]))):
        return None
    return pulls


def _single_lift(folds, motion, base, *, tracked=False):
    # When the hem has folded all the way up, the upper mesh can briefly
    # disappear. A return to its usual position would indicate a new swing.
    for a, b in zip(folds, folds[1:]):
        gap = (b[0]-a[0])*base
        if gap <= .065:
            continue
        inside = [p for p in motion if a[0] < p[0] < b[0]]
        # A tracked ball can lift the entire hem out of view. Require
        # continuous near-total disappearance until the same hem returns.
        if (tracked and gap <= .32 and len(inside) >= 4
                and all(loss < .08 and shift >= 42 for _, _, loss, shift in inside)
                and max(p[3] for p in inside) >= 56):
            continue
        if gap > .16 or any(loss >= .16 or shift < 42 for t, _, loss, shift in motion if a[0] < t < b[0]):
            return False
    return True


def _same_outlet(route, last_rail, body, offset, base):
    """Veto a different ball between the final contact and the delayed exit.

    While hidden, a disk must still overlap the corridor from the hoop to
    the first visible outlet. For simultaneous detections the measured
    outlet centre must fall inside the tracked disk. Use the same vertical
    origin for both. Missing detections never constitute positive evidence.
    """
    first, outlet_x, *_ = body[0]
    recent = []
    visible = {u: (a, b+offset) for u, a, b, _ in body}
    for u, x, y, diameter, confidence in route:
        if u <= last_rail:
            continue
        radius = diameter/2
        if u < first and (x+radius < min(-.5, outlet_x) or x-radius > max(.5, outlet_x)):
            return False
        if 0 < (first-u)*base <= .10:
            recent.append(Ball(u, x, y, diameter, confidence))
        if u in visible:
            a, b = visible[u]
            if hypot(x-a, y-b) > radius:
                return False
    if recent:
        # A partial silhouette below the net does not estimate diameter.
        # Carry it from the last detection to check only the tracker's
        # displacement and direction limits, in the original time base.
        endpoint = Ball(first, *visible[first], recent[-1].d, 0.)
        if Path(recent).cost(endpoint, base, .10) is None:
            return False
    return True


def _rolling(approach, overlap, anchor, route, base):
    """A late pulse may refer to a ball that stayed on the rail for a while."""
    first = overlap[0][0]
    entry = [p for p in approach if 0 < (first-p[0])*base <= .16]
    path = {p[0]: p[1] for p in route if p[4] >= .4}
    common = [abs(a-path[u]) for u, a, _ in overlap if u in path]
    if (len(entry) < 3 or (first-entry[-1][0])*base > .043
            or entry[-1][2]-entry[0][2] < .30 or abs(entry[-1][1]-overlap[0][1]) > .20
            or any(b[2] <= a[2] or (b[0]-a[0])*base > .043 for a, b in zip(entry, entry[1:]))
            or any(q > first and y < -.18 for q, _, y in approach)
            or not first < anchor <= overlap[-1][0] or len(overlap) < 6 or (anchor-first)*base < .16
            or any((b[0]-a[0])*base > .043 or abs(b[1]-a[1]) > .25
                   for a, b in zip(overlap, overlap[1:]))
            or len(common) < 5 or max(common) > .14):
        return None
    return [[u, round(float(cx), 4), cols] for u, cx, cols in overlap]


def _hem_lift(evidence, motion, overlap, base, pull):
    """A tightly folded net may leave no white threads in the upper band.

    Trace the entire disappearance of the lower hem instead. Require the
    approach and the outlet as separate moving bodies, seen on opposite
    sides of the front rail, with a single sustained lift between them.
    """
    t = evidence["iron"][0]
    entry = [q for q in evidence["above"] if 0 <= (t-q[0])*base <= .18]
    body = evidence["exit"]
    if (len(entry) < 3 or (t-entry[-1][0])*base > .044 or len(body) < 5
            or entry[-1][2]-entry[0][2] < .34 or abs(entry[-1][1]) > .48
            or abs(entry[-1][1]-evidence["shade"][1]) > .26
            or not any(0 < (u-t)*base <= .16 for u, _, _ in overlap)
            or any(not 0 < (b[0]-a[0])*base <= .043 or abs(a[1]-b[1]) > .28 or b[2] < a[2]-.025
                   for a, b in zip(entry, entry[1:]))):
        return None
    lifted = [row for row in motion if .02 <= (row[0]-t)*base <= .56
              and row[2] < .35 and row[3] >= 43]
    if (len(lifted) < 7 or (lifted[-1][0]-lifted[0][0])*base < .16
            or (lifted[0][0]-t)*base > .16 or lifted[0][0] > body[0][0]
            or (body[0][0]-lifted[-1][0])*base > .10
            or any((b[0]-a[0])*base > .043 for a, b in zip(lifted, lifted[1:]))
            or sum(loss < .08 and shift >= 48 for _, _, loss, shift in lifted) < 5
            or sum(g >= .10 for _, g, _, _ in lifted) < 6
            or max(g for _, g, _, _ in lifted) < .22):
        return None
    peak = max(p[3] for p in lifted)
    recovered = [u for u, _, loss, change in motion
                 if u > max(body[-1][0], lifted[-1][0]) and loss > .64 and change < .62*peak]
    if len(recovered) < 3:
        return None
    return dict(evidence, sustained=True, recovery=recovered[:3], pull=pull,
                fold=[[u, round(g, 3), round(loss, 3), round(d, 2)] for u, g, loss, d in lifted])


def _witness_fold(evidence, motion, tracked, base):
    """Check a measured but unlinked passage against the registered mesh.

    For the paired detector check only. Require both contact and outlet
    on the measured path plus a sustained, displaced hem peaking at the
    same time as the independent, motion-compensated net witness.
    """
    passage = tracked["passage"]
    t = evidence["iron"][0]
    first = evidence["exit"][0][0]
    mesh = passage["mesh"]
    peak, value, side = mesh["peak"]
    if (abs(t-passage["contact"])*base > .043 or mesh["lateral"] or len(passage["exit"]) < 4
            or value < max(30, 5*side, 4*mesh["baseline"]) or not mesh.get("relaxation")
            or not t < peak < first or abs(first-passage["exit"][0][0])*base > .043
            or len({a[0] for a in passage["exit"]} & {a[0] for a in evidence["exit"]}) < 4):
        return None
    lifted = [row for row in motion if t < row[0] < first and row[2] < .56 and row[3] >= 36]
    if (len(lifted) < 6 or (lifted[-1][0]-lifted[0][0])*base < .09
            or (first-lifted[-1][0])*base > .09 or sum(row[1] >= .15 for row in lifted) < 5
            or any((b[0]-a[0])*base > .043 for a, b in zip(lifted, lifted[1:]))):
        return None
    high = max(lifted, key=lambda q: q[3])
    if high[3] < 47 or abs(high[0]-peak)*base > .043:
        return None
    quiet = [u for u, _, loss, shift in motion
             if u > evidence["exit"][-1][0] and loss > .65 and shift < .54*high[3]]
    if len(quiet) < 3:
        return None
    return dict(evidence, mesh_peak=peak, recovery=quiet[:3],
                fold=[[u, round(g, 3), round(loss, 3), round(d, 2)] for u, g, loss, d in lifted])


def measure(series, rim, anchor, base, *, tracked=None, late=None, sustained=False,
            deflected=False, rolling_seed=None, tighten=False, related=()):
    x, y, w = rim
    stamps = list(series)
    if (anchor not in series or not 44 <= w <= 144 or (anchor-stamps[0])*base < .78
            or (stamps[-1]-anchor)*base < .85
            or any(not 0 < (v-u)*base <= .043 for u, v in zip(stamps, stamps[1:]))):
        return None
    dt = {u: float((u-anchor)*base) for u in series}
    refs, planes, spans = [], [], []
    windows = ((-.84, -.59), (-.58, -.36), (.65, .96))
    if late is not None:
        # On a long roll the usual early reference contains the ball.
        # Take two independent backgrounds after the late pulse and check
        # the original approach against an uncontaminated pre-contact one.
        offset = float((late-anchor)*base)
        windows = ((offset+.65, offset+.80), (offset+.80, offset+.96), (-.85, -.76))
    for low, high in windows:
        ticks = [t for t in stamps if low <= dt[t] < high]
        if len(ticks) < 4:
            return None
        ref = np.median([series[t] for t in ticks], axis=0).astype(np.float32)
        plane = occlusion.projection(ref, (x, y), w)
        if not plane:
            return None
        spans.append([ticks[0], ticks[-1]])
        refs.append(ref)
        planes.append(plane)
    if np.ptp([p.lip for p in planes]) > 2:
        return None
    ref, p = refs[0], planes[0]
    dx, dy = p.horizontal, (p.rows-p.lip)/w
    lit = _white(ref)
    hem = (abs(dx) < .29) & (dy > .71) & (dy < .91)
    throat = (abs(dx) < .28) & (dy > .14) & (dy < .57)
    above = (abs(dx) < .60) & (dy > -.40) & (dy < -.035)
    side = (abs(dx) > .67) & (abs(dx) < 1.12) & (dy > -.30) & (dy < .80)
    contrast = p.red-p.blue
    back = (abs(dx) < .38) & (dy > .10) & (dy < .22) & (contrast > 35)
    if (lit[hem].mean() < .10 or p.green[hem].std() < 12 or not .05 < lit[throat].mean() < .70
            or back.sum() < .025*w*w or np.abs((ref-refs[1])[hem]).mean() > 14
            or any(np.abs((ref-r)[side]).mean() > 9 for r in refs[1:])):
        return None
    incoming, overlap, motion, leaving, approach = [], [], [], [], []
    start = -.84
    for t in stamps:
        if not start <= dt[t] <= .86:
            continue
        img = series[t].astype(np.float32)
        b, g, r = cv2.split(img)
        diff = np.abs(img-ref).mean(2)
        if -.26 <= dt[t] < .46 and diff[side].mean() > 12:
            return None
        dark = (p.green-g > 35) & (r-b > -8) & (img.mean(2) < 135)
        if dt[t] < .72:
            # Trace the free ball above the exposed front lip separately.
            mask = dark & (abs(dx) < 1.12) & (dy < -.035)
            _, _, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
            bodies = [[round(float((u-x)/w), 4), round(float((v-p.lip)/w), 4)]
                      for (*_, area), (u, v) in zip(stats[1:], centers[1:]) if area > .034*w*w]
            if len(bodies) > 1:
                return None
            if bodies:
                approach.append([t, *bodies[0]])
        if dt[t] < .15:
            shade = above & dark
            if shade.sum() > .04*w*w:
                cx = float(np.median(dx[shade]))
                if abs(cx) < .45:
                    incoming.append((t, cx, int(shade.sum())))
            hidden = back & (r-b < .65*contrast) & (diff > 22)
            if hidden.sum() > .020*w*w:
                cols = hidden.any(0)
                front = (occlusion._edge(g, r-b, p.step)[p.lip] > 16) & (p.edge > 16)
                shared = np.flatnonzero(front & cols)
                mx = float(np.median(dx[hidden]))
                if (len(shared) >= .21*w and len(shared) >= .60*cols.sum() and abs(mx) < .32
                        and np.max(np.diff(shared)) < .15*w):
                    overlap.append((t, mx, shared.tolist()))
        white = _white(img)
        gain = float(white[throat].mean()-lit[throat].mean())
        loss = float(white[hem].mean()/lit[hem].mean())
        motion.append([t, gain, loss, float(diff[hem].mean())])
        if dt[t] < .86:
            leaving.append((t, _exit(img, diff, dx, dy, w)))
    if tighten:
        return _tighten(series, rim, base, anchor, spans, ref, p, incoming, overlap, approach, leaving, motion,
                         tracked, related)
    if deflected:
        return _deflected(series, tracked, base, rim, p, dx, dy, back, ref, motion, approach, incoming, spans)
    # Only a measured, uninterrupted roll permits a later contact.
    # A free net swing does not constitute another arrival.
    hits = [(s, a) for a in overlap for s in reversed(incoming)
            if 0 < (a[0]-s[0])*base <= .085 and abs(a[1]-s[1]) < .40]
    if not hits:
        return None
    rolling = None
    if late is not None:
        rolling = _rolling(approach, overlap, anchor, tracked["path"], base)
        if not rolling or abs(hits[-1][1][0]-anchor)*base > .085:
            return None
    shadow, rail = hits[-1] if rolling else hits[0]
    contact = rail[0]
    if not -.30 <= dt[contact] <= .085:
        return None
    if any(u > contact and height < -.18 for u, _, height in approach):
        return None
    # Scan the entire arrival, including any earlier rim contact. A
    # lower ball before the final release, or two separate silhouettes,
    # would make ownership of the pulse ambiguous.
    active = [u for u, parts in leaving if parts]
    if (not active or active[0] <= contact
            or any(not parts for u, parts in leaving if active[0] < u < active[-1])):
        return None
    body = _leaving([(u, parts) for u, parts in leaving if u > contact], base)
    if not body or not .06 <= (body[0][0]-contact)*base <= .63:
        return None
    if late is not None:
        if late not in {q[0] for q in body[1:-1]}:
            return None
        if not _same_outlet(tracked["path"], rolling[-1][0], body, (p.lip-y)/w, base):
            return None
    evidence = dict(background=spans, lip=p.lip, above=approach,
                    shade=[shadow[0], round(shadow[1], 4), shadow[2]],
                    iron=[contact, rail[2]], exit=body)
    if rolling_seed:
        return _settled(series, rim, base, rolling_seed, ref, dx, dy, evidence, overlap, motion)
    if rolling:
        evidence["rim_chain"] = rolling
    if tracked and tracked["reason"] == "gap_or_reversal":
        bridge = net_weave.covered_drop(series, rim, tracked, base, ref, dt, overlap, body, p.lip)
        return dict(evidence, **bridge) if bridge else None
    pull = None
    if abs(body[0][1]) > .52:
        pull = _lateral(series, ref, dx, dy, approach, contact, body, base)
        if not pull:
            return None
    if sustained and tracked and tracked["reason"] == "net_unlinked":
        return _witness_fold(evidence, motion, tracked, base)
    if sustained:
        # Both shapes use the *same* tracked outlet and exclusion interval.
        extended = _hem_lift(evidence, motion, overlap, base, pull)
        if extended:
            return extended
    folds = [row for row in motion if .02 <= (row[0]-contact)*base <= .54
             and row[1] >= .18 and row[2] < .5 and row[3] > 38]
    if (len(folds) < 4 or (folds[-1][0]-folds[0][0])*base < .075
            or folds[0][0] > body[0][0] or (body[0][0]-folds[-1][0])*base > .20
            or not _single_lift(folds, motion, base, tracked=bool(tracked or sustained))):
        return None
    peak = max(folds, key=lambda q: q[3])
    if peak[3] < 48 or max(p[1] for p in folds) < .24:
        return None
    recovered = [u for u, gain, loss, shift in motion
                 if u > max(body[0][0], peak[0]) and loss > .64 and shift < .62*peak[3]]
    if len(recovered) < 3:
        return None
    return dict(evidence, fold=[[u, round(a, 3), round(b, 3), round(d, 2)] for u, a, b, d in folds],
                recovery=recovered[:3], pull=pull)


def held_board(series, rim, proof, base, *, since=None):
    """The tracker may stop after the exit as the net covers the rim.

    Check two disjoint patches of the backboard and both rail ends in every
    post-exit image, including the frames after a new lock. The moving middle
    of the net cannot be used for registration.
    """
    x, y, w = rim
    a, b = proof["background"][0]
    ref = np.median([im for t, im in series.items() if a <= t <= b], axis=0).astype(np.float32)
    yy, xx = np.indices(ref.shape[:2])
    dx, dy = (xx-x)/w, (yy-proof["lip"])/w
    strips = [(s*dx > .42) & (s*dx < .86) & (dy > -.42) & (dy < .13) for s in (-1, 1)]
    if any(ref[m].std(axis=0).max() < 16 for m in strips):
        return None
    checks = []
    stop = proof["exit"][-1][0]
    for u, frame in series.items():
        if u < (stop if since is None else min(stop, since)):
            continue
        scores = []
        for mask in strips:
            old = ref[mask]
            current = frame[mask].astype(np.float32)
            if current.std() < 20 or np.abs(current-old).mean() > 9:
                return None
            # Use spatial detail in the most textured channel. A uniform
            # coloured panel can have high variance across RGB alone.
            ch = int(old.std(axis=0).argmax())
            a1, a2 = old[:, ch], current[:, ch]
            if a2.std() < 14:
                return None
            corr = float(((a1-a1.mean())*(a2-a2.mean())).mean()/(a1.std()*a2.std()))
            if corr < .94:
                return None
            scores.append(round(corr, 4))
        checks.append([u, *scores])
    if not checks or (checks[-1][0]-stop)*base < .32:
        return None
    return checks


def _fast_lift(rows):
    # A fast diagonal ball can cross the upper band between samples.
    # Require an abrupt onset from quiet, then a sustained lower response.
    if any(max(row[1:]) >= .045 for row in rows[:5]):
        return False
    _, upper, center, low = rows[5]
    return (upper >= .04 and center > upper+.05 and center >= .11 and low >= .08
            and max(p[1] for p in rows[6:10]) < .045
            and sum(p[3] > .12 for p in rows[6:11]) >= 3
            and sum(p[2] > .12 and p[3] > .10 for p in rows[6:12]) >= 2)


def pulses(obs, resets, base):
    """Rare middle-to-lower pulses missed at the upper sampling phase.

    This is a request for a new pixel measurement, never a review item.
    Require quiet frames, upper arrival, lower response and a sustained
    contraction. The dense pass still has to prove entry and exit.
    """
    fast_index = None
    for i, (t, _, middle, low) in enumerate(obs):
        if middle < .11 or i < 5 or i+7 >= len(obs):
            continue
        scope = obs[i-5:i+8]
        if (any(row[0] in resets for row in scope)
                or any(not 0 < (b[0]-a[0])*base <= .11 for a, b in zip(scope, scope[1:]))):
            continue
        peak = (middle >= .16 and low <= .10 and middle >= obs[i-1][2] and middle > obs[i+1][2]
                and sum(max(row[2:]) < .055 for row in scope[:4]) >= 3
                and any(a > .04 and a > d+.025 for _, a, _, d in scope[2:5])
                and any(d > .15 and d > a+.08 for _, a, _, d in scope[6:9])
                and sum(c > .12 and d > .10 for _, _, c, d in scope[6:12]) >= 2)
        fast = _fast_lift(scope)
        if not fast and not peak:
            continue
        if fast:
            fast_index = i
        elif (fast_index is not None and 0 < i-fast_index <= 3
              and all(max(c, d) >= .055 and not (a > .04 and a > d+.025)
                      for _, a, c, d in obs[fast_index+1:i+1])):
            # This peak uses the same upper arrival and the same unbroken
            # middle/lower response. No quiet gap or fresh upper arrival
            # can be swallowed. The first request already covers the peak.
            continue
        yield t, [[u, *(round(float(x), 4) for x in bands)] for u, *bands in scope]


def sustained(obs, resets, base):
    """Request native frames for a long contraction between sample phases.

    Missing the upper-band peak is common at 60 ms spacing. Require a quiet
    net, then an upper arrival, sustained middle activity and a lower response.
    The first rising edge anchors the request, not the later maximum.
    """
    for i, (t, _, center, _) in enumerate(obs):
        if center < .16 or i < 6 or i+10 >= len(obs):
            continue
        region = obs[i-6:i+11]
        if (any(p[0] in resets for p in region)
                or any(not 0 < (b[0]-a[0])*base <= .10 for a, b in zip(region, region[1:]))
                or any(p[2] >= .16 for p in region[3:6])
                or sum(max(p[2:]) < .06 for p in region[:5]) < 3):
            continue
        if not any(a >= .025 and a > d+.015 for _, a, _, d in region[2:7]):
            continue
        tail = [p for p in region[6:] if (p[0]-t)*base <= .36]
        peak = max(p[2] for p in tail)
        if (len(tail) < 4 or peak < .32 or max(p[3] for p in region[7:]) < .10
                or not any(p[2] >= .24 and (p[0]-t)*base >= .12 for p in tail)
                or max(p[1] for p in tail[2:]) > .5*peak):
            continue
        yield tail[1][0], [[u, *(round(float(x), 4) for x in bands)] for u, *bands in region]


def single_diagonal(frames, rim, proof, base, *, inside=()):
    """A second ball can enter the upper net while the first is leaving."""
    x, y, w = rim
    first, last = proof["background"][0]
    ref = np.median([im for u, im in frames.items() if first <= u <= last], axis=0).astype(np.float32)
    rows, cols = np.indices(ref.shape[:2])
    dx, dy = (cols-x)/w, (rows-proof["lip"])/w
    side = round(.23*w) | 1
    region = (abs(dx) < 1.20) & (dy > -.72) & (dy < 1.55)
    start = proof["shade"][0]
    end = proof["exit"][-1][0]
    outlet = {u: (a, b) for u, a, b, _ in proof["exit"]}
    # A point inside the net can be the sole sighting before the outlet.
    # Use nearby observations only to veto an incompatible second ball.
    # No interpolated location ever establishes a positive observation.
    sightings = [(u, a, b+(y-proof["lip"])/w) for u, a, b in inside]
    previous = None
    for u, frame in frames.items():
        if u < start or (u-end)*base > .12:
            continue
        im = frame.astype(np.float32)
        b, g, r = cv2.split(im)
        delta = np.abs(im-ref).mean(2)
        # The red rail appears in the open weave. A brown or orange
        # core needs chroma distinct from that exposed paint.
        mask = (r-g > 9) & (r-b > 12) & (delta > 15) & ((g-b > 9) | ((r-g < 42) & (g-b > 1)))
        # Keep the original colour test, then close thin seams on a second disk.
        joined = mask | net_weave._close_seams(mask, w)
        dense = cv2.blur(joined.astype(np.float32), (side, side)) > .68
        active = dense & region
        if proof.get("method") == "tighten" and u < proof["exit"][0][0]:
            # No second path can replace the obscured ball mid-pull. Even
            # when only one dense patch is visible in each exposure, its
            # centre cannot jump to the far side of the hoop in one frame.
            core = active & (dy > -.14)
            if (core & (abs(dx) > .58)).sum() > .008*w*w:
                return False
            if core.sum() >= .005*w*w:
                cx, cy = float(np.median(dx[core])), float(np.median(dy[core]))
                if previous:
                    last_t, a, b = previous
                    elapsed = float((u-last_t)*base)
                    if elapsed <= .12 and (hypot(cx-a, cy-b) > .17+8*elapsed or b-cy > .24):
                        return False
                previous = u, cx, cy
        for t, a, h in sightings:
            if abs(u-t)*base <= .065 and u < proof["exit"][0][0]:
                radius = .38 + 4.0 * float(abs(u-t)*base)
                if (active & (np.hypot(dx-a, dy-h) > radius)).sum() >= .01*w*w:
                    return False
        if u in outlet:
            a, h = outlet[u]
            active &= np.hypot(dx-a, dy-h) > .38
        if active.sum() < .01*w*w:
            continue
        if u >= proof["exit"][0][0] or np.ptp(dx[active]) > .65 or np.ptp(dy[active]) > .65:
            return False
    return True


def _deflected(series, tracked, base, rim, p, dx, dy, back, ref, motion, approach, incoming, spans):
    """Verify a fast crossing with a compact, partly veiled outlet."""
    x, y, w = rim
    t = tracked["pts"]
    arrival = [row for row in tracked["path"] if -.36 <= (row[0]-t)*base < 0 and row[2] < -.34]
    if (len(arrival) < 4 or arrival[0][2] > -1.12 or arrival[-1][2] < -.64
            or abs(arrival[-1][1]) > .30 or any(not .35 < q[3] < .74 or q[4] < .44 for q in arrival[-4:])
            or any(not 0 < (b[0]-a[0])*base <= .043 or abs(b[1]-a[1]) > .21
                   or not .06 < b[2]-a[2] < .39 for a, b in zip(arrival, arrival[1:]))):
        return None
    upper = {q[0]: q[1:] for q in approach}
    if (not incoming or len(upper) < 3 or arrival[-1][0] != incoming[-1][0]
            or max(upper) != arrival[-1][0] or any(u not in upper
                or hypot(a-upper[u][0], b-upper[u][1]-(p.lip-y)/w) > .16 for u,a,b,*_ in arrival[-3:])):
        return None
    shade = incoming[-1]
    iron = []
    for u, frame in series.items():
        if not 0 < (u-shade[0])*base <= .065:
            continue
        b, g, r = cv2.split(frame.astype(np.float32))
        delta = np.abs(frame-ref).mean(2)
        hidden = back & (r-b < .65*(p.red-p.blue)) & (delta > 22)
        active = (occlusion._edge(g, r-b, p.step)[p.lip] > 16) & (p.edge > 16)
        edge = np.flatnonzero(active & hidden.any(0))
        if (hidden.sum() > .007*w*w and len(edge) > .21*w and active.sum() > .48*w
                and abs(np.median(dx[hidden])-shade[1]) < .40):
            iron.append((u, edge.tolist()))
    if not iron:
        return None
    contact = iron[0][0]
    folds = [row for row in motion if .02 <= (row[0]-contact)*base <= .54
             and row[1] >= .18 and row[2] < .45 and row[3] > 38]
    if (len(folds) < 5 or (folds[-1][0]-folds[0][0])*base < .08
            or (folds[0][0]-contact)*base > .14
            or any(loss > .50 or move < 32 for u, _, loss, move in motion if folds[0][0] < u < folds[-1][0])
            or max(row[3] for row in folds) < 55 or max(row[1] for row in folds) < .28):
        return None
    restored = [u for u, _, loss, move in motion if u > folds[-1][0] and loss > .55 and move < 43]
    rows = []
    for u, frame in series.items():
        if not -.42 <= (u-contact)*base <= .67:
            continue
        im = frame.astype(np.float32)
        b, g, r = cv2.split(im)
        delta = np.abs(im-ref).mean(2)
        warm = (r-b > 16) & (r-g > 7) & (g > 25) & (r < 185) & (delta > 15)
        mask = warm & (dy > .39) & (dy < 2.3) & (abs(dx) < 1.30)
        k = round(.06*w) | 1
        binary = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        stats = cv2.connectedComponentsWithStats(binary)[2]
        parts = [[round(float((i+m*.5-x)/w), 4), round(float((j+n*.5-p.lip)/w), 4),
                  round(float(count/(w*w)), 4)] for i, j, m, n, count in stats[1:] if count > .042*w*w]
        rows.append((u, parts))
    tail = _leaving(rows, base)
    if (len(restored) < 3 or not tail or not .02 < (tail[0][0]-contact)*base <= .30
            or not folds[0][0] <= tail[0][0] <= folds[-1][0]
            or any(u > tail[-1][0] and parts and any(b < 1.35 for _, b, _ in parts) for u, parts in rows)
            or any(u > restored[0] and gain > .18 and loss < .4 and move > 38
                   for u, gain, loss, move in motion)):
        return None
    pull = None
    lower = {u: (a, b) for u, a, b, _, score in tracked["path"] if u >= contact and score >= .40}
    if abs(tail[0][1]) > .50:
        # For a reversal, an actual sighting inside the net and the pull of
        # the fabric must both lie between entry and the off-axis outlet.
        sign = 1 if tail[0][1] > 0 else -1
        start = tail[0][0]
        if (sign*shade[1] >= 0 or sign*(tail[-1][1]-tail[0][1]) < .22 or not lower
                or any(not contact < u < start or not .08 < sign*a < sign*tail[0][1]
                       or not .24 < b < .76 for u, (a, b) in lower.items())):
            return None
        pull = _pull_toward(series, ref, dx, dy, contact, start, sign, base)
        if (not pull or len(pull) < 4 or pull[-1][0] < start
                or max(q[1] for q in pull) < .22 or (start-pull[0][0])*base < .07):
            return None
    else:
        shared = [(u, a, b) for u, a, b, _ in tail if u in lower]
        if (len(shared) < 4 or any(abs(a-lower[u][0]) > .12 or abs(b+(p.lip-y)/w-lower[u][1]) > .21
                                   for u, a, b in shared)
                or any(tail[-1][0] < u and b < 1.20 for u, (_, b) in lower.items())):
            return None
    proof = dict(background=spans, lip=p.lip, above=approach,
                 shade=[shade[0], round(shade[1], 4), int(shade[2])], iron=list(iron[0]), exit=tail,
                 method="deflected", approach_pts=[q[0] for q in arrival[-3:]], pull=pull,
                 fold=[[u, round(a, 3), round(b, 3), round(d, 2)] for u, a, b, d in folds],
                 recovery=restored[:3])
    observed = [(u, a, b) for u, (a, b) in lower.items() if u < tail[0][0]]
    return proof if single_diagonal(series, rim, proof, base, inside=observed) else None


def _settled(series, rim, base, seed, ref, dx, dy, evidence, overlap, motion):
    """Join a continuous roll to a covered, delayed outlet through moving cords."""
    _, y, w = rim
    start, sx, sy, *_ = seed["seeds"][0]["evidence"][-1]
    contact = evidence["iron"][0]
    body = evidence["exit"]
    release, bx, by, _ = body[0]
    roll = [row for row in evidence["above"] if start <= row[0] <= contact]
    if (len(roll) < 8 or roll[0][0] != start or (contact-roll[-1][0])*base > .043
            or not .32 <= (contact-start)*base <= .80 or not .18 < (release-contact)*base < .46
            or hypot(roll[0][1]-sx, roll[0][2]+(evidence["lip"]-y)/w-sy) > .16
            or abs(roll[-1][1]) > .32 or roll[-1][2] < -.19 or abs(roll[-1][1]-sx) < .34
            or not .70 <= by < 1.13 or abs(bx) > .42):
        return None
    sign = 1 if roll[-1][1] > sx else -1
    if (any(abs(a) > .66 or b < -.56 for _, a, b in roll)
            or any(not 0 < (v-u)*base <= .043 or not -.035 <= sign*(a2-a1) <= .13 or abs(b2-b1) > .15
                   for (u, a1, b1), (v, a2, b2) in zip(roll, roll[1:]))):
        return None
    rails = [(u, a) for u, a, _ in overlap if contact <= u < release]
    if (len(rails) < 4 or (rails[-1][0]-contact)*base < .09
            or abs(roll[-1][1]-rails[0][1]) > .16
            or any((v-u)*base > .043 or abs(a-b) > .15 for (u, a), (v, b) in zip(rails, rails[1:]))):
        return None
    # Dark warm core descends before neutral, textured strands cover it.
    # Require original measurements at both joins, with the exit below.
    region = (abs(dx) < .42) & (dy > .18) & (dy < .90)
    plain = net_weave._texture(ref[:, :, 1], w) < 7
    core, threads = [], []
    for u, img in series.items():
        if not contact < u <= release:
            continue
        frame = img.astype(np.float32)
        b, g, r = cv2.split(frame)
        changed = region & (np.abs(frame-ref).mean(2) > 15)
        warm = changed & (r-b > 9) & (r-g > 3)
        wire = changed & plain & (net_weave._texture(g, w) > 10) & (g > 115) & (abs(r-g) < 29)
        for rows, mask, area in ((core, warm, .060), (threads, wire, .016)):
            if mask.sum() > area*w*w:
                rows.append([u, round(float(np.median(dx[mask])), 4), round(float(np.median(dy[mask])), 4),
                             int(mask.sum())])
    if (len(core) < 4 or len(threads) < 3 or core[0][0] > rails[-1][0]
            or (threads[0][0]-core[-1][0])*base > .045 or (release-threads[-1][0])*base > .045
            or core[0][0] >= threads[0][0] or core[-1][0] >= release or core[-1][2]-core[0][2] < .09
            or abs(core[0][1]-rails[0][1]) > .23 or abs(core[-1][1]-threads[0][1]) > .23
            or abs(threads[-1][1]-bx) > .19 or not .12 < threads[0][2]-core[-1][2] < .44
            or not .13 < by-threads[-1][2] < .42
            or any((b[0]-a[0])*base > .043 for seq in (core, threads) for a, b in zip(seq, seq[1:]))):
        return None
    pinch = [u for u, gain, _, _ in motion if core[0][0] <= u <= threads[0][0] and gain > .20]
    lift = [q for q in motion if threads[0][0] <= q[0] <= release and q[3] > 23 and q[2] < .80]
    recovery = [u for u, _, loss, move in motion if u > release and loss > .86 and move < 15]
    if (len(pinch) < 2 or len(lift) < 2 or len(recovery) < 3
            or not single_diagonal(series, rim, evidence, base)):
        return None
    return dict(evidence, method="settled", approach_id=seed["id"], rim_chain=roll,
                rail_pts=[u for u, _ in rails], core=core, threads=threads, pinch=pinch,
                fold=[[u, round(a, 3), round(b, 3), round(d, 2)] for u, a, b, d in lift],
                recovery=recovery[:3])


def _tighten(series, rim, base, t, spans, ref, plane, incoming, overlap, approach, leaving, motion, tracked, related):
    """Find a short contraction even when the bottom of the net never vanishes.

    The same native frames must show the arriving shadow, a hidden rear rail,
    both newly visible and disappearing strands, and a single detached ball.
    """
    x, y, w = rim
    # The release can rise through the bottom of the crop well before arrival.
    # No second body may remain underneath during the approach or after it.
    active = [u for u, parts in leaving if parts and (u-t)*base > -.48]
    if (not active or any(not parts for u, parts in leaving if active[0] < u < active[-1])
            or any(len(parts) > 1 for u, parts in leaving)):
        return None
    tail = _leaving([(u, parts) for u, parts in leaving if u >= active[0]], base)
    if not tail or max(abs(a) for _, a, *_ in tail) > .51:
        return None
    first = tail[0][0]
    candidates = [(rail, shadow) for rail in overlap for shadow in incoming
                  if 0 < (rail[0]-shadow[0])*base <= .085 and abs(rail[1]-shadow[1]) < .40
                  and .06 <= (first-rail[0])*base < .62]
    if not candidates:
        return None
    rail, shadow = max(candidates, key=lambda item: (item[0][0], item[1][0]))
    contact = rail[0]
    entry = [p for p in approach if 0 <= (contact-p[0])*base < .21]
    if entry and entry[-1][2]-min(q[2] for q in entry) < .20:
        roll = [q for q in approach if 0 <= (contact-q[0])*base <= .74]
        start = max((i for i, q in enumerate(roll) if q[2] <= -.36), default=None)
        if start is not None:
            entry = roll[start:]
    if (not -.27 < (contact-t)*base < .20 or len(entry) < 3 or (contact-entry[-1][0])*base > .095
            or abs(entry[-1][1]-rail[1]) > .37 or abs(entry[-1][1]) > .34 or entry[-1][2] < -.23
            or entry[-1][2]-min(p[2] for p in entry) < .20
            or any(abs(a) > .85 for _, a, _ in entry)
            or any(not 0 < (v-u)*base < .043 or abs(c-a) > .24 or not -.08 < d-b < .35
                   for (u, a, b), (v, c, d) in zip(entry, entry[1:]))
            or any(u > contact and b < -.18 for u, _, b in approach)):
        return None
    bias = (plane.lip-y)/w
    locations = {u: (a, b+bias) for u, a, b, *_ in tail}
    if any(u in locations and hypot(locations[u][0]-a, locations[u][1]-b) > .21
           for u, a, b, *_ in tracked["path"]):
        return None
    dx, dy = plane.horizontal, (plane.rows-plane.lip)/w
    mesh = (abs(dx) < .30) & (dy > .40) & (dy < .88)
    lit = _white(ref)
    pull, change, settled = [], [], []
    for u, gain, loss, delta in motion:
        if contact <= u and (u-first)*base <= .15:
            if loss < .68 and delta >= 25:
                pull.append([u, round(gain, 3), round(loss, 3), round(delta, 2)])
            image = series[u].astype(np.float32)
            bright = _white(image)
            moving = (np.abs(image-ref).mean(2) > 20) & mesh
            on, off = int((moving & bright & ~lit).sum()), int((moving & lit & ~bright).sum())
            if on > .011*w*w and off > .016*w*w:
                change.append([u, on, off])
        if u > tail[-1][0] and loss > .67 and delta < 28:
            settled.append(u)
    brief = not pull and len(change) >= 7
    if brief:
        ticks = {z[0] for z in change}
        pull = [[u, round(gain, 3), round(loss, 3), round(d, 2)] for u, gain, loss, d in motion
                if u in ticks and d > 18 and loss < .92]
    trail = [(u, a) for u, a, _ in overlap if change and contact <= u < change[0][0]]
    if (len(change) < 4 or len(pull) < 4 or len(settled) < 3
            or max(q[3] for q in pull) < (26 if brief else 36) or (first-pull[0][0])*base < -.04
            or (first-pull[-1][0])*base > .14 or (change[-1][0]-change[0][0])*base < .06
            or ((change[0][0]-contact)*base > .16 and (
                len(trail) < 4 or (change[0][0]-trail[-1][0])*base > .085
                or any((v-u)*base > .043 or abs(a-b) > .16 for (u, a), (v, b) in zip(trail, trail[1:]))))
            or (first-change[-1][0])*base > .14
            or any((v[0]-u[0])*base > .095 for u, v in zip(pull, pull[1:]))):
        return None
    evidence = dict(method="tighten", background=spans, lip=plane.lip, above=approach,
                    shade=[shadow[0], round(shadow[1], 4), int(shadow[2])], iron=[contact, rail[2]],
                    approach_pts=[p[0] for p in entry], exit=tail, fold=pull, threads=change,
                    recovery=settled[:3])
    observed = [(u, a, b) for u, a, b, *_ in tracked["path"] if contact <= u < first]
    for q in related:
        # Only a veto. The fragment is not an independent vote for the shot.
        for seed in q["seeds"]:
            if seed["channel"] == "ball":
                observed.extend((u, a, b) for u, a, b, *_ in seed["evidence"] if contact <= u < first)
    if not single_diagonal(series, rim, evidence, base, inside=observed):
        return None
    from .net_glass import _distinct_exposures, _fixed_flanks

    frames = [[u, *locations.get(u, (0., .44))] for u, *_ in change]
    flanks = _fixed_flanks(series, ref, dx, dy, w, frames, frames)
    if (not flanks or not _distinct_exposures(series, rim, entry[0][0], settled[2])):
        return None
    evidence["flanks"] = flanks
    return evidence
