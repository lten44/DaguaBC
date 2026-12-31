"""Check which edge of a hoop hides the ball directly in two source backgrounds.

A cut-off detection may move vertically when a rim hides the ball. It must not
move the measured lip, the overlapping columns, or the leading foreground edge.
"""
from __future__ import annotations

from itertools import combinations
from math import hypot
from typing import NamedTuple

import cv2
import numpy as np


def _color(image):
    return cv2.split(image.astype(np.float32))


def _edge(green, red_blue, step):
    return (green-np.roll(green, -step, axis=0))*(np.roll(red_blue, -step, axis=0) > 15)


def _ridge(plane, k, axis):
    return plane-np.maximum(np.roll(plane, k, axis), np.roll(plane, -k, axis))


class Plane(NamedTuple):
    blue: np.ndarray
    green: np.ndarray
    red: np.ndarray
    rows: np.ndarray
    cols: np.ndarray
    horizontal: np.ndarray
    step: int
    lip: int
    edge: np.ndarray


def projection(reference, center, rim) -> Plane | None:
    """Locate a contrasting front rail without consulting a detection."""
    x, y = center
    b0, g0, r0 = _color(reference)
    yy, xx = np.indices(g0.shape)
    dx, dy = (xx-x)/rim, (yy-y)/rim
    step = max(2, round(.04*rim))
    search = (abs(dx) < .29) & (dy < -.06) & (dy > -.36)
    edge = _edge(g0, r0-b0, step)*search*(np.roll(r0-b0, step, 0) < -20)
    row = np.mean(edge[:, abs(dx[0]) < .30], axis=1)
    lip = int(np.argmax(row))
    if row[lip] < 24:
        return None
    return Plane(b0, g0, r0, yy, xx, dx, step, lip, edge[lip])


def _columns(image, reference, plane, center, rim):
    """Require both occlusion orders in the same contiguous part of the rail."""
    x, _ = center
    b0, g0, r0, yy, xx, dx, step, lip, baseline = plane
    b, g, r = _color(image)
    top = (_edge(g, r-b, step)[lip] > 16) & (baseline > 16)
    reach = round(.08*rim)
    diff = cv2.absdiff(image, reference).max(axis=2)
    if reach < 3 or lip < reach or lip+2*reach > len(diff) or 2*reach <= step+1:
        return None
    above = diff[lip-reach:lip-2].mean(axis=0)
    below = diff[lip+step+1:lip+2*reach].mean(axis=0)
    k = round(.055*rim)
    shadow = _ridge(-g0, k, 0)
    back = ((yy-lip >= .08*rim) & (yy-lip < .19*rim) & (abs(dx) < .33) &
            (r0-b0 > 38) & (r0-g0 > 31) & (shadow > 10))
    hidden = (_ridge(-g, k, 0) < .43*shadow) & (r-b < .65*(r0-b0)) & (diff >= 25)
    xs = np.flatnonzero(top & (back & hidden).any(axis=0) & (above > 35) & (below > 30))
    if (len(xs) < max(2, .18*rim) or np.ptp(xs) < .22*rim or np.ptp(xs) > .56*rim or
            np.max(np.diff(xs)) > .14*rim or abs(xs.mean()-x) > .19*rim):
        return None
    mid = abs(xx[0]-xs.mean()) < .155*rim
    rear = back & mid
    flank = (abs(xx-xs.mean()) > .33*rim) & (abs(dx) < .48) & (yy >= lip-1) & (yy <= lip+.21*rim)
    if (np.mean(top[mid]) < .78 or rear.sum() < .005*rim*rim or
            np.mean(hidden[rear]) < .80 or not flank.any() or np.mean(diff[flank] > 22) > .25):
        return None
    return dict(front=lip, columns=xs.tolist(), rear=int(rear.sum()), hidden=int(np.sum(rear & hidden)),
                flank=round(float(np.mean(diff[flank] > 22)), 4))


def overlap(series, refs, center, rim):
    """Find the only uninterrupted overlap, without picking a convenient time."""
    planes = [projection(ref, center, rim) for ref in refs]
    if len(planes) != 2 or not all(planes) or abs(planes[0].lip-planes[1].lip) > 1:
        return None
    found = {}
    ended = False
    for pts, image in series.items():
        pair = [_columns(image, ref, plane, center, rim) for ref, plane in zip(refs, planes)]
        if not all(pair):
            ended |= bool(found)
            continue
        a, b = (set(p["columns"]) for p in pair)
        if ended or len(a & b) < .15*rim:
            return None
        found[pts] = pair
    return found if 2 <= len(found) <= 4 else None


def _competing_component(energy, dx, loc, rim, lip):
    """Reject a separate compact foreground body, not every displaced net strand.

    A strong, substantially filled patch has to be wide and tall enough for a
    second partially exposed ball. Require horizontal separation from the
    measured leading track; the same ball may be split above/below the lip.
    This is an ambiguity veto, never a positive ball detection.
    """
    n, _, stats, centers = cv2.connectedComponentsWithStats(
        (energy >= .65).astype(np.uint8), connectivity=8)
    compact = []
    for (left, top, wide, tall, area), (cx, _) in zip(stats[1:n], centers[1:n]):
        if (area < .03*rim**2 or min(wide, tall) < .16*rim or
                max(wide, tall) > .82*rim or min(wide, tall) < .55*max(wide, tall) or
                area < .50*wide*tall):
            continue
        mid = float(np.interp(cx, np.arange(len(dx)), dx))
        a, b = dx[left], dx[left+wide-1]
        # A separate body outside the leading track's central support is
        # contradictory even if its lower edge is higher than the leading one.
        # Leave split same-column foreground and thin or diffuse mesh changes
        # to the existing strand and outlet checks.
        if abs(mid-loc) > .30 and (a-loc > .25 or loc-b > .25):
            return True
        if min(wide, tall) >= .24*rim:
            compact.append((int(top), int(top+tall), int(left), int(left+wide)))
    # Two separately resolved, ball-sized bodies can share a horizontal
    # projection. A narrow slit in a single disk is not such evidence. Demand
    # a visible inter-body gap below the rear rail and a combined height
    # longer than a single exposed disk (including a motion margin).
    for one, two in combinations(sorted(compact), 2):
        top, bottom, x0, x1 = one
        other_top, other_bottom, x2, x3 = two
        if (bottom < lip+round(.19*rim) or other_top-bottom < max(2, round(.03*rim)) or
                other_bottom-top <= .75*rim):
            continue
        gap = energy[bottom:other_top, min(x0, x2):max(x1, x3)]
        if gap.size and gap.mean() < .28:
            return True
    return False


def _leading(image, refs, center, rim, lip):
    """Lowest band of change across the whole mesh, including flank controls."""
    x, _ = center
    left, right = int(x-1.5*rim), int(x+1.5*rim)
    low, high = lip-round(.42*rim), lip+round(1.9*rim)
    if min(left, low) < 0 or right > image.shape[1] or high > image.shape[0]:
        return None
    dx = (np.arange(left, right)-x)/rim
    inside = abs(dx) < .65
    area = image[low:high, left:right]
    change = np.minimum(*[cv2.absdiff(area, ref[low:high, left:right]).max(axis=2) for ref in refs])
    energy = np.clip((change.astype(np.float32)-10)/36, 0, 1)
    field = cv2.blur(energy, (1, max(3, round(.085*rim))))
    above = energy[lip-low-round(.34*rim):lip-low-round(.08*rim), inside].sum(axis=1)/rim
    mass = field[:, inside].sum(axis=1)/rim
    flanks = field[:, ~inside].sum(axis=1)/rim
    active = np.flatnonzero(mass > .145)
    if not len(active) or mass.max() > .90 or flanks.max() > .08:
        return None
    edge = active[-1]
    strip = field[max(0, edge-round(.13*rim)):edge+1][:, inside].mean(axis=0)
    if strip.sum() < .11*rim:
        return None
    loc = np.sum(strip*dx[inside])/strip.sum()
    spread = np.sqrt(np.sum(strip*(dx[inside]-loc)**2)/strip.sum())
    other = strip[abs(dx[inside]-loc) > .32].sum()/rim
    if abs(loc) > .32 or spread > .23 or other > .09 or _competing_component(energy, dx, loc, rim, lip-low):
        return None
    return float(loc), float((edge+low-lip)/rim), float(flanks.max()), float(above.max())


def _incoming(stamps, grids, rim_x, rim):
    """Observe three exposed frames in every crop before any edge covers the ball."""
    route = []
    for stamp in stamps:
        group = [[p for p in grid.get(stamp, ()) if p.conf >= .16 and
                  abs(p.x) < 1.46 and -1.5 < p.y < 1.9] for grid in grids]
        if len(group) != 3 or any(len(row) != 1 for row in group):
            return None
        points = [row[0] for row in group]
        if any(p.pts != stamp or p.conf < .30 or abs(p.x) > .43 or not .36 <= p.d <= .68 for p in points):
            return None
        if any(hypot(a.x-b.x, a.y-b.y) > .12*min(a.d, b.d) or max(a.d, b.d) > 1.25*min(a.d, b.d)
               for a, b in combinations(points, 2)):
            return None
        if route and any(not .065 <= b.y-a.y <= .27 or abs(b.x-a.x) > .14 or
                         max(a.d, b.d) > 1.25*min(a.d, b.d) for a, b in zip(route[-1], points)):
            return None
        route.append(points)
    # A smooth perspective change can alter the apparent diameter, but a
    # transient spike shared by all crops is still one unexplained detection.
    # Use the actual PTS fraction rather than assuming evenly spaced frames.
    # The floor allows two source pixels of quantization in the rim crop.
    for a, b, c in zip(*route):
        expected = a.d+(c.d-a.d)*(b.pts-a.pts)/(c.pts-a.pts)
        if abs(b.d-expected) > max(2/rim, .18*expected):
            return None
    if any(abs(p.x-rim_x) > .15 or not -.62 <= p.y < -.21 for p in route[-1]):
        return None
    return [[p.compact() for p in row] for row in route]


def descent(series, refs, center, rim, tr, base, grids):
    """Check entry and the movement beneath it. Does not prove an exit."""
    t, z = tr.contact.pts, tr.exit[0].pts
    section = {q: im for q, im in series.items() if (q-t)*base*1000 >= -90 and (q-z)*base*1000 <= 65}
    stamps = list(section)
    if (t not in section or z not in section or t >= z or len(grids) != 3 or
            any(not 15 <= (b-a)*base*1000 <= 26 for a, b in zip(stamps, stamps[1:]))):
        return None
    layers = overlap(section, refs, center, rim)
    if not layers:
        return None
    first = next(iter(layers))
    j = stamps.index(first)
    if first != t or j < 3 or len(stamps)-stamps.index(z) < 4:
        return None
    columns = layers[first][0]["columns"]
    px = (float(np.mean(columns))-center[0])/rim
    incoming = _incoming(stamps[j-3:j], grids, px, rim)
    if not incoming:
        return None
    lip = layers[first][0]["front"]
    trace = []
    last = None
    x, y = center
    crop = np.s_[round(y-.39*rim):round(y+1.51*rim), round(x-.6*rim):round(x+.6*rim)]
    for stamp in stamps[j-1:stamps.index(z)+4]:
        image = section[stamp]
        point = _leading(image, refs, center, rim, lip)
        if point is None:
            return None
        u, h, flank, above = point
        # Once the crown disappears, an object returning over the lip (or a
        # second entry) contradicts a single uninterrupted passage.
        if ((stamp <= first and not .23 <= above <= .78) or
                (stamp > next(reversed(layers)) and above > .12)):
            return None
        if last is not None:
            if (abs(u-trace[-1][1]) > .16 or not -.05 <= h-trace[-1][2] <= .36 or
                    cv2.absdiff(last, image[crop]).max(axis=2).mean() < 1.):
                return None
        if stamp == first and abs(u-px) > .12:
            return None
        if stamp >= z and abs(u-tr.exit[0].x) > .20:
            return None
        trace.append([stamp, u, h, flank, above])
        last = image[crop]
    if (trace[0][2] > .35 or trace[-1][2] < 1.2 or trace[-1][2]-trace[0][2] < .85 or
            any(not any(a <= pt[2] < b for pt in trace)
                for a, b in ((.35, .65), (.65, .99), (.99, 1.2)))):
        return None
    return dict(layers=[[q, *pair] for q, pair in layers.items()], entry=incoming,
                leading=[[q, *(round(m, 4) for m in values)] for q, *values in trace])
