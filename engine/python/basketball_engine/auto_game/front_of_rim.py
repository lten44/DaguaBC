"""Counterevidence for a projected drop in front of a stationary basket.

Measure two distinct rail cuts or an independently verified sweep over
the rail and two separate regions of the net.
Neither a quiet net nor the absence of a positive witness is a negative label.
"""
from __future__ import annotations

from math import hypot, sqrt
from statistics import median

import cv2
import numpy as np

from .events import Ball
from .time_guard import measure
from .vision import is_repeat


def _corr(a, b) -> float:
    a, b = a-a.mean(), b-b.mean()
    return float(np.sum(a*b)/max(1., sqrt(float(np.sum(a*a)*np.sum(b*b)))))


def _ridge(g, step):
    return np.minimum(np.roll(g, step, axis=0), np.roll(g, -step, axis=0))-g


def _front(image, x, y, w, step):
    # Camera below the basket. The nearer rail projects above the far rail.
    # Require a clear horizontal trough, not a row estimated from a ball box.
    b, g, r = cv2.split(image)
    segment = abs(np.arange(g.shape[1])-x) < .38*w
    ridge = _ridge(g, step)[:, segment]
    strength = np.clip(ridge, 0., 75.).mean(axis=1)
    for j in range(round(y-.25*w), round(y-.04*w)):
        if (strength[j] >= 26 and strength[j] == max(strength[j-1:j+2])
                and np.mean((ridge[j] > 25) & ((r[j]-b[j])[segment] > 20)) >= .36):
            return j
    return None


def _unchanged(ref, late, left, right, strip, mesh):
    if (np.mean(abs((ref-late)[strip])) > 15 or np.mean(abs((ref-late)[mesh])) > 10
            or ref[mesh].std() < 8):
        return False
    for region in (left, right):
        if ref[region].std() < 12 or _corr(ref[region], late[region]) < .98:
            return False
    return True


def _cut(im, bg, line, step, cols):
    # A rim crossing the surface of a ball retains a narrow light/dark edge.
    # Erasure must look like the interior of the ball, not just a colour change.
    def profile(image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        stripe = gray[line-1-step:line+3+step, cols]
        mid = stripe[step:-step]
        curvature = abs(mid-(stripe[:-2*step]+stripe[2*step:])*.5)
        return (float(np.median(curvature.max(axis=0))),
                float(np.median(abs(np.diff(mid, axis=0)).max(axis=0))),
                float(np.median(np.ptp(stripe, axis=0))))

    ref, _, _ = profile(bg)
    edge, slope, span = profile(im)
    if ref < 32 or edge > min(10., .25*ref) or slope > 6 or span > 32:
        return None
    return round(ref, 2), round(edge, 2)


def _intersections(im, bg, refs, lip, step, rim, ball):
    x, y, w = rim
    u, v, r = ball
    if abs(v-lip) > .8*r or abs(u-x) > .38*w:
        return None
    chord = sqrt(r*r-(v-lip)**2)
    yy, xx = np.ogrid[:im.shape[0], :im.shape[1]]
    ax = xx[0]
    inside = (abs(ax-u) <= .73*chord) & (abs(ax-x) < .43*w)
    if np.sum(inside) < max(6, r):
        return None
    cut = _cut(im, bg, lip, step, inside)
    if not cut:
        return None
    distance = np.hypot(xx-u, yy-v)
    delta = abs(im-bg).mean(axis=2)
    flanks = []
    for sign in (-1, 1):
        # Both ends of the interrupted rail must still be visible outside
        # the ball, and the break must follow its two projected arcs.
        side = (sign*(ax-u) > chord+.02*w) & (abs(ax-x) < .56*w)
        if side.sum() < 3:
            return None
        band = np.s_[lip-step-1:lip+step+2, side]
        patch = im[band]
        similarity = max(_corr(patch, ref[band]) for ref in refs)
        if similarity < .93 or patch.std() < 9:
            return None
        zone = (abs(yy-lip) < .36*r) & (sign*(xx-u) > .38*r)
        inner = zone & (distance >= .55*r) & (distance <= .89*r)
        outer = zone & (distance >= 1.25*r) & (distance <= 1.55*r)
        if min(inner.sum(), outer.sum()) < 8:
            return None
        a, b = float(delta[inner].mean()), float(delta[outer].mean())
        if a < 14 or a < b*1.65+3:
            return None
        flanks.append([round(similarity, 3), round(a, 1), round(b, 1)])
    return dict(rail=list(cut), sides=flanks)


def _quiet(images, rims, path, late, mesh, t, base):
    """Reject even a brief net displacement while the ball is leaving.

    Ignore the ball and its uncertain boundary. Insufficient visible net
    is inconclusive. A median late reference alone could miss a fast reset.
    """
    yy, xx = np.ogrid[:mesh.shape[0], :mesh.shape[1]]
    for tick, image in images.items():
        if not 0 <= (tick-t)*base < .21:
            continue
        visible = mesh
        if tick in path:
            p = path[tick]
            x, y, w = rims[tick]
            distance = np.hypot(xx-x-p.x*w, yy-y-p.y*w)
            visible = mesh & (distance > (.60*p.d+.035)*w)
        if visible.sum() < .20*mesh.sum():
            return False
        delta = abs(image[visible]-late[visible]).mean(axis=1)
        if delta.mean() > 12 or (delta > 25).mean() > .12:
            return False
    return True


def _fast_track(event, images, views, base):
    """Short projected crossings where the front rail fits in only one exposure.

    Use seven actual detections and keep the middle observation out of the
    independent prediction of its centre. A second ball or missing view ends
    this test. This can only withdraw a proposal, never certify a miss.
    """
    stamps = list(images)
    t = event["pts"]
    if t not in images:
        return None
    j = stamps.index(t)
    if any(not .023 <= (q-p)*base <= .044 for p, q in zip(stamps, stamps[1:])):
        return None
    if j < 3 or j+3 >= len(stamps):
        return None
    window = stamps[j-3:j+4]
    path = {p[0]: Ball(*p) for p in event["path"]}
    if len(path) != len(event["path"]) or not all(q in path for q in window):
        return None
    line = [path[q] for q in window]
    prev, at, after = line[2:5]
    width = median(p.d for p in line)
    if (not .38 < width < .70 or not prev.y < 0 <= at.y or line[-1].y < 1.1
            or (after.y-prev.y) <= 1.2*width or abs(after.x-prev.x) <= .4*width
            or prev.x*line[-1].x >= 0 or not views):
        return None
    if any(p.conf < (.18 if p is at else .50) or abs(p.d-width) > .15*width for p in line):
        return None
    rates = []
    for p, q in zip(line, line[1:]):
        dt = float((q.pts-p.pts)*base)
        if is_repeat(images[p.pts], images[q.pts]):
            return None
        rates.append(((q.x-p.x)/dt, (q.y-p.y)/dt))
    vx, vy = (median(a) for a in zip(*rates))
    if not 6 < vy < 20 or any(dx*vx <= 0 or hypot(dx-vx, dy-vy) > .22*vy for dx, dy in rates):
        return None
    k = (t-prev.pts)/(after.pts-prev.pts)
    error = hypot(at.x-prev.x-k*(after.x-prev.x), at.y-prev.y-k*(after.y-prev.y))/width
    if error > .10:
        return None
    for rows in views:
        if [tick for tick, _ in rows] != stamps:
            return None
        for tick, balls in rows:
            if abs(tick-t)*base > .23:
                continue
            nearby = [p for p in balls if abs(p.x)-p.d/2 < 1.5 and -2 < p.y < 2.2]
            if len(nearby) > 1 or (tick in window and not nearby):
                return None
            point = path.get(tick)
            if any(p.pts != tick or not point or hypot(p.x-point.x, p.y-point.y) > .13
                   or abs(p.d-point.d) > .14 for p in nearby):
                return None
    return line[2:5], round(error, 4)


def _strands(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return np.maximum(abs(np.roll(gray, -2, axis=1)-gray), abs(np.roll(gray, 2, axis=1)-gray))


def _contour(im, bg, surface, u, v, radius):
    """Check a disk boundary independently of a weak box near the net."""
    theta = np.arange(16)*np.pi/8

    def sample(factor):
        x = np.rint(u+factor*radius*np.cos(theta)).astype(int)
        y = np.rint(v+factor*radius*np.sin(theta)).astype(int)
        ok = (x >= 0) & (x < im.shape[1]) & (y >= 0) & (y < im.shape[0])
        points = np.where(ok, y, 0), np.where(ok, x, 0)
        return ok, im[points], abs(im[points]-bg[points]).mean(1)

    inside, colors, change = sample(.63)
    outside, _, remainder = sample(1.38)
    support = (inside & outside & (abs(colors-surface).mean(1) < 22)
               & (change > 16) & (remainder < 14))
    return int(support.sum()) if support.reshape(4, 4).any(axis=1).sum() >= 3 else 0


def _swept(event, images, rims, refs, bg, step, grid, lip, sides, fast):
    """The disk erases an iron edge and then separately covers two heights of net.

    Require an exposed shoulder on both sides, a coherent disk in the source
    pixels and a restored template. The missing strand must remain missing
    inside the eroded disk, away from the uncertain contour.
    """
    x, y, w = grid
    yy, xx = np.ogrid[:bg.shape[0], :bg.shape[1]]
    points, error = fast
    strands = np.minimum(*map(_strands, refs))
    surfaces, evidence, contours = [], [], []
    for index, p in enumerate(points):
        a, b, d = rims[p.pts]
        if hypot(a-x, b-y) > .05*w or abs(d-w) > .06*w:
            return None
        u, v, radius = a+p.x*d, b+p.y*d, p.d*d*.5
        dist = np.hypot(xx-u, yy-v)
        im = images[p.pts].astype(np.float32)
        for side in sides:
            visible = side & (dist > 1.35*radius)
            if visible.sum() < .55*side.sum() or _corr(im[visible], bg[visible]) < .96:
                return None
        inside = dist < min(.75*radius, radius-3)
        surface = np.median(im[inside], axis=0)
        blue, green, red = surface
        if (red-blue < 30 or red-green < 15 or
                np.median(np.abs(im[inside]-surface)) > 14):
            return None
        support = _contour(im, bg, surface, u, v, radius)
        if support < 6:
            return None
        contours.append(support)
        surfaces.append(surface)
        if not index:
            if abs(v-lip) > .72*radius or abs(u-x) >= .42*w:
                return None
            cols = (dist[lip] < radius-2) & (abs(xx[0]-u) < .60*radius) & (abs(xx[0]-x) < .45*w)
            if cols.sum() < max(7, .60*radius):
                return None
            cut = _cut(im, bg, lip, step, cols)
            if not cut or np.median(abs(im[lip, cols]-surface)) > 24:
                return None
            # The unoccluded continuation and the earlier/later iron must agree.
            rail = (abs(yy-lip) <= step) & (abs(xx-x) < .43*w) & (dist > 1.32*radius)
            if rail.sum() < .2*w*step or any(_corr(im[rail], ref[rail]) < .94 for ref in refs):
                return None
            continue
        low, high = (.08, .40) if index == 1 else (.40, .74)
        zone = (abs(xx-x) < .32*w) & (yy > y+low*w) & (yy < y+high*w)
        mask = inside & zone & (strands > 25)
        if (mask.sum() < max(12, radius) or np.count_nonzero(mask.any(axis=1)) < .32*radius
                or np.count_nonzero(mask.any(axis=0)) < .25*radius):
            return None
        contrast = float(np.median(strands[mask]))
        seen = float(np.median(_strands(im)[mask]))
        if (seen > min(10., .32*contrast) or np.median(abs(im[mask]-surface)) > 15
                or any(np.median(abs(im[mask]-ref[mask])) < 18 for ref in refs)):
            return None
        evidence.append(dict(pts=p.pts, samples=int(mask.sum()), empty=round(contrast, 2),
                             observed=round(seen, 2)))
    if np.max(np.ptp(np.array(surfaces), axis=0)) > 30:
        return None
    return dict(method="swept_foreground", first=points[0].pts, second=points[1].pts,
                rail=list(cut), strands=evidence, contour_support=contours,
                prediction_error=error, old_reason=event["reason"])


def _offset_drop(event, images, rims, refs, bg, step, grid, lip, sides, base):
    """A side-on drop can leave too little visible rail on the far side.

    Require *both* earlier iron erasures and subsequent net erasures at
    separate times and heights. The same sweep test measures each cut.
    The caller has checked the actual cadence, all views and the quiet net.
    """
    path = {p[0]: Ball(*p) for p in event["path"]}
    t = event["pts"]
    frames = [q for q in images if -.11 <= (q-t)*base <= .17]
    if len(path) != len(event["path"]) or len(frames) < 7:
        return None
    line = [path[q] for q in frames]
    width = median(p.d for p in line)
    at = path[t]
    if (not .38 < width < .70 or abs(at.x) < .30*width
            or any(p.conf < .5 or abs(p.d-width) > .13*width for p in line)
            or any(is_repeat(images[i], images[j]) for i, j in zip(frames, frames[1:]))):
        return None
    # Pick exposures from the trajectory before testing the pixels. Do not
    # search through extra frames for an accidental match to a net strand.
    before = [p for p in line if p.pts < t]
    after = [p for p in line if p.pts > t]
    if len(before) < 2 or len(after) < 2:
        return None
    first, second = before[-2:]
    upper, lower = after[:2]
    if (not first.y < second.y < 0 <= at.y or
            not .13*width < second.y-first.y < .72*width or
            not .08 < upper.y < .40 or not .30 < lower.y < .74 or
            lower.y-upper.y < .25*width or
            any(p.x*at.x <= 0 or abs(p.x-at.x) > .24*width for p in (first, second, upper, lower))):
        return None
    weight = (at.pts-second.pts)/(upper.pts-second.pts)
    error = hypot(at.x-second.x-weight*(upper.x-second.x),
                  at.y-second.y-weight*(upper.y-second.y))/width
    if error > .10:
        return None
    proofs = []
    for point in (first, second):
        proof = _swept(event, images, rims, refs, bg, step, grid, lip, sides,
                       ([point, upper, lower], round(error, 4)))
        if not proof:
            return None
        proofs.append(proof)
    a, b = proofs
    return dict(method="offset_drop", first=first.pts, second=second.pts, rails=[a["rail"], b["rail"]],
                strands=a["strands"], contour_support=[a["contour_support"][0], *b["contour_support"]],
                prediction_error=a["prediction_error"], old_reason=event["reason"])


def _witness(event, images, rims, base, *, fast=None, offset=False):
    t = event["pts"]
    if t not in images:
        return None
    x, y, w = rims[t]
    h, width = images[t].shape[:2]
    if (not 40 <= w <= 120 or min(x, width-x) < 1.3*w
            or min(y, h-y) < .78*w):
        return None
    early = [im for q, im in images.items() if -.39 <= (q-t)*base <= -.16]
    late = [im for q, im in images.items() if .21 <= (q-t)*base <= .375]
    if min(len(early), len(late)) < 3:
        return None
    refs = [np.median(seq, axis=0).astype(np.float32) for seq in (early, late)]
    bg = (refs[0]+refs[1])*.5
    step = round(.052*w)
    lip = _front(bg, x, y, w, step)
    if lip is None or any((j := _front(ref, x, y, w, step)) is None or abs(j-lip) > 1
                          for ref in refs):
        return None
    yy, xx = np.ogrid[:h, :width]
    strip = (abs(yy-lip) < step*1.5) & (abs(xx-x) < .43*w)
    mesh = (abs(xx-x) < .28*w) & (yy > y+.22*w) & (yy < y+.73*w)
    sides = [(sign*(xx-x) > .60*w) & (sign*(xx-x) < 1.26*w) & (abs(yy-y) < .65*w)
             for sign in (-1, 1)]
    if not _unchanged(*refs, *sides, strip, mesh):
        return None
    if any(np.mean(abs(frame[mesh]-refs[1][mesh])) > 6 for frame in late):
        return None
    path = {p[0]: Ball(*p) for p in event["path"]}
    broad = (abs(xx-x) < .36*w) & (yy > y+.18*w) & (yy < y+.74*w)
    if not _quiet(images, rims, path, refs[1], broad, t, base):
        return None
    if fast:
        return _swept(event, images, rims, refs, bg, step, (x, y, w), lip, sides, fast)
    stamps = list(images)
    cuts = {}
    for row in event["path"]:
        p = Ball(*row)
        if p.pts not in images or not -.14 <= (p.pts-t)*base <= .06:
            continue
        if p.conf < .52 or not .38 <= p.d <= .74:
            continue
        a, b, size = rims[p.pts]
        if abs(size-w) > .08*w or hypot(a-x, b-y) > .07*w:
            return None
        ball = a+p.x*size, b+p.y*size, p.d*size/2
        im = images[p.pts].astype(np.float32)
        cut = _intersections(im, bg, refs, lip, step, (x, y, w), ball)
        if cut and all(_corr(im[side], bg[side]) > .98 for side in sides):
            cuts[p.pts] = (ball, cut)
    for i, j in zip(stamps, stamps[1:]):
        if i not in cuts or j not in cuts or not .012 <= (j-i)*base <= .052:
            continue
        (a, b, r), before = cuts[i]
        (c, d, s), after = cuts[j]
        if (not -.70*r < b-lip < .18*r or not .06*s < d-lip < .8*s
                or not .25*r < d-b < 1.3*r or abs(c-a) > .75*r or abs(s-r) > .18*r):
            continue
        difference = abs(images[i].astype(np.float32)-images[j])
        if difference[strip].mean() < 4:
            continue
        return dict(first=i, second=j, before=before, after=after,
                    lip_offset=round((lip-y)/w, 4), old_reason=event["reason"])
    if offset:
        return _offset_drop(event, images, rims, refs, bg, step, (x, y, w), lip, sides, base)
    return None


def _continuous(event, stamps, rows, base):
    """Require a measured primary drop. Preserve any other ball hypothesis."""
    tick = event["pts"]
    stamps = list(stamps)
    intervals = [float((b-a)*base) for a, b in zip(stamps, stamps[1:])]
    if (not intervals or min(intervals) < .012 or max(intervals) > .05
            or max(intervals) > 1.5*min(intervals)):
        return None
    samples = [t for t in stamps if -.11 <= (t-tick)*base <= .17]
    path = {p[0]: Ball(*p) for p in event["path"]}
    if (len(samples) < 7 or not all(t in path and path[t].conf >= .45
                                    and .30 <= path[t].d <= .80 for t in samples)):
        return None
    points = [path[t] for t in samples]
    crosses = any(p.y < 0 <= q.y and q.pts == tick for p, q in zip(points, points[1:]))
    if not crosses or points[0].y > -.27 or points[-1].y < .9:
        return None
    speeds = []
    for p, q in zip(points, points[1:]):
        dt = float((q.pts-p.pts)*base)
        if not .012 <= dt <= .05 or not .70 < q.d/p.d < 1.35:
            return None
        speed = (q.x-p.x)/dt, (q.y-p.y)/dt
        if not 1.5 <= speed[1] <= 15:
            return None
        if speeds and hypot(speed[0]-speeds[-1][0], speed[1]-speeds[-1][1]) > 3.6:
            return None
        speeds.append(speed)
    if not rows:
        return None
    rivals = []
    for index, view in enumerate(rows):
        if [t for t, _ in view] != stamps:
            return None
        for t, balls in view:
            if not -.14 <= (t-tick)*base <= .24:
                continue
            near = [p for p in balls if -1.6 < p.y < 1.85 and abs(p.x) < 1.5]
            if any(p.pts != t for p in near):
                return None
            q = path.get(t)
            match = [p for p in near if q and hypot(p.x-q.x, p.y-q.y) <= .20
                     and abs(p.d-q.d) <= .20]
            if not index and t in samples and len(match) != 1:
                return None
            if len(near) > 1 or (near and not match):
                rivals.append(dict(view=index, pts=t, balls=[p.compact() for p in near]))
    return rivals


def _plain(event):
    return (event["result"] == "likely" and event["reason"] == "observed_descent"
            and not event.get("passage") and not event.get("projection")
            and not event["conflicts"])


class RimWindow:
    """One fixed crop from the existing primary pass, never another decode."""

    def __init__(self):
        self.images: dict[int, np.ndarray] = {}
        self.rims: dict[int, tuple[float, float, float]] = {}
        self.bounds = None
        self.stop = False

    def observe(self, t, image, rim):
        if self.stop:
            return
        x, y, w = rim
        if self.bounds is None:
            # Include the two board controls, plus the template search margin.
            side = 1.52*w if min(x, image.shape[1]-x) >= 1.52*w else 1.44*w
            self.bounds = (round(x-side), round(y-.91*w), round(x+side), round(y+.91*w))
        a, b, c, d = self.bounds
        if (not 40 <= w <= 120 or min(a, b) < 0 or c > image.shape[1] or d > image.shape[0]
                or (c-a)*(d-b)*3*(len(self.images)+1) > 8*1024*1024):
            self.stop = True
            self.images.clear()
            self.rims.clear()
            return
        self.images[t] = image[b:d, a:c].copy()
        self.rims[t] = (x-a, y-b, w)

    def _board(self, tick, left, right, base):
        """Prove both sides stayed registered during one occluded refresh.

        This test only permits existing counterevidence to withdraw a call.
        It supplies neither a missing ball nor a new hoop observation.
        """
        stamps = list(self.images)
        if (self.stop or not left < tick < right or tick not in self.rims
                or left not in self.images or right not in self.images):
            return None
        steps = {r-l for l, r in zip(stamps, stamps[1:])}
        if len(steps) != 1 or not .023 <= next(iter(steps))*base <= .043:
            return None
        if (left-stamps[0])*base < .06 or (stamps[-1]-right)*base < .06:
            return None
        gray = [cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in self.images.values()]
        if any(np.array_equal(l, r) for l, r in zip(gray, gray[1:])):
            return None
        ref = np.median(gray, axis=0).astype(np.uint8)
        x, y, w = self.rims[tick]
        offset, width = round(.67*w), round(.59*w)
        top, end = round(y-.62*w), round(y+.62*w)
        minimum, error, peak = 1., 0., 0
        scores = np.zeros((len(stamps), 9, 9), np.float32)
        for start in (round(x)-offset-width, round(x)+offset):
            stop = start+width
            if min(start, top, ref.shape[0]-end, ref.shape[1]-stop) < 4:
                return None
            panel = ref[top:end, start:stop]
            if panel.std() < 16 or any(np.mean(abs(np.diff(panel.astype(float), axis=ax))) < 1.5
                                       for ax in (0, 1)):
                return None
            for frame, score in zip(gray, scores):
                roi = frame[top-4:end+4, start-4:stop+4]
                corr = cv2.matchTemplate(roi, panel, cv2.TM_CCOEFF_NORMED)
                u, v = cv2.minMaxLoc(corr)[3]
                peak = max(peak, abs(u-4), abs(v-4))
                minimum = min(minimum, float(corr[4, 4]))
                error = max(error, float(cv2.absdiff(roi[4:-4, 4:-4], panel).mean()))
                if peak > 1 or minimum < .97 or error > 5:
                    return None
                score += .5*corr
        # A featureless edge can match along its whole length. Demand
        # a unique joint alignment over all alternative two-pixel shifts.
        yy, xx = np.ogrid[-4:5, -4:5]
        other = scores[:, (abs(xx) >= 2) | (abs(yy) >= 2)].max(axis=1)
        margin = float(np.min(scores[:, 4, 4]-other))
        if margin < .006:
            return None
        return dict(first=stamps[0], last=stamps[-1], frames=len(stamps), max_shift=peak,
                    min_similarity=round(minimum, 4), max_error=round(error, 3), margin=round(margin, 4))

    def registered(self, game, hoop, start, end, tick, base):
        return measure(game, hoop, start, end, base,
                       gap_check=lambda left, right: self._board(tick, left, right, base))

    def inspect(self, event, primary, secondary, base):
        if self.stop or not _plain(event):
            return None
        views = [primary] if secondary is None else [primary, secondary]
        rivals = _continuous(event, self.images, views, base)
        proof = None if rivals is None else _witness(event, self.images, self.rims, base, offset=not rivals)
        if not proof and not rivals:
            fast = _fast_track(event, self.images, views, base)  # No interpolation or rescan.
            if fast:
                proof = _witness(event, self.images, self.rims, base, fast=fast)
        if proof and rivals:
            proof["rivals"] = rivals
        return proof


def apply(events, evidence, base):
    """Retain the original event and track. Positive passage evidence prevails."""
    for e in events:
        proof = evidence.get(e["id"])
        if not proof or not _plain(e):
            continue
        if any(other is not e and abs(other["pts"]-e["pts"])*base <= .38
               and (other["path"] or other.get("passage")) for other in events):
            continue
        # A second detection is not an empty basket, even at low confidence.
        # The primary evidence only justifies withdrawing the automatic call.
        reason = "competing_ball" if proof.get("rivals") else "front_of_rim"
        e.update(result="review", reason=reason, front_of_rim=proof)
