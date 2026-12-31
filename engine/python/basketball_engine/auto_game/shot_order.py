"""Session-local suggestions for a human comparison, never an identity edge."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .appearance import accent, same_accent
from .groups import Appearance


@dataclass(frozen=True)
class Observation:
    release: int
    frames: tuple
    style: Appearance | None
    span: tuple[int, int]
    contrast: np.ndarray | None


def _frames(shot):
    return tuple((item["pts"], tuple(item["box"])) for item in shot.get("appearance", ()))


def remember(shot, samples, track=None):
    """Use only the distinct, low-overlap clothing samples from localization."""
    if len(samples) < 3:
        return None
    style = Appearance.make(samples)
    contrast = accent(samples)
    if style is None and contrast is None:
        return None
    frames = _frames(shot)
    stamps = track if track is not None else [p[0] for p in frames]
    if not stamps or not frames:
        return None
    return Observation(shot["release"]["pts"], frames, style, (min(stamps), max(stamps)), contrast)


def _usable(event, obs):
    shot = event["shooter"]
    release = shot.get("release")
    owner = shot.get("ownership", {})
    if owner.get("hidden_owner") or owner.get("missing") or owner.get("split"):
        return False
    # A longer identity track can be unstable even with unambiguous release
    # observations. In that case allow only a flagged, manual comparison.
    if event["identity"]["reason"] == "track_disagreement" and (
            not release or len(owner.get("checked", ())) < 6
            or len(release.get("coupled", ())) < 3 or len(release.get("departed", ())) < 3
            or shot.get("diagnostics", {}).get("arrivals") != 1 or len(shot.get("path", ())) < 3):
        return False
    # A later localization veto or replacement must also remove the old look.
    return (obs and event["result"] == "likely" and not event["conflicts"]
            and not event.get("projection") and release and shot["reason"] == "suggested"
            and release["pts"] == obs.release and _frames(shot) == obs.frames
            and len(release.get("coupled", ())) >= 2 and len(release.get("departed", ())) >= 2
            and not shot.get("print_conflict") and not shot.get("entry_unverified")
            and event["identity"]["reason"] not in {
                "person_overlap", "ambiguous_identity", "similar_kit", "hoop_check", "unclear_kit"})


def neighbors(events, observations, base):
    """Keep only anonymous event IDs. No frames, descriptors, labels or transitive links."""
    usable = [e for e in events if _usable(e, observations.get(e["id"]))]
    ranked = {}
    colors = {}
    for a, b in combinations(usable, 2):
        if (a["epoch"] != b["epoch"] or a["shooter"].get("print_frames")
                or b["shooter"].get("print_frames")):
            continue
        u, v = observations[a["id"]], observations[b["id"]]
        if abs(u.release-v.release)*base < 1:
            continue
        # Co-visible tracks cannot be linked even when the short clean
        # clothing windows don't intersect.
        if max(u.span[0], v.span[0]) <= min(u.span[1], v.span[1]):
            continue
        ga, gb = a["identity"].get("group"), b["identity"].get("group")
        if ga and gb and ga != gb:
            continue
        # Same tolerance as the clothing consensus, for display only. The
        # automatic grouper has separate possession and competing-player tests.
        distance = u.style.dissimilarity(v.style) if u.style and v.style else float("inf")
        if distance <= .38:
            for src, other in ((a, b), (b, a)):
                ranked.setdefault(src["id"], []).append((distance, other["pts"], other["id"]))
        if same_accent(u.contrast, v.contrast) and all(
                p["shooter"].get("diagnostics", {}).get("arrivals") == 1
                and len(p["shooter"].get("path", ())) >= 3 for p in (a, b)):
            for src, other in ((a, b), (b, a)):
                colors.setdefault(src["id"], set()).add(other["id"])
    # The accent can add a comparison only to two existing, independently
    # grouped references. No chaining from an uncertain shot to other shots.
    for e in usable:
        if e["identity"].get("group"):
            continue
        candidates = [p for p in usable if p["id"] in colors.get(e["id"], ()) and p["identity"].get("group")]
        if len({p["identity"]["group"] for p in candidates}) != 1:
            continue
        anchors = [p for p in candidates if any(
            q["id"] in colors.get(p["id"], ()) for q in candidates)]
        if len(anchors) < 2:
            continue
        for peer in anchors:
            for src, other in ((e, peer), (peer, e)):
                items = ranked.setdefault(src["id"], [])
                if not any(uid == other["id"] for _, _, uid in items):
                    items.append((.39, other["pts"], other["id"]))
    return {key: [uid for _, _, uid in sorted(items)[:5]] for key, items in ranked.items()}
