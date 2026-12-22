"""Test a proposed move against lexical associations learned from separate documents."""
import random

from .alternative_cut import assess, proposals
from .confirmation import separate
from .context_audit import features, learn, lexical, references
from .preserve_cut import suspend

MARGIN = .100
MODES = ("joint", "rescue")


def associations(existing, fourth, *, control_seed=None):
    """Remove overlapping and ambiguous references before misaligning the control."""
    rows = separate(existing, fourth)
    unique = {tuple(map(features, pair)): pair for pair in rows}
    aligned = [unique[key] for key in references(rows)]
    real = learn(aligned)
    if control_seed is None:
        return real, None
    if len(aligned) < 2:
        raise ValueError("control requires two distinct pairs")
    step = random.Random(control_seed).randrange(1, len(aligned))
    rotated = [[a, aligned[(i+step) % len(aligned)][1]] for i, (a, _) in enumerate(aligned)]
    return real, learn(rotated)


def movement(left, right, position, cut, model, *, baseline=None, window=None):
    """Compare the changed span or the extended row’s last/first window words."""
    weights, (seen_left, seen_right) = model
    a, b = map(features, left[position:position+2])
    x, y = map(features, right[position:position+2])
    observed, joined = len(x) if baseline is None else baseline, x+y
    if not 0 < cut < len(joined) or not 0 < observed < len(joined) or cut == observed:
        raise ValueError("expected a distinct internal cut")
    parts = (x, y, joined[:observed], joined[observed:], joined[:cut], joined[cut:])
    if a in seen_left or b in seen_left or any(v in seen_right for v in parts):
        return {"status": "overlap"}
    if cut > observed:  # a longer first row takes words from the second row
        origin, destination = set(b), set(a)
    else:
        origin, destination = set(a), set(b)
    start, end = sorted((observed, cut))
    if window is not None:
        if window < 1:
            raise ValueError("expected a positive window")
        if cut > observed:
            start = max(0, cut-window)
        else:
            end = min(len(joined), cut+window)
    moved = sorted(set(joined[start:end]))
    before = lexical(sorted(origin-destination), moved, weights, False)
    after = lexical(sorted(destination-origin), moved, weights, False)
    delta = round(after-before, 6)
    status = "move" if delta >= MARGIN else "stay" if delta <= -MARGIN else "uncertain"
    return {"status": status, "count": end-start, "distinct": len(moved),
            "origin": round(before, 6), "destination": round(after, 6), "delta": delta}


def choose(cut, held, status, mode):
    """Return the same position or withhold it. No alternate offset is created."""
    if status == "move":
        return cut
    if status == "stay" and mode != "rescue":
        return None
    return None if held and mode != "alone" else cut


def review(left, right, primary, secondary, check, *, positions, source, models):
    old = proposals(left, right, primary, secondary, check, positions)
    if not old:
        return {}
    pair = old["pair"]
    cut = pair["cut"]
    trace = assess(left, right, check, cut, check["observed"], source)
    evidence = {"pair": pair, "position": trace}
    for name, model in zip(("real", "rotated"), models, strict=True):
        if model is not None:
            evidence[name] = movement(left, right, check["position"], cut, model)
    return evidence


def decisions(cuts):
    cut = cuts["pair"]["cut"]
    held = suspend({"pair": cuts["position"]}, "first")
    result = {"pair": cut, "first": None if held else cut}
    for name, prefix in (("real", ""), ("rotated", "rotate_")):
        if name in cuts:
            for mode in (*MODES, "alone"):
                result[prefix+mode] = choose(cut, held, cuts[name]["status"], mode)
    return result
