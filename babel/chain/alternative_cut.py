"""Offer at most one alternative without replacing the deployed first choice."""
from dataclasses import dataclass

from .confirmation import separate
from .context_audit import features, references
from .cut import refine_cuts
from .lexical_cut import Counts, adjustment, learn_positions

THRESHOLDS = {"main": .005, "strict": .030}


@dataclass(frozen=True)
class Witness:
    positions: Counts
    left: set
    right: set


def witness(primary, secondary, third, *, shuffle_seed=None):
    """Exclude overlaps before deduplication or randomization, including ambiguous A/B rows."""
    rows = separate(primary + secondary, third)
    pairs = references(rows)
    return Witness(learn_positions(rows, shuffle_seed=shuffle_seed),
                   {x for x, _ in pairs}, {y for _, y in pairs})


def assess(left, right, check, old, new, source):
    if old == new:
        return {"status": "same"}
    if not source.positions.lines:
        return {"status": "empty"}
    i = check["position"]
    x = list(map(features, left[i:i+2]))
    y = features(right[i]) + features(right[i+1])
    # A copied line could disclose the correct split even if the observed pair was damaged.
    if any(row in source.left for row in x) or any(
        y[:k] in source.right or y[k:] in source.right for k in (old, new, check["observed"])
    ):
        return {"status": "overlap"}
    a, first = adjustment(source.positions, y, old, "joint")
    b, other = adjustment(source.positions, y, new, "joint")
    return {"status": "compared", "delta": round(b-a, 6), "first": first, "other": other}


def shortlist(old, new, trace, threshold):
    if trace["status"] == "compared" and trace["delta"] >= threshold and old != new:
        return [old, new]
    return [old]


def proposals(left, right, primary, secondary, check, positions):
    if not check or not check["supported"]:
        return {}
    models = dict.fromkeys(("pair", "joint"), positions)
    return refine_cuts(left, right, primary, secondary, check, style={}, modes=tuple(models), lexical_models=models)


def alternatives(left, right, primary, secondary, check, *, positions, source, control=None):
    reviews = proposals(left, right, primary, secondary, check, positions)
    if not reviews:
        return {}
    old, new = reviews["pair"]["cut"], reviews["joint"]["cut"]
    reviews["witness"] = assess(left, right, check, old, new, source)
    if control is not None:
        reviews["shuffled"] = assess(left, right, check, old, new, control)
    return reviews
