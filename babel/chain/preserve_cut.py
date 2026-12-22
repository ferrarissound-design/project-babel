"""Challenge a proposed repair with the observed split, never a new offset."""
from .alternative_cut import assess, proposals

THRESHOLDS = {"first": .080, "both": .050}


def compare_observed(left, right, check, pair, joint, source):
    # Each delta is observed minus proposed. A repeated candidate is one observation.
    observed = check["observed"]
    return {name: assess(left, right, check, cut, observed, source)
            for name, cut in (("pair", pair), ("joint", joint)) if name == "pair" or cut != pair}


def suspend(trace, mode):
    required = [trace["pair"]] if mode == "first" else trace.values()
    return all(item["status"] == "compared" and item["delta"] >= THRESHOLDS[mode] for item in required)


def review_observed(left, right, primary, secondary, check, *, positions, source, control=None):
    reviews = proposals(left, right, primary, secondary, check, positions)
    if not reviews:
        return {}
    pair, joint = reviews["pair"]["cut"], reviews["joint"]["cut"]
    reviews["witness"] = compare_observed(left, right, check, pair, joint, source)
    if control is not None:
        reviews["shuffled"] = compare_observed(left, right, check, pair, joint, control)
    return reviews
