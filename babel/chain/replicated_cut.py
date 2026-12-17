"""Test a fixed pair of cut proposals against endpoint counts from other books."""
from .context_audit import features
from .cut import refine_cuts

LIMITS = {"one": 1, "two": 2, "open": None}


def contrast(words, check, pair, joint, positions):
    """A rejected proposal falls back to the original cut and its own lexical gain."""
    def evidence(review):
        k = review["cut"]
        support = review["second_gain"] if k == review["candidate"] else check["second_gain"]
        return positions.evidence(words[k-1], words[k])["edge_bonus"], support

    old, before = evidence(pair)
    new, after = evidence(joint)
    return {"distance": abs(joint["cut"]-pair["cut"]), "prior_bonus": round(old, 6),
            "proposed_bonus": round(new, 6), "edge_delta": round(new-old, 6),
            "lexical_delta": round(after-before, 6)}


def decide(old, proposed, trace, limit, *, verify=True):
    reasons = []
    if trace["distance"] == 0:
        reasons.append("unchanged")
    else:
        if limit is not None and trace["distance"] > limit:
            reasons.append("distance")
        if verify and trace["edge_delta"] < .005:
            reasons.append("weak_replication")
        if verify and trace["lexical_delta"] < -.010:
            reasons.append("lexical_conflict")
    return {"candidate": proposed, "cut": old if reasons else proposed, "reasons": reasons}


def compare_cuts(left, right, primary, secondary, check, *, first, second, shuffled=None):
    if not check or not check["supported"]:
        return {}
    reviews = refine_cuts(left, right, primary, secondary, check, style={}, modes=("pair", "joint"),
                          lexical_models={"pair": first, "joint": first})
    i = check["position"]
    words = features(right[i]) + features(right[i+1])
    pair, joint = reviews["pair"], reviews["joint"]
    old, proposed = pair["cut"], joint["cut"]
    trace = contrast(words, check, pair, joint, second)
    for mode, limit in LIMITS.items():
        reviews[mode] = {**decide(old, proposed, trace, limit), **trace}
    if shuffled is not None:
        reviews["limited"] = decide(old, proposed, trace, 2, verify=False)
        control = contrast(words, check, pair, joint, shuffled)
        reviews["shuffled"] = {**decide(old, proposed, control, 2), **control}
    return reviews
