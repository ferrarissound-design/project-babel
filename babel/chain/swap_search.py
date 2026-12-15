"""Look for a missed swap in the unordered 6-by-6 matrix of continuation scores."""


def rank_swaps(scores):
    """Contrast each adjacent exchange with the original order and the best rival."""
    indices = range(6)

    def gap(i, j):
        # The same edge must beat rivals both in its row and in its column.
        rival = max(max(scores[i][k] for k in indices if k != j),
                    max(scores[k][j] for k in indices if k != i))
        return scores[i][j] - rival

    def gain(i):
        return scores[i][i+1] + scores[i+1][i] - scores[i][i] - scores[i+1][i+1]

    ranked = sorted(range(5), key=gain, reverse=True)
    i, j = ranked[0], ranked[0]+1
    return {
        "position": 12+i,
        "gain": round(gain(i), 6),
        "runner_gap": round(gain(i) - gain(ranked[1]), 6),
        "mutual_gap": round(max(gap(i, j), gap(j, i)), 6),
        "weaker_gap": round(min(scores[i][j], scores[j][i]) - max(scores[i][i], scores[j][j]), 6),
    }


def apply_search(previous, trace, *, mutual=True, surroundings=True):
    """Use identical evidence for the two ablations and the full review."""
    if previous["kind"] != "clean":
        return previous
    if "position" not in trace:
        return {**previous, "search": {**trace, "reasons": ["unusable_tail"]}}
    reasons = []
    if trace["gain"] < .035:
        reasons.append("low_gain")
    if trace["runner_gap"] < .015:
        reasons.append("close_rival")
    if mutual and trace["mutual_gap"] < .008:
        reasons.append("weak_match")
    if mutual and trace["weaker_gap"] < -.012:
        reasons.append("opposed_match")
    if surroundings and (trace["surrounding_rows"] < 6 or trace["surrounding_margin"] is None or trace["surrounding_margin"] <= .010):
        reasons.append("weak_surroundings")
    search = {**trace, "reasons": reasons}
    if reasons:
        return {**previous, "search": search}
    return {"kind": "swap", "position": trace["position"], "reason": "missed_swap", "previous": previous, "search": search}
