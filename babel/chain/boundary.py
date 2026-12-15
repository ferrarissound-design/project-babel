"""Challenge a permutation with an order-preserving change to a single row boundary."""
from itertools import accumulate
from math import log

from .block_moves import families, prefix_control
from .context_audit import features, forms, lexical_margin, usable_rows, word_score
from .cross_language import line_length
from .damage import average


def gain(x, y, old, cut, weights):
    def score(k):
        return word_score(x[0], y[:k], weights, False) + word_score(x[1], y[k:], weights, False)
    return score(cut) - score(old)


def candidates(left, right, weights, *, position=None):
    """Compare each possible cut to the observed cut, leaving the other four rows fixed."""
    lengths = [line_length(s) for s in left]
    offset = average([log(lengths[i]/line_length(right[i])) for i in range(12)])
    for i in range(12, 17) if position is None else (position,):
        a, b = lengths[i:i+2]
        parts = [forms(line) for line in right[i:i+2]]
        old = len(parts[0])
        words = parts[0] + parts[1]
        sizes = list(accumulate(map(len, words), initial=0))
        total = sizes[-1]
        if round(abs(log((a+b)/total)-offset), 6) > .30:
            continue

        def error(k):
            return abs(log(a/sizes[k])-offset) + abs(log(b/(total-sizes[k]))-offset)

        current = error(old)
        x = list(map(features, left[i:i+2]))
        y = tuple(w[:5] for w in words)
        for cut in range(3, len(words)-2):
            if abs(cut-old) < 3:
                continue
            residual = error(cut)
            reduction = current-residual
            if round(residual, 6) > .50 or round(reduction, 6) < .45:
                continue
            lexical = gain(x, y, old, cut, weights)
            if round(lexical, 6) < .005:
                continue
            yield {"position": i, "observed": old, "cut": cut, "gain": round(lexical+.10*reduction, 6),
                   "length_gain": round(reduction, 6), "lexical_gain": round(lexical, 6)}


def direction(item):
    return 1 if item["cut"] > item["observed"] else -1


def compete(options, scores):
    """Nearby cuts in the same direction describe one hypothesis, not rival pairs."""
    if not options:
        return None
    best = max(options, key=lambda e: e["gain"])
    rivals = [e["gain"] for e in options if (e["position"], direction(e)) != (best["position"], direction(best))]
    margin = round(best["gain"]-max(rivals), 6) if rivals else None
    if margin is not None and margin < .020:
        return None
    straight = sum(row[i] for i, row in enumerate(scores))
    optimum = max(sum(scores[i][j] for i, j in enumerate(order))
                  for group in families().values() for order, _ in group)
    advantage = round(straight + best["gain"] - optimum, 6)
    if advantage < .025:
        return None
    return {**best, "order_margin": advantage, "rival_margin": margin}


def inspect_boundary(left, right, primary, secondary, base, scores):
    """The second source can veto the selected cut, never choose a different one."""
    if scores is None or (base["order_check"]["prefix_margin"] or 0) <= .006:
        return None
    winner = compete(list(candidates(left, right, primary[0])), scores)
    if winner is None:
        return None
    control = base["order_check"].get("control") or prefix_control(left, right, primary)
    if control["at_least"]:
        return None
    usable, score = usable_rows(left, right, secondary)
    margin = lexical_margin([i for i in usable if i < 12], score)
    second = None
    if (margin or 0) > .006 and set(range(12, 18)).issubset(usable):
        i = winner["position"]
        x = list(map(features, left[i:i+2]))
        y = features(right[i]) + features(right[i+1])
        second = round(gain(x, y, winner["observed"], winner["cut"], secondary[0]), 6)
    return {**winner, "second_gain": second, "second_prefix": margin, "supported": second is not None and second >= .005}


def apply_boundary(old, check):
    if check is None:
        return old
    if not check["supported"]:
        return {**old, "boundary_check": check}
    return {"kind": "boundary", "position": check["position"], "reason": "boundary_over_order",
            "boundary_check": check, "previous": old}
