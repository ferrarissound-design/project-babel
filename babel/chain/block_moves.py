"""Compare simple swaps with a single rotated interval and unrestricted disorder."""
from functools import lru_cache
from itertools import permutations
from math import log

from .context_audit import usable_rows
from .cross_language import line_length
from .damage import average


def describe(order):
    """Each observed right row points to its corresponding original left index."""
    moved = [i for i, j in enumerate(order) if i != j]
    if not moved:
        return "simple", None
    start = moved[0]
    width = moved[-1] - start + 1
    shift = order[start] - start
    if any(order[i] != start + (i-start+shift) % width for i in range(start, start+width)):
        return "disorder", None
    if width == 2:
        return "simple", start+12
    return "block", (start+12, width, shift)


@lru_cache(maxsize=1)
def families():
    groups = {"simple": [], "block": [], "disorder": []}
    for order in permutations(range(6)):
        family, position = describe(order)
        groups[family].append((order, position))
    return {k: tuple(v) for k, v in groups.items()}


def rank_orders(words, errors):
    """Rows are observed right positions. Columns are original left positions."""
    scores = [[w - .10*e for w, e in zip(a, b, strict=True)] for a, b in zip(words, errors, strict=True)]

    def score(entry):
        return sum(scores[i][j] for i, j in enumerate(entry[0]))

    def total(matrix, entry):
        return sum(matrix[i][j] for i, j in enumerate(entry[0]))

    groups = families()
    simple = max(groups["simple"], key=score)
    block, runner = sorted(groups["block"], key=score, reverse=True)[:2]
    other = max(groups["disorder"], key=score)
    known = max((simple, block), key=score)

    def comparison(candidate, base):
        return {"gain": round(score(candidate)-score(base), 6),
                "lexical": round(total(words, candidate)-total(words, base), 6),
                "error": round(total(errors, candidate)/6, 6)}

    return {"simple_swap": simple[1], "interval": list(block[1]),
            "block": comparison(block, simple), "disorder": comparison(other, known),
            "runner_gap": round(score(block)-score(runner), 6),
            "regret": round(max(score(known), score(other))-score(block), 6)}


def evidence(left, right, model, old):
    if len(left) != 18 or len(right) != 18 or old["kind"] == "wrong" or old["reason"] == "missing_or_reused":
        return None
    usable, word = usable_rows(left, right, model)
    tail = range(12, 18)
    if not set(tail).issubset(usable):
        return None
    first = [i for i in usable if i < 12]
    margin = None
    if len(first) >= 6:
        direct = average([word(i, i) for i in first])
        shifted = average([word(i, first[(j+k) % len(first)]) for j, i in enumerate(first) for k in (-1, 1)])
        margin = round(direct - shifted, 6)
    x, y = [list(map(line_length, rows)) for rows in (left, right)]
    offset = average([log(x[i]/y[i]) for i in range(12)])
    errors = [[abs(log(x[j]/y[i]) - offset) for j in tail] for i in tail]
    words = [[word(j, i) for j in tail] for i in tail]
    return {**rank_orders(words, errors), "prefix_rows": len(first), "prefix_margin": margin}


def decide(old, trace, *, unrestricted=True):
    if trace is None:
        return old
    reasons = []
    if trace["prefix_margin"] is None or trace["prefix_margin"] <= .006:
        reasons.append("weak_prefix")
    block, other = trace["block"], trace["disorder"]
    if unrestricted and other["gain"] >= .060 and other["lexical"] >= .050 and other["error"] <= .26:
        proposal = {"kind": "disorder", "position": None}
    else:
        if block["gain"] < .050 or block["lexical"] < .030:
            reasons.append("low_gain")
        if block["error"] > .26:
            reasons.append("poor_fit")
        if trace["runner_gap"] < .012:
            reasons.append("close_rival")
        if unrestricted and trace["regret"] > .018:
            reasons.append("other_orders")
        start, size, shift = trace["interval"]
        proposal = {"kind": "block", "position": start, "size": size, "left_shift": shift}
    audit = {**trace, "reasons": reasons}
    if reasons:
        return {**old, "order_check": audit}
    return {**proposal, "reason": "order_competition", "order_check": audit, "previous": old}
