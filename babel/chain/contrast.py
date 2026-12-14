"""Optional review of lexical hypotheses against block-specific document frequencies."""
from collections import defaultdict
from math import comb


def tail(groups, left, right):
    """Exact upper tail of the sum of independent hypergeometric overlaps."""
    distribution = [1]
    denominator = 1
    expected = 0.
    observed = len(left & right)
    for group in groups:
        n, a, b = len(group), len(group & left), len(group & right)
        if not a or not b:
            continue
        expected += a * b / n
        denominator *= comb(n, b)
        nxt = [0] * (len(distribution) + min(a, b))
        for x in range(max(0, a + b - n), min(a, b) + 1):
            ways = comb(a, x) * comb(n - a, b - x)
            for i, count in enumerate(distribution):
                nxt[i + x] += ways * count
        distribution = nxt
    return observed, expected, sum(distribution[observed:]) / denominator


def audit(nodes, check, blocks):
    """Review an existing proposal graph without generating new proposals."""
    if any(v is not None and (not isinstance(v, str) or not v.strip()) for v in blocks.values()):
        raise ValueError("block must be a nonempty string")
    by_id = {n["id"]: n for n in nodes}
    for node in nodes:
        excluded = {doc for parent in node["depends"] for doc in by_id[parent]["used"]}
        groups = defaultdict(set)
        for doc in sorted(check - excluded):
            groups[blocks.get(doc)].add(doc)
        both = {x["doc"] for x in node["support"]}
        left, right = set(both), set(both)
        for event in node["against"]:
            if event["reason"] in ("position", "source_only"):
                left.add(event["doc"])
            if event["reason"] in ("position", "target_only"):
                right.add(event["doc"])
        observed, expected, p = tail(groups.values(), left, right)
        dice = 2 * len(both) / max(1, len(left) + len(right))
        node["contrast"] = {"observed": observed, "expected": round(expected, 5), "p": p,
                            "blocks": len(groups), "score": round((dice + node["strength"]) / 2, 6),
                            "prior_state": node["state"], "prior_reason": node["reason"]}
    roots = [n for n in nodes if not n["depends"]]
    signal = any(n["contrast"]["p"] * len(roots) <= .05 and len(n["support"]) >= 2
                 and n["reason"] != "contradiction" for n in roots)
    accepted = set()
    taken = set()
    for depth in sorted({n["depth"] for n in nodes}):
        rivals = defaultdict(list)
        eligible = []
        for n in nodes:
            if n["depth"] != depth or n["reason"] not in ("limited", "replicated", "ambiguous"):
                continue
            keys = (("source", n["meaning"]), ("target", n["word"]))
            if not signal:
                n.update(state="held", reason="no_alignment")
            elif not accepted.issuperset(n["depends"]):
                n.update(state="held", reason="lost_basis")
            elif taken.intersection(keys):
                n.update(state="held", reason="ambiguous")
            else:
                # Keep even a nonsignificant rival in the margin calculation.
                for key in keys:
                    rivals[key].append(n)
                if n["contrast"]["p"] > .025:
                    n.update(state="held", reason="chance")
                else:
                    eligible.append((n, keys))
        for n, keys in eligible:
            if n["reason"] == "ambiguous":
                others = [r["contrast"]["score"] for k in keys for r in rivals[k] if r["id"] != n["id"]]
                gap = n["contrast"]["score"] - max(others, default=n["contrast"]["score"])
                n["contrast"]["margin"] = round(gap, 6)
                if n["contrast"]["margin"] < .08 or len(n["support"]) < 3 * max(1, len(n["against"])):
                    continue
                n.update(state="tentative", reason="separated")
            accepted.add(n["id"])
            taken.update(keys)
    return {"signal": signal, "root_tests": len(roots), "blocks": len({blocks.get(k) for k in check})}
