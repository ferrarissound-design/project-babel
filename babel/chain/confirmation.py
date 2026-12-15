"""Cross-check row placements using lexical evidence learned from other books."""
from .block_moves import describe, prefix_control
from .context_audit import features, lexical_margin, references, usable_rows
from .restoration import mapping, placement, refine


def separate(primary, secondary):
    """Exclude even ambiguous primary lines. Shuffle controls only after this step."""
    references(secondary)  # Validate the raw input before unpacking it.
    seen = [{features(pair[i]) for pair in primary} for i in range(2)]
    return [[a, b] for a, b in secondary if features(a) not in seen[0] and features(b) not in seen[1]]


def reconcile(prior, first, second):
    """Only expose agreed additions. A conflict may retract, never replace, a row."""
    order, gaps = first
    rival, other = second
    agrees = [a == b for a, b in zip(order, rival, strict=True)]
    sums = [round(a + b, 6) for a, b in zip(gaps, other, strict=True)]
    review = {"agrees": agrees, "second_gaps": other, "added": [], "withdrawn": []}
    if prior is None:
        if not (all(agrees) and min(gaps) >= .008 and min(other) >= .015 and min(sums) >= .045):
            return None, review
        review["added"] = list(range(12, 18))
        return mapping([12+j for j in order], gaps), review
    rows = prior["original_positions"].copy()
    for i, j in enumerate(order):
        if rows[i] is None:
            if agrees[i] and other[i] >= .010 and sums[i] >= .045:
                rows[i] = 12+j
                review["added"].append(i+12)
        elif not agrees[i] and other[i] >= .070 and other[i] > gaps[i]:
            rows[i] = None
            review["withdrawn"].append(i+12)
    return mapping(rows, gaps), review


def confirm(left, right, primary, secondary, base, scores):
    old = refine(base, scores)
    if scores is None:
        return old
    trace = base["order_check"]
    prior = old.get("restoration")
    if prior is None and (trace["prefix_margin"] or 0) <= .006:
        return old
    order, gaps = placement(scores)
    check = {}
    if prior is None:
        if describe(order)[0] != "disorder" or min(gaps) < .008:
            return old
        control = trace.get("control") or prefix_control(left, right, primary)
        if control["at_least"]:
            return {**old, "confirmation": {"status": "prefix_permutation", "control": control}}
        check["control"] = control
    usable, word = usable_rows(left, right, secondary)
    tail = range(12, 18)
    if not set(tail).issubset(usable):
        return {**old, "confirmation": {**check, "status": "unusable_tail"}}
    first = [i for i in usable if i < 12]
    margin = lexical_margin(first, word)
    check.update(prefix_rows=len(first), prefix_margin=margin)
    if margin is None or margin <= .006:
        return {**old, "confirmation": {**check, "status": "weak_second_prefix"}}
    second = placement([[word(j, i) for j in tail] for i in tail])
    result, changes = reconcile(prior, (order, gaps), second)
    check.update(changes, status="reviewed")
    if result is None or not (changes["added"] or changes["withdrawn"]):
        return {**old, "confirmation": check}
    return {"kind": "disorder", "position": None, "reason": "second_source",
            "previous": old, "confirmation": check, "restoration": result}
