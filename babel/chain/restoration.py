"""Abstain on ambiguous row placements. Never rewrite the supplied documents."""
from .block_moves import families
from .damage import held


def placement(scores):
    """Best order and the cost of forbidding each chosen edge, across all 720 orders."""
    ranked = [(sum(scores[i][j] for i, j in enumerate(order)), order)
              for group in families().values() for order, _ in group]
    best, order = min(ranked, key=lambda entry: (-entry[0], entry[1]))
    gaps = [round(best - max(value for value, rival in ranked if rival[i] != j), 6) for i, j in enumerate(order)]
    return order, gaps


def restoration(order, gaps):
    # First map each observed right row to the original. To read the right text
    # in original order we need the inverse, not the same permutation again.
    original = [12+j if gap >= .035 else None for j, gap in zip(order, gaps, strict=True)]
    reading = None if None in original else [12+order.index(j) for j in range(6)]
    return {"original_positions": original, "read_right_in_order": reading, "gaps": gaps}


def review_edges(decision, scores):
    start, size, shift = decision["position"]-12, decision["size"], decision["left_shift"]
    deltas = []
    for i in (start, start+size-1):
        proposed = start + (i-start+shift) % size
        deltas.append(round(scores[i][proposed] - scores[i][i], 6))
    if min(deltas) <= -.020:
        return {**held("interval_edge_conflict"), "previous": decision, "edge_deltas": deltas}
    return {**decision, "edge_deltas": deltas}


def refine(decision, scores, *, restore, check_edges):
    if scores is not None:
        if restore and decision["kind"] == "disorder":
            return {**decision, "restoration": restoration(*placement(scores))}
        if check_edges and decision["kind"] == "block":
            return review_edges(decision, scores)
    return decision
