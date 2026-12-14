"""Abstain on contradicted links without assigning a new partner."""
from .recheck import result
from .short_review import ShortReview


def inspect_link(row, tails, ready, *, mean_only=False):
    """Use raw discrepancies, never other withdrawals, to challenge a retained link."""
    x = tails[0].get(row["left"], ())
    y = tails[1].get(row["before"], ())
    differences = [abs(a - b) for a, b in zip(x, y)]
    n = len(differences)
    trimmed = (sum(differences) - max(differences)) / (n - 1) if n >= 2 else None
    hits = sum(v > .30 for v in differences)
    if n < 4:
        reason = "too_short"
    elif mean_only:
        reason = "contradicted" if row["old"]["error"] > .30 else "small_error"
    elif not ready:
        reason = "sparse_batch"
    elif hits < 3 or trimmed <= .32:
        reason = "fragile"
    elif row["old"]["repeat"] >= .30:
        reason = "repeat_support"
    else:
        reason = "contradicted"
    return {"reason": reason, "differences": [round(d, 6) for d in differences],
            "trimmed": round(trimmed, 6) if trimmed is not None else None, "hits": hits}


def abstain(state, tails, winner_count, *, mean_only=False):
    """Single simultaneous pass. Preserve v5.7 decisions and their evidence."""
    count = len(state["matches"]) + max(len(state["held_left"]), len(state["held_right"]))
    ready = state["batch_ready"] and winner_count >= max(1, .20 * count)
    history = []
    for item in state["history"]:
        row = dict(item)
        history.append(row)
        if item["decision"] != "unverified" or item["after"] != item["before"] or "candidate" in item:
            continue
        audit = inspect_link(item, tails, ready, mean_only=mean_only)
        row["audit"] = audit
        if audit["reason"] == "contradicted":
            row.update(after=None, decision="withdrawn_without_replacement", previous_decision=item["decision"])
    left = set(state["held_left"]) | {m["left"] for m in state["matches"]}
    right = set(state["held_right"]) | {m["right"] for m in state["matches"]}
    output = result("mean-only" if mean_only else "5.8", dict.fromkeys(left), dict.fromkeys(right), history, state["batch_ready"])
    output.update(withdrawal_ready=ready or mean_only, reciprocal_count=winner_count, collection_size=count)
    return output


def withdraw(initial, extra, prior):
    return abstain(*ShortReview(initial).analyze(extra, prior))
