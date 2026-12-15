"""Challenge first-pass links with a short continuation, never a dictionary vote."""
from collections import Counter
from math import log

from .cross_language import profiles
from .realign import rank
from .recheck import apply_changes, lines, result, validate_prior
from .recurrence import compare, encode, similarity, unit


def continuations(original, extra):
    sizes = profiles(original)
    if any(len(seq) != 12 for seq in sizes.values()):
        raise ValueError("short review requires 12 initial lines per document")
    if profiles(extra).keys() - sizes.keys():
        raise ValueError("unknown document id")
    used = {s for doc in original["documents"] for s in lines(doc)}
    rows = {d["id"]: lines(d)[:6] for d in extra["documents"]}
    copies = Counter(tuple(sorted(seq)) for seq in rows.values())
    tails = {}
    for k, seq in rows.items():
        if copies[tuple(sorted(seq))] != 1 or used.intersection(seq) or len(set(seq)) != len(seq):
            continue
        # Predict relative line lengths without fitting a scale to the continuation.
        center = sum(map(log, sizes[k])) / 12
        tails[k] = tuple(log(len(s)) - center for s in seq)
    return tails


def fit(x, y):
    n = min(len(x), len(y))
    if not n:
        return 0, None, None
    error = sum(abs(a - b) for a, b in zip(x, y)) / n
    corr = similarity(unit(x[:n]), unit(y[:n])) if n >= 4 else None
    return n, error, corr


def record(a, b, prefix, tails, repeats):
    length, repeat = prefix.get((a, b), (0., 0.))
    x, y = tails[0].get(a, ()), tails[1].get(b, ())
    n, error, corr = fit(x, y)
    info = {"right": b, "length": round(length, 6), "shared": n,
            "error": round(error, 6) if error is not None else None,
            "correlation": round(corr, 6) if corr is not None else None}
    if repeats:
        info["repeat"] = round(repeat, 6)
    return info


def search(prefix, tails, repeats):
    # A missing continuation is neutral in the competition and cannot win.
    weights = {}
    for (a, b), (length, repeat) in prefix.items():
        base = .6 * length + .4 * repeat if repeats else length
        if base < .3:
            continue  # upper bound .545, below the minimum competitive score
        n, error, corr = fit(tails[0].get(a, ()), tails[1].get(b, ()))
        follow = .5 if n < 4 else .5 * (corr + 1 - min(1., error / .8))
        weights[a, b] = (.65 * base + .35 * follow, 0)
    forward = rank(weights)
    reverse = rank({(b, a): value for (a, b), value in weights.items()})
    winners = {}
    for a, opts in forward.items():
        score, b, _ = opts[0]
        if score < .71 or reverse[b][0][1] != a:
            continue
        rival = max([.545] + [v for options in (opts, reverse[b]) for v, _, _ in options[1:]])
        item = record(a, b, prefix, tails, repeats)
        if (score - rival >= .08 and item["shared"] >= 4 and item["correlation"] >= .65
                and item["error"] <= .26 and item["length"] >= .65):
            winners[a] = dict(item, score=round(score, 6), margin=round(score - rival, 6))
    return winners


class ShortReview:
    """Cache only first-block observations across different experimental arms."""

    def __init__(self, initial):
        self.initial = initial
        self.left, right = map(encode, initial)
        self.prefix = compare(self.left, right)

    def run(self, extra, matches, *, repeats=True):
        state, _, _ = self.analyze(extra, matches, repeats=repeats)
        return state

    def analyze(self, extra, matches, *, repeats=True):
        """Return the decision and underlying observations for optional audits."""
        left, right, prior = validate_prior(self.initial, matches)
        tails = [continuations(old, new) for old, new in zip(self.initial, extra, strict=True)]
        winners = search(self.prefix, tails, repeats)
        ready = len(winners) >= max(1, .10 * max(len(left), len(right)))
        history, weak = {}, set()
        for a, b in sorted(prior.items()):
            old = record(a, b, self.prefix, tails, repeats)
            row = history[a] = {"left": a, "before": b, "after": b, "old": old, "decision": "unverified"}
            if not old["shared"]:
                row["decision"] = "missing_or_reused"
                continue
            if old["error"] > .30 or (old["shared"] >= 4 and old["correlation"] < .4):
                weak.add(a)
            if a in winners:
                row["candidate"] = winners[a]
                if not ready:
                    row["decision"] = "sparse_batch"
                elif winners[a]["right"] == b:
                    row["decision"] = "supported"
                else:
                    row["decision"] = "blocked"
        rows = apply_changes(prior, history, weak, winners, ready)
        return result("5.7", left, right, rows, ready), tails, len(winners)


def short_review(initial, extra, matches):
    return ShortReview(initial).run(extra, matches)
