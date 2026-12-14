"""Review existing links once against unused material, without feedback."""
from collections import Counter
from unicodedata import normalize

from .cross_language import profiles
from .recurrence import compare, encode, repeated_matches, supplement


def lines(doc):
    if "sentences" not in doc:
        raise ValueError("recheck requires string sentences")
    return tuple(s for raw in doc["sentences"]
                 if (s := "".join(c for c in normalize("NFC", raw).casefold() if c.isalpha())))


def fresh(original, extra):
    ids = profiles(original)
    if profiles(extra).keys() - ids.keys():
        raise ValueError("unknown document id")
    used = {line for doc in original["documents"] for line in lines(doc)}
    signatures = {d["id"]: tuple(sorted(lines(d))) for d in extra["documents"]}
    counts = Counter(signatures.values())
    eligible = {k for k, seq in signatures.items()
                if len(seq) == 12 and not used.intersection(seq) and counts[seq] == 1}
    return {"documents": [d for d in extra["documents"] if d["id"] in eligible]}


def evidence(initial, extra, use_repeats):
    """Search ALL candidates before consulting the initial assignment."""
    left, right = [encode(fresh(old, new)) for old, new in zip(initial, extra, strict=True)]
    scores = compare(left, right)
    pool = {"held_left": left, "held_right": right}
    proposals = supplement(pool, scores, False)
    if use_repeats:
        proposals += repeated_matches(pool, scores, left, right)
    # Do not break a disagreement between the two searches using old links.
    pairs = {(r["left"], r["right"]): r for r in proposals}
    out_degree = Counter(a for a, b in pairs)
    in_degree = Counter(b for a, b in pairs)
    winners = {a: r for (a, b), r in pairs.items() if out_degree[a] == in_degree[b] == 1}
    # A few isolated high correlations can occur even in shuffled batches.
    ready = len(winners) >= max(1, .1 * max(len(left), len(right)))
    return scores, winners, ready


def reconcile(prior, scores, winners, ready, use_repeats):
    """Only displace links contradicted on fresh lines. Resolve swaps together."""
    history, weak = {}, set()
    for a, b in sorted(prior.items()):
        row = history[a] = {"left": a, "before": b, "after": b, "decision": "unverified"}
        if (a, b) not in scores:
            row["decision"] = "missing_or_reused"
            continue
        length, repeat = scores[a, b]
        row["length"] = round(length, 6)
        if use_repeats:
            row["repeat"] = round(repeat, 6)
        if length < .65 and (not use_repeats or repeat < .4):
            weak.add(a)
        if a in winners:
            row["candidate"] = winners[a]
            if winners[a]["right"] == b and ready:
                row["decision"] = "supported"
            else:
                row["decision"] = "blocked" if ready else "sparse_batch"
    return apply_changes(prior, history, weak, winners, ready)


def apply_changes(prior, history, weak, winners, ready):
    """Resolve contested destinations atomically, without a second inference pass."""
    owner = {b: a for a, b in prior.items()}
    if ready:
        changes = {a: winners[a]["right"] for a in weak & winners.keys()
                   if winners[a]["right"] != prior[a]
                   and (winners[a]["right"] not in owner or owner[winners[a]["right"]] in weak)}
        for a, b in changes.items():
            history[a].update(after=b, decision="replaced")
            if b in owner and owner[b] not in changes:
                history[owner[b]].update(after=None, decision="withdrawn", displaced_by=a)
    return list(history.values())


def validate_prior(initial, matches):
    left, right = map(profiles, initial)
    prior = {r["left"]: r["right"] for r in matches}
    if (len(prior) != len(matches) or len(set(prior.values())) != len(prior)
            or prior.keys() - left.keys() or set(prior.values()) - right.keys()):
        raise ValueError("expected one-to-one links between known documents")
    return left, right, prior


def result(version, left, right, history, ready):
    rows = [{"left": h["left"], "right": h["after"]} for h in history if h["after"] is not None]
    return {"version": version, "matches": rows, "history": history, "batch_ready": ready,
            "held_left": sorted(left.keys() - {m["left"] for m in rows}),
            "held_right": sorted(right.keys() - {m["right"] for m in rows})}


def review(initial, extra, matches, *, use_repeats=True):
    left, right, prior = validate_prior(initial, matches)
    scores, winners, ready = evidence(initial, extra, use_repeats)
    history = reconcile(prior, scores, winners, ready, use_repeats)
    return result("5.6", left, right, history, ready)
