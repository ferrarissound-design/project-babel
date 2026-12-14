"""Document retrieval from the positions of repeated strings within each language."""
from collections import Counter, defaultdict
from itertools import combinations
from math import log, log1p, sqrt
from unicodedata import normalize

from babel.structure.stats import ngrams

from .cross_language import profiles, retrieve
from .realign import rank


def unit(values):
    """Center and normalize a vector so dot products are correlations."""
    if not values or min(values) == max(values):
        return ()
    mean = sum(values) / len(values)
    centered = [v - mean for v in values]
    scale = sqrt(sum(v*v for v in centered))
    return tuple(v / scale for v in centered) if scale else ()


def similarity(x, y):
    if not x or not y:
        return 0.
    return max(-1., min(1., sum(a*b for a, b in zip(x, y, strict=True))))


def encode(public):
    """Count repeated letter sequences separately on each side. Never expose forms."""
    sizes = profiles(public)
    lengths = {k: unit([log(n) for n in seq]) for k, seq in sizes.items() if 8 <= len(seq) <= 14}
    counts, positions = Counter(), {}
    total = 0
    for doc in public["documents"]:
        if "sentences" not in doc:
            raise ValueError("recurrence requires string sentences on both sides")
        if doc["id"] not in lengths:
            continue
        hits = defaultdict(list)
        line = 0
        for raw in doc["sentences"]:
            letters = "".join(c for c in normalize("NFC", raw).casefold() if c.isalpha())
            if not letters:
                continue
            for width in range(1, 6):
                for gram in sorted(set(ngrams(letters, width))):
                    hits[gram].append(line)
            line += 1
        total += line
        counts.update({gram: len(indices) for gram, indices in hits.items()})
        positions[doc["id"]] = {gram: indices for gram, indices in hits.items() if len(indices) >= 2}
    encoded = {}
    for key, seq in lengths.items():
        rows = sizes[key]
        edges = Counter()
        for gram, indices in positions[key].items():
            frequency = counts[gram] / total
            if counts[gram] > max(2, .15 * total) or len(indices) > len(rows) / 2:
                continue
            weight = log(1 / frequency) ** 2 / (len(indices) - 1)
            for pair in combinations(indices, 2):
                edges[pair] += weight
        pairs = list(combinations(range(len(rows)), 2))
        repeats = [log1p(edges[i, j] / sqrt(rows[i] * rows[j])) for i, j in pairs]
        encoded[key] = (seq, unit(repeats))
    return encoded


def compare(left, right):
    """Compute each possible equal-size comparison once, before assignment."""
    scores = {}
    for a, (x, p) in left.items():
        for b, (y, q) in right.items():
            if not x or len(x) != len(y):
                continue
            scores[a, b] = similarity(x, y), similarity(p, q)
    return scores


def supplement(base, scores, use_repeats=True):
    """One pass over reciprocal bests. A used document cannot cast a vote."""
    available = set(base["held_left"]), set(base["held_right"])
    weights = {}
    for (a, b), (length, repeat) in scores.items():
        if a in available[0] and b in available[1]:
            score = .65 * length + .35 * repeat if use_repeats else length
            weights[a, b] = (score, 0)
    forward = rank(weights)
    reverse = rank({(b, a): v for (a, b), v in weights.items()})
    extra = []
    for a, options in sorted(forward.items()):
        score, b, _ = options[0]
        if reverse[b][0][1] != a:
            continue
        rival = max([0.] + [s for opts in (options, reverse[b]) for s, _, _ in opts[1:]])
        length, repeat = scores[a, b]
        if use_repeats:
            passed = length >= .65 and repeat >= .35 and score >= .73 and score - rival >= .1
        else:
            passed = length >= .92 and score - rival >= .05
        if passed:
            record = {"left": a, "right": b, "length": round(length, 6),
                      "score": round(score, 6), "margin": round(score - rival, 6)}
            if use_repeats:
                record["repeat"] = round(repeat, 6)
            extra.append(record)
    return extra


def repeated_matches(base, scores, left, right):
    added = supplement(base, scores)
    for row in added:
        x, p = left[row["left"]]
        _, q = right[row["right"]]
        pairs = combinations(range(len(x)), 2)
        shared = [(u*v, i, j) for (i, j), u, v in zip(pairs, p, q, strict=True) if u > 0 and v > 0]
        row["repeated_pairs"] = [[i, j] for _, i, j in sorted(shared, reverse=True)[:3]]
    # Correlation alone can arise from shared absences or one dominant formula.
    return [row for row in added if len(row["repeated_pairs"]) >= 2]


def extend(source, target, *, ablation=False):
    base = retrieve(source, target)
    left, right = encode(source), encode(target)
    scores = compare(left, right)
    added = repeated_matches(base, scores, left, right)
    claimed = {r["left"] for r in added}
    reserved = {r["right"] for r in added}
    result = {"version": "5.5", "matches": base["matches"] + added, "baseline_count": len(base["matches"]),
              "held_left": {k: reason for k, reason in base["held_left"].items() if k not in claimed},
              "held_right": [k for k in base["held_right"] if k not in reserved]}
    if ablation:
        return result, supplement(base, scores, False)
    return result
