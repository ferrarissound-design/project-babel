"""Infer a dominant role order and the direction of adjacent markers from predicted triples."""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import permutations

from .case_patterns import ROLES
from .model import LACUNA

ORDERS = tuple("".join(p) for p in permutations("SVO"))


def _order(positions):
    return "".join(letter for _, letter in sorted(zip(positions, "SVO", strict=True)))


def _direction(counts, size, side):
    subject, verb, obj = counts
    markers = []
    strength = 0
    for own, other in ((subject, obj), (obj, subject)):
        top = own.most_common(2)
        if not top or len(top) == 2 and top[0][1] == top[1][1]:
            return None
        marker, n = top[0]
        if n < 0.25 * size or n < 2 * other[marker]:
            return None
        markers.append(marker)
        strength += n - other[marker]
    context = sorted(w for w, n in verb.items() if n >= max(3, 0.04 * size) and w not in markers)
    if not context or markers[0] == markers[1]:
        return None
    return dict(side=side, markers=markers, verb_context=context, strength=strength)


def _fit(counts, excluded):
    votes = counts["order"] - excluded["order"]
    size = sum(votes.values())
    result = dict(training_sentences=size, votes={order: votes[order] for order in ORDERS}, order=None, pattern=None)
    if size < 40:
        return result
    order, n = votes.most_common(1)[0]
    if n < 0.6 * size:
        return result
    result["order"] = order
    options = []
    for side in ("before", "after"):
        rows = [counts[side, role] - excluded[side, role] for role in ROLES]
        rule = _direction(rows, size, side)
        if rule:
            options.append(rule)
    if options:
        options.sort(key=lambda x: -x["strength"])
        if len(options) == 1 or options[0]["strength"] > options[1]["strength"]:
            result["pattern"] = dict(**options[0], order=order, training_sentences=size)
    return result


def _candidate(doc, sent, words, pattern):
    if pattern is None:
        return None
    step = 1 if pattern["side"] == "after" else -1
    markers = pattern["markers"]
    if any(words.count(marker) != 1 for marker in markers):
        return None
    s, o = (words.index(marker) - step for marker in markers)
    if not (0 <= s < len(words) and 0 <= o < len(words)):
        return None
    candidates = []
    for j, word in enumerate(words):
        v = j - step
        if not 0 <= v < len(words) or word not in pattern["verb_context"]:
            continue
        positions = s, v, o
        if _order(positions) != pattern["order"] or any(words[i] == LACUNA for i in positions):
            continue
        # Three non-overlapping pairs. Require the verb pair to touch an argument pair.
        if len({i + d for i in positions for d in (0, step)}) != 6 or min(abs(s - v), abs(o - v)) != 2:
            continue
        if v == max(positions) and len(words) - max(v, j) > 3:
            continue
        if v == min(positions) and min(v, j) > 2:
            continue
        candidates.append(positions)
    if len(candidates) != 1:
        return None
    triple = dict(zip(ROLES, candidates[0], strict=True))
    return dict(doc=doc, sent=sent, order=pattern["order"], side=pattern["side"], triple=triple,
                triple_tokens={k: words[i] for k, i in triple.items()},
                neighbours={k: words[i + step] for k, i in triple.items()}, training_sentences=pattern["training_sentences"])


def transfer(pattern, sentences):
    if not pattern:
        return []
    return [row for (doc, sent), words in sentences if (row := _candidate(doc, sent, words, pattern))]


def predict(records):
    totals = defaultdict(Counter)
    local = defaultdict(lambda: defaultdict(Counter))
    for r in records:
        if not r["complete_source"]:
            continue
        positions = [r["triple"][k] for k in ROLES] if r["triple"] else r.get("best_guess")
        if not positions:
            continue
        words = r["tokens"]
        for counts in (totals, local[r["doc"]]):
            counts["order"][_order(positions)] += 1
            for role, i in zip(ROLES, positions, strict=True):
                for side, j in (("before", i - 1), ("after", i + 1)):
                    if 0 <= j < len(words) and words[j] != LACUNA:
                        counts[side, role][words[j]] += 1
    result = _fit(totals, defaultdict(Counter))
    profiles = {doc: _fit(totals, counts)["pattern"] for doc, counts in local.items()}
    pending = (r for r in records if r["complete_source"] and not r["triple"] and r.get("best_guess"))
    result["predictions"] = [row for r in pending if (row := _candidate(r["doc"], r["sent"], r["tokens"], profiles[r["doc"]]))]
    return result
