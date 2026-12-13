"""Exploratory SOV patterns inferred from repeated right neighbours of predicted roles."""
from __future__ import annotations

from collections import Counter, defaultdict

from .model import LACUNA

ROLES = ("subject", "predicate", "object")


def _profile(counts, size):
    """Require two distinct, concentrated postpositions and a recurring predicate context."""
    if size < 40:
        return None
    subject, verb, obj = counts
    markers = []
    for own, other in ((subject, obj), (obj, subject)):
        if not own:
            return None
        marker, n = own.most_common(1)[0]
        if n < 0.25 * size or n < 2 * other[marker]:
            return None
        markers.append(marker)
    tails = {word for word, n in verb.items() if n >= max(3, 0.04 * size) and word not in markers}
    if not tails or markers[0] == markers[1]:
        return None
    return markers, tails


def _match(words, markers, tails):
    # A unique pair keeps competing clauses out. The verb immediately follows the object marker.
    if any(words.count(x) != 1 for x in markers):
        return None
    s, o = (words.index(x) - 1 for x in markers)
    v = o + 2
    if s < 0 or s + 1 >= o or not 1 <= len(words) - v - 1 <= 3:
        return None
    if words[v + 1] not in tails or any(words[i] == LACUNA for i in (s, v, o)):
        return None
    return s, v, o


def _candidate(doc, sent, words, profile, size):
    if not profile:
        return None
    positions = _match(words, *profile)
    if not positions:
        return None
    triple = dict(zip(ROLES, positions, strict=True))
    return {"doc": doc, "sent": sent, "triple": triple,
            "triple_tokens": {k: words[i] for k, i in triple.items()},
            "following": {k: words[i + 1] for k, i in triple.items()}, "training_sentences": size}


def transfer(pattern, sentences):
    """Apply a frozen profile to tokenized sentences in the same script, without translations."""
    if not pattern:
        return []
    profile = (pattern["markers"], set(pattern["tails"]))
    return [candidate for (doc, sent), words in sentences
            if (candidate := _candidate(doc, sent, words, profile, pattern["training_sentences"]))]


def predict(records):
    """Fit only the marker counts outside the current document. The base decoder is transductive."""
    totals = [Counter() for _ in ROLES]
    local = defaultdict(lambda: [Counter() for _ in ROLES])
    sizes = Counter()
    for r in records:
        if not r["complete_source"]:
            continue
        positions = [r["triple"][k] for k in ROLES] if r["triple"] else r.get("best_guess")
        if not positions:
            continue
        doc, words = r["doc"], r["tokens"]
        sizes[doc] += 1
        for i, pos in enumerate(positions):
            if pos + 1 < len(words) and words[pos + 1] != LACUNA:
                word = words[pos + 1]
                totals[i][word] += 1
                local[doc][i][word] += 1
    n = sum(sizes.values())
    profiles = {doc: _profile([a - b for a, b in zip(totals, local[doc], strict=True)], n - sizes[doc]) for doc in sizes}
    predictions = []
    for r in records:
        profile = profiles.get(r["doc"])
        if not profile or not r["complete_source"] or r["triple"] or not r.get("best_guess"):
            continue
        candidate = _candidate(r["doc"], r["sent"], r["tokens"], profile, n - sizes[r["doc"]])
        if candidate:
            predictions.append(candidate)
    full = _profile(totals, n)
    pattern = {"markers": full[0], "tails": sorted(full[1]), "training_sentences": n} if full else None
    return {"profiles_found": sum(bool(p) for p in profiles.values()), "documents": len(profiles),
            "pattern": pattern, "predictions": predictions}
