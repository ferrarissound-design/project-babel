"""Agreement across grammar settings, case-pattern checks and local lexical clues."""
from __future__ import annotations

from collections import Counter, defaultdict

from . import order_patterns
from .case_patterns import ROLES
from .model import LACUNA, UNKNOWN


def _key(record):
    return record["doc"], record["sent"]


def _positions(record):
    triple = record.get("triple")
    return [triple[k] for k in ROLES] if triple else record.get("best_guess")


def _rules(records):
    # Include both accepted and withheld triples so thresholding does not change rule discovery.
    neutral = [dict(r, triple=None, best_guess=_positions(r)) for r in records]
    return {_key(p): [p["triple"][k] for k in ROLES] for p in order_patterns.predict(neutral)["predictions"]}


def _score(r):
    return r.get("calibrated_confidence", r.get("confidence", 0.0))


def combine(first, second, threshold, allow_patterns=True):
    """Return a separate decision ledger. Never average incompatible position triples."""
    by_key = {_key(r): r for r in second}
    if len(by_key) != len(second) or len(first) != len(second) or {_key(r) for r in first} != set(by_key):
        raise ValueError("Different or duplicate sentences across grammar settings")
    left, right = _rules(first), _rules(second)
    rows = []
    for r in first:
        key = _key(r)
        other = by_key[key]
        if r["tokens"] != other["tokens"] or r["complete_source"] != other["complete_source"]:
            raise ValueError("Cannot combine different inputs")
        if not r["complete_source"]:
            continue
        a, b = _positions(r), _positions(other)
        p, q = _score(r), _score(other)
        x, y = left.get(key), right.get(key)
        rule = x if x and x == y else None
        agreement = a if a and a == b and (p + q) / 2 >= threshold else None
        selected = None
        if agreement and any(v and v != agreement for v in (x, y)):
            reason = "rule_conflict"
        elif agreement:
            selected, reason = agreement, "agreement"
        elif rule and allow_patterns and not any(t and t != rule and score >= threshold for t, score in ((a, p), (b, q))):
            selected, reason = rule, "marker_pair"
        elif rule and not allow_patterns:
            reason = "unscored_pattern"
        elif rule or (x and y and x != y):
            reason = "rule_conflict"
        elif a and b and a != b:
            reason = "model_conflict"
        elif not a or not b:
            reason = "missing"
        else:
            reason = "low_score"
        rows.append(dict(doc=key[0], sent=key[1], reason=reason, selected=selected,
                         positions=[a, b], scores=[p, q], marker_positions=[x, y],
                         words=[r["tokens"][i] for i in selected] if selected else None))
    return rows


def context(rows, records, sentences):
    """Suggest meanings for repeated forms within two sentences. Never feed guesses back."""
    sources = {_key(r): r for r in records}
    evidence = defaultdict(lambda: defaultdict(set))
    accepted = set()
    for row in rows:
        if not row["selected"]:
            continue
        doc, j = _key(row)
        accepted.add((doc, j))
        # A rule may have changed the token positions. Never attach lexical
        # evidence computed for another triple to that rule's output.
        if any(best != row["selected"] for best in row["positions"]):
            continue
        source = sources[doc, j]
        for role, pos in zip(ROLES, row["selected"], strict=True):
            concept = source["concepts"][role]
            word = source["tokens"][pos]
            ev = source.get("evidence", {}).get(role, {})
            mass = ev.get("lexical_mass", 0)
            supported = ev.get("anchor", 0) >= 0.9 or mass >= max(1.0, 0.8 * ev.get("concept_mass", 0))
            if supported and concept and concept != UNKNOWN and word != LACUNA:
                evidence[doc, word][concept].add(j)
    clues, conflicts = [], []
    for (doc, j), tokens in sentences:
        if (doc, j) in accepted:
            continue
        for i, token in enumerate(tokens):
            meanings = evidence.get((doc, token))
            if not meanings:
                continue
            nearby = {c: sorted(k for k in indices if 0 < abs(j - k) <= 2) for c, indices in meanings.items()}
            nearby = {c: indices for c, indices in nearby.items() if indices}
            if not nearby:
                continue
            item = dict(doc=doc, sent=j, position=i, token=token, sources=nearby)
            if len(nearby) == 1:
                clues.append(item)
            else:
                conflicts.append(item)
    return {"clues": clues, "conflicts": conflicts}


def summarize(rows):
    counts = Counter(r["reason"] for r in rows)
    claimed = sum(bool(r["selected"]) for r in rows)
    return dict(eligible=len(rows), claimed=claimed, abstain=len(rows) - claimed, reasons=dict(counts))
