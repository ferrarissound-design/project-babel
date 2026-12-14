"""One-way spelling annotations learned from aligned copies, never semantic votes."""
from collections import defaultdict

from babel.decipher.variants import _diff
from babel.discover import MISSING
from babel.restore import documents

from .evidence import signature, units


def aligned(left, right):
    """Matched line numbers alone are insufficient. Require shared context."""
    for line, (a, b) in enumerate(zip(left, right)):
        if len(a) != len(b) or len(a) < 3:
            continue
        anchors = [x == y and x not in MISSING for x, y in zip(a, b, strict=True)]
        if sum(anchors) < max(2, len(a) * .6):
            continue
        for pos, (x, y) in enumerate(zip(a, b, strict=True)):
            if x in MISSING or y in MISSING:
                continue
            if (pos and anchors[pos - 1]) or (pos + 1 < len(a) and anchors[pos + 1]):
                yield x, y, line, pos


def annotate(public, pairs):
    """Use only raw documents. Each source casts at most one vote per reading."""
    if not isinstance(pairs, dict) or not isinstance(pairs.get("documents"), list):
        raise ValueError("witnesses must contain a documents list")
    if public.get("opaque") or pairs.get("opaque"):
        raise ValueError("spelling comparison requires visible characters, not opaque word IDs")
    if any(not isinstance(d, dict) or "witness" not in d for d in pairs.get("documents", [])):
        raise ValueError("each paired document requires witness lines")
    other = {**pairs, "documents": [{**d, "sentences": d["witness"]} for d in pairs.get("documents", [])]}
    for bundle in (public, pairs, other):
        if not bundle.get("has_word_boundaries") and any(
            isinstance(line, str) for doc in bundle["documents"] for line in (doc.get("sentences") or [])
        ):
            raise ValueError("spelling comparison requires explicit word boundaries")
    left, right, train, check, excluded, _ = units(pairs, other)
    target = dict(documents(public))
    ids = {str(d.get("source_id", d["id"])) for d in public["documents"]} | target.keys()
    signatures = {signature(rows) for rows in target.values()}
    for doc in pairs["documents"]:
        k = doc["id"]
        if k in excluded:
            continue
        if len(left[k]) != len(right[k]):
            raise ValueError("paired line counts differ, use [] for a missing line")
        if k in ids or str(doc.get("source_id", k)) in ids or signatures.intersection((signature(left[k]), signature(right[k]))):
            excluded[k] = "overlap"
            train.discard(k)
            check.discard(k)

    readings = defaultdict(lambda: defaultdict(dict))
    for k in sorted(train | check):
        for x, y, line, pos in aligned(left[k], right[k]):
            readings[x][y].setdefault(k, {"doc": k, "line": line, "position": pos})
    edits = defaultdict(set)
    candidates = {}
    for x, options in sorted(readings.items()):
        for y, evidence in sorted(options.items()):
            if x == y or len(x) < 3 or len(evidence.keys() & train) < 2:
                continue
            before, after, _, _ = _diff(x, y)
            if max(len(before), len(after)) > 2:
                continue
            candidates[x, y] = (before, after)
            if len(options) == 1 and len(evidence.keys() & check) >= 2:
                edits[before, after].add(x)
    words = {word for rows in target.values() for row in rows for word in row}
    proposals, notes = {}, []
    for (x, y), edit in candidates.items():
        if x not in words:
            continue
        evidence = readings[x][y]
        against = [{**hit, "reading": form} for form, hits in sorted(readings[x].items()) if form != y for hit in hits.values()]
        training = [hit for k, hit in evidence.items() if k in train]
        support = [hit for k, hit in evidence.items() if k in check]
        peers = sorted(edits[edit] - {x})
        if against:
            reason = "conflict"
        elif len(support) < 2:
            reason = "sparse"
        elif len(peers) < 2:
            reason = "isolated"
        else:
            reason = "replicated"
            proposals[x] = y
        notes.append({"word": x, "reading": y, "edit": list(edit), "training": training, "support": support,
                      "against": against, "peers": peers[:3], "reason": reason})
    return {"proposals": proposals, "notes": notes, "train": sorted(train), "check": sorted(check), "excluded": excluded}
