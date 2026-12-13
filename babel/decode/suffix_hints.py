"""Learn recurring word-final symbols for individual argument roles, independently of word order."""
from __future__ import annotations

from collections import Counter, defaultdict

from .model import LACUNA

ROLES = {"subject": 0, "object": 2}


def _ending(word):
    return word[-1] if len(word) > 1 and word != LACUNA else None


def _profile(total, held, stems, exclude=None):
    size = total["size"] - held["size"]
    if size < 40:
        return {}
    endings = {}
    for role, other in (("subject", "object"), ("object", "subject")):
        chosen = []
        for key, n in total.items():
            if not isinstance(key, tuple) or key[0] != role:
                continue
            ending = key[1]
            support = n - held[key]
            opposite = total[other, ending] - held[other, ending]
            types = total["types", role, ending] - held["exclusive", role, ending]
            background = total["bg", ending] - held["bg", ending]
            tokens = total["tokens"] - held["tokens"]
            if support >= max(6, 0.08 * size, 2 * opposite) and types >= 6 and support * tokens >= 2 * size * background:
                chosen.append(ending)
        if not chosen:
            return {}
        endings[role] = sorted(chosen)
    # A frequent letter alone need not be a case marker. Look for recurring
    # stems that take both kinds of ending outside the current document.
    families = []
    for markers in endings.values():
        families.append({stem for marker in markers for stem, docs in stems[marker].items()
                         if len(docs) > 1 or exclude not in docs})
    shared = len(families[0] & families[1])
    if shared < 5:
        return {}
    return {"endings": endings, "training_sentences": size, "shared_stems": shared}


def _clue(doc, sent, words, pos, role, profile):
    return dict(doc=doc, sent=sent, role=role, position=pos, token=words[pos], ending=words[pos][-1],
                training_sentences=profile["training_sentences"])


def transfer(profile, sentences):
    """For untranslated text, require a unique matching word per role."""
    clues = []
    if profile:
        for (doc, sent), words in sentences:
            for role, endings in profile["endings"].items():
                positions = [i for i, word in enumerate(words) if _ending(word) in endings]
                if len(positions) == 1:
                    clues.append(_clue(doc, sent, words, positions[0], role, profile))
    return clues


def predict(records):
    totals = Counter()
    local = defaultdict(Counter)
    docs_by_form = defaultdict(set)
    stems = defaultdict(lambda: defaultdict(set))
    for row in records:
        if not row["complete_source"]:
            continue
        triple = row["triple"]
        if not triple and not row.get("best_guess"):
            continue
        doc = row["doc"]
        totals["size"] += 1
        local[doc]["size"] += 1
        for token in row["tokens"]:
            suffix = _ending(token)
            if suffix:
                for counts in (totals, local[doc]):
                    counts["tokens"] += 1
                    counts["bg", suffix] += 1
                if len(token) >= 3:
                    stems[suffix][token[:-1]].add(doc)
        for role, i in ROLES.items():
            word = row["tokens"][triple[role] if triple else row["best_guess"][i]]
            ending = _ending(word)
            if ending:
                totals[role, ending] += 1
                local[doc][role, ending] += 1
                docs_by_form[role, word].add(doc)
    for (role, word), docs in docs_by_form.items():
        totals["types", role, word[-1]] += 1
        if len(docs) == 1:
            local[next(iter(docs))]["exclusive", role, word[-1]] += 1
    profiles = {doc: _profile(totals, held, stems, doc) for doc, held in local.items()}
    clues = []
    for row in records:
        if not row["complete_source"] or row["triple"] or not row.get("best_guess"):
            continue
        profile = profiles[row["doc"]]
        if not profile:
            continue
        for role, i in ROLES.items():
            pos = row["best_guess"][i]
            if _ending(row["tokens"][pos]) in profile["endings"][role]:
                clues.append(_clue(row["doc"], row["sent"], row["tokens"], pos, role, profile))
    return {"profile": _profile(totals, Counter(), stems), "predictions": clues}
