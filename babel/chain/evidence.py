"""Evidence units, structural signals and independent lexical checks."""
from collections import Counter, defaultdict
from itertools import combinations

from babel.decipher.morph import Morphology
from babel.decipher.segment import inductive_segment
from babel.discover import MISSING
from babel.restore import documents
from babel.structure.stats import ngrams


def prepare(public):
    """Do not train the segmenter on the documents it must later verify."""
    raw = public.get("documents", [])
    if any(not isinstance(d.get("id"), str) or not d["id"].strip() for d in raw):
        raise ValueError("explicit document IDs required")
    spaced = public.get("has_word_boundaries") is True
    stream = dict(documents({**public, "has_word_boundaries": True}))
    if not spaced and any(isinstance(s, str) for d in raw for s in d["sentences"]):
        if any(not isinstance(s, str) for d in raw for s in d["sentences"]):
            raise ValueError("supply only strings or only token arrays for unsegmented input")
        for key, lines in stream.items():
            stream[key] = [["".join(line)] for line in lines]
        return stream, True
    return stream, False


def split_words(docs, discovery):
    import re
    chunks = []
    for train in (True, False):
        chunks.append([part for k, lines in docs.items() if (k in discovery) == train
                       for line in lines for part in re.split(r"(\[MASK\]|\[…\])", line[0]) if part and part not in MISSING])
    if not chunks[0]:
        return {k: [list(line[0]) for line in rows] for k, rows in docs.items()}
    a, b = inductive_segment(*chunks)
    iters = {True: iter(a), False: iter(b)}
    return {k: [[w for part in re.split(r"(\[MASK\]|\[…\])", line[0]) if part
                 for w in ([part] if part in MISSING else next(iters[k in discovery]))] for line in lines] for k, lines in docs.items()}


def signature(rows):
    return tuple(w for row in rows for w in row)


def units(target, reference):
    dst, unseg = prepare(target)
    src, raw_src = prepare(reference) if reference else ({}, False)
    keys = set(dst) & set(src) if reference else set(dst)
    meta = {d["id"]: d for d in target["documents"]}
    refmeta = {d["id"]: d for d in reference["documents"]} if reference else {}
    train, check, excluded = set(), set(), {}
    seen = {}
    for key in sorted(keys):
        labels = [("target", signature(dst[key])), ("group", str(meta[key].get("source_id", key)))]
        if reference:
            labels += [("reference", signature(src[key])), ("source", str(refmeta[key].get("source_id", key)))]
        if not labels[0][1] or (reference and not labels[2][1]):
            excluded[key] = "empty"
            continue
        duplicate = next((seen[x] for x in labels if x in seen), None)
        for x in labels:
            seen.setdefault(x, key)
        if duplicate:
            excluded[key] = "duplicate:" + duplicate
            continue
        import hashlib
        phase = meta[key].get("phase", "check" if int(hashlib.sha256(key.encode()).hexdigest(), 16) % 5 < 2 else "train")
        if phase not in ("train", "check"):
            raise ValueError("phase must be train or check")
        (train if phase == "train" else check).add(key)
    def clean(data, raw):
        part = {k: data[k] for k in sorted(train | check)}
        return split_words(part, train) if raw else part
    return clean(dst, unseg), clean(src, raw_src) if reference else {}, train, check, excluded, unseg


def structure(docs, opaque):
    counts, pairs = Counter(), Counter()
    frames = defaultdict(lambda: defaultdict(set))
    for key, lines in docs.items():
        for row in lines:
            counts.update(w for w in row if w not in MISSING)
            pairs.update(p for p in ngrams(tuple(row), 2) if not MISSING.intersection(p))
            for i, w in enumerate(row):
                frame = (row[i - 1] if i else None, row[i + 1] if i + 1 < len(row) else None)
                if w not in MISSING and any(frame) and not MISSING.intersection(frame):
                    frames[frame][w].add(key)
    common = sorted((w for w, n in counts.items() if n >= 2), key=lambda w: (-counts[w], w))[:2000]
    variants, affixes = [], {}
    if not opaque and common:
        morph = Morphology({w: counts[w] for w in common})
        affixes = {a: v for a, v in sorted(morph.affixes.items()) if v[0] >= 2}
        analysis = {w: morph.analyze(w) for w in common}
        shared = defaultdict(list)
        for frame, words in frames.items():
            if len(words) > 32:
                continue
            for a, b in combinations(sorted(words.keys() & analysis.keys()), 2):
                if len(words[a] | words[b]) >= 2:
                    shared[a, b].append({"frame": frame, "docs": sorted(words[a] | words[b])})
        for (a, b), proof in sorted(shared.items()):
            if len(proof) < 2:
                continue
            same = analysis[a][1] == analysis[b][1]
            typo = len(a) == len(b) >= 4 and sum(x != y for x, y in zip(a, b)) == 1
            if same or typo:
                variants.append({"forms": [a, b], "parts": [analysis[a], analysis[b]],
                                 "kind": "inflection" if same else "spelling", "evidence": proof})
    return {"tokens": sum(counts.values()), "types": len(counts), "bigrams": [[list(p), n] for p, n in pairs.most_common(30) if n >= 2],
            "variants": variants, "affixes": affixes, "opaque": opaque}


def occurrences(docs):
    out = defaultdict(dict)
    for key, rows in docs.items():
        for sent, row in enumerate(rows):
            for pos, word in enumerate(row):
                if word in MISSING:
                    continue
                out[word].setdefault(key, []).append((sent, pos))
    return out


def position(i, row):
    return "initial" if i == 0 else "final" if i == len(row) - 1 else "medial"


def compare(src, dst, a, b):
    # No verse IDs. Relative sentence position is diagnostic, not an alignment.
    def profile(rows, occurrences):
        return [(round((s + .5) / len(rows), 4), position(i, rows[s]), s, i) for s, i in occurrences]
    left, right = profile(src, a), profile(dst, b)
    x, y = min(((x, y) for x in left for y in right), key=lambda pair: abs(pair[0][0] - pair[1][0]))
    return {"distance": round(abs(x[0] - y[0]), 4), "reference": x[2:], "target": y[2:], "roles": [x[1], y[1]]}


def plural_markers(public, train, check):
    """Supervised sentence-level clues, only when plurality is explicitly annotated."""
    if not public.get("parallel") or not public.get("has_word_boundaries"):
        return []
    lookup = dict(documents(public))
    flags = defaultdict(set)
    hits = defaultdict(lambda: defaultdict(set))
    for row in public["parallel"]:
        args = row["translation"].get("args", [])
        doc = str(row["doc"])
        if doc not in train | check or not args or not all(type(x.get("pl")) is bool for x in args):
            continue
        flag = any(x["pl"] for x in args)
        flags[flag].add(doc)
        for word in lookup[doc][row["sent"]]:
            if word not in MISSING and len(word) >= 5:
                for marker in ("P:" + word[:2], "S:" + word[-2:]):
                    hits[marker][flag].add(doc)
    out = []
    for marker, groups in sorted(hits.items()):
        pos, neg = groups[True], groups[False]
        if (len(pos & train) >= 3 and len(pos & check) >= 2 and not neg
                and len(flags[False] & train) >= 3 and len(flags[False] & check) >= 2):
            out.append({"affix": marker, "positive": sorted(pos), "negative_controls": sorted(flags[False])})
    return out
