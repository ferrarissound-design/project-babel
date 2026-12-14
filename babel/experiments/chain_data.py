"""Prepare public inputs only. Numeric and lexical answers live in chain_score."""
import hashlib
import json
import random
import re
import unicodedata
import urllib.request
from pathlib import Path

from babel.chain.parallel import from_clues
from babel.decipher.segment import unigram_segment

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache/v5"
RESULTS = ROOT / "results/v5"
BOOKS = "Lev Josh Judg Ruth 1Sam 2Sam 1Kgs 2Kgs 1Chr 2Chr Ezra Neh".split()
NUMS = dict(zip("one two three four five six seven eight nine ten twenty thirty forty fifty threescore seventy hundred".split(),
                [*range(1, 11), 20, 30, 40, 50, 60, 70, 100], strict=True))


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def cipher(w):
    return "g" + hashlib.sha256(("babel-latin-v44-fixed-20261214:" + w).encode()).hexdigest()[:20]


def corpus(docs):
    return {"has_word_boundaries": True, "documents": [{"id": k, "sentences": docs[k]} for k in sorted(docs)]}


def verified_books(info, cache=CACHE):
    cache.mkdir(parents=True, exist_ok=True)
    file = cache / info["url"].split("/")[-1]
    if not file.exists():
        with urllib.request.urlopen(info["url"], timeout=120) as r:
            file.write_bytes(r.read())
    if hashlib.sha256(file.read_bytes()).hexdigest() != info["sha256"]:
        raise ValueError("input hash mismatch")
    return json.loads(file.read_bytes())["books"]


def verse_words(verse):
    line = unicodedata.normalize("NFC", verse["text"]).casefold().replace("æ", "ae").replace("œ", "oe")
    return re.findall(r"[^\W\d_]+", line)


def latin(final, *, books=None):
    meta = json.loads((RESULTS / "latin-meta.json").read_text())
    def read(info, encode):
        docs = {}
        for book in verified_books(info):
            if book["book"] not in (books if books is not None else BOOKS if final else meta["books"]):
                continue
            for ch in book["chapters"]:
                rows = []
                for verse in ch["verses"]:
                    words = verse_words(verse)
                    if words:
                        rows.append([cipher(w) for w in words] if encode else words)
                docs[f"{book['book']}:{ch['chapter']}"] = rows
        return docs
    a, b = read(meta["english"], False), read(meta["latin"], True)
    keys = sorted(a.keys() & b.keys())
    src, dst = corpus({k: a[k] for k in keys}), corpus({k: b[k] for k in keys})
    src["categories"] = json.loads((RESULTS / "categories.json").read_text())
    if books is None and not final:
        assert digest(src) == meta["english_input_hash"] and digest(dst) == meta["encoded_latin_input_hash"]
    src["values"] = NUMS
    dst["opaque"] = True
    return src, dst


def artificial(final, mode):
    name = "outsider-vso-prefix-7-v1" if final else "gpt6-blind-01"
    public = json.loads((ROOT / "external/inbox" / name / "corpus.json").read_text())
    if mode == "none":
        return None, {"documents": public["documents"], "has_word_boundaries": True}
    if mode == "few":
        public["parallel"] = public["parallel"][:len(public["parallel"]) // 2]
    src, selected = from_clues(public)
    target = {d["id"]: d["sentences"] for d in selected["documents"]}
    if mode == "unspaced":
        seg = iter(unigram_segment(["".join(line) for rows in target.values() for line in rows]))
        target = {k: [next(seg) for _ in rows] for k, rows in target.items()}
    if mode == "noise":
        i = 0
        for rows in target.values():
            for line in rows:
                for j, w in enumerate(line):
                    i += 1
                    line[j] = "[MASK]" if i % 11 == 0 else w[:-1] + "?" if i % 7 == 0 else w
    return src, corpus(target)


def datasets(final):
    src, dst = latin(final)
    yield "latin", src, dst
    if final:
        rows = dst["documents"]
        shifted = [{**d, "id": rows[i - 1]["id"]} for i, d in enumerate(rows)]
        yield "wrong", src, {**dst, "documents": shifted}
    for mode in ["artificial", "few", "none", "noise", "unspaced"]:
        yield mode, *artificial(final, mode)
    for seed in (range(501, 506) if final else [500]):
        rng = random.Random(seed)
        def symbols():
            return corpus({str(i): [[str(rng.randrange(80)) for _ in range(12)]] for i in range(80)})
        yield f"random{seed}", symbols(), symbols()
