"""Cross-edition pairs for discovery. Test readings are aligned only during scoring."""
import json
import string

from babel.experiments.chain_data import RESULTS, ROOT, corpus, latin, verified_books, verse_words

OUTPUT = ROOT / "results/v52"
EDITION = {
    "url": "https://raw.githubusercontent.com/scrollmapper/bible_databases/59b18c5af5845728c275d5b7178ad0d024172b1f/formats/json/VulgHetzenauer.json",
    "sha256": "5cad0a2bd5984ab286124e62fd2fdae97ef7c74f4d036abf3b3d98d17e798422",
}
FIT = "Gen Exod Num Deut Matt Mark".split()
DEV = "Luke John Acts".split()
FINAL = "Rom 1Cor 2Cor Gal Eph Phil Col 1Thess 2Thess 1Tim 2Tim Titus Phlm Heb Jas 1Pet 2Pet 1John 2John 3John Jude Rev".split()
NAMES = dict(zip(FIT + DEV + FINAL, [
    "Genesis", "Exodus", "Numbers", "Deuteronomy", "Matthew", "Mark", "Luke", "John", "Acts",
    "Romans", "I Corinthians", "II Corinthians", "Galatians", "Ephesians", "Philippians", "Colossians",
    "I Thessalonians", "II Thessalonians", "I Timothy", "II Timothy", "Titus", "Philemon", "Hebrews",
    "James", "I Peter", "II Peter", "I John", "II John", "III John", "Jude", "Revelation of John"
], strict=True))
ALPHABET = "qwertyuiopasdfghjklzxcvbnm"
ENCODE = str.maketrans(string.ascii_lowercase, ALPHABET)
DECODE = str.maketrans(ALPHABET, string.ascii_lowercase)


def verses(names, other=False, *, book_names=NAMES):
    meta = json.loads((RESULTS / "latin-meta.json").read_text())
    books = verified_books(EDITION, ROOT / ".cache/v52") if other else verified_books(meta["latin"])
    select = {book_names[n] if other else n: n for n in names}
    lookup = {}
    seen = set()
    for book in books:
        key = book["name" if other else "book"]
        if key not in select:
            continue
        seen.add(key)
        for ch in book["chapters"]:
            doc = select[key] + ":" + str(ch["chapter"])
            lookup[doc] = {int(v["verse" if other else "number"]): [w.translate(ENCODE) for w in verse_words(v)] for v in ch["verses"]}
    if seen != set(select):
        raise ValueError("book missing")
    return lookup


def pairs(shift=False):
    a, b = verses(FIT), verses(FIT, True)
    ids = sorted(a.keys() & b.keys())
    docs = []
    for i, key in enumerate(ids):
        other = b[ids[i - 1] if shift else key]
        lines = sorted(a[key].keys() | other.keys())
        docs.append({"id": key, "sentences": [a[key].get(j, []) for j in lines], "witness": [other.get(j, []) for j in lines]})
    return {"documents": docs}


def trial(names):
    src, _ = latin(False, books=names)
    public = corpus({key: [row for row in v.values() if row] for key, v in verses(names).items()})
    return public, src
