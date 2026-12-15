"""Synthetic short extracts and naturally short chapters, with separate keys."""
import json
import random

from babel.chain.cross_language import line_length
from babel.experiments.chain_data import RESULTS, ROOT, digest, verified_books
from babel.experiments.cross_data import CACHE as SOURCES
from babel.experiments.cross_data import EDITIONS
from babel.experiments.cross_data import save as save_result
from babel.experiments.realign_data import cli

CACHE = ROOT / ".cache/v55"
OUTPUT = ROOT / "results/v55"
CASES = ("extract", "partial", "natural", "shuffle1", "shuffle2", "shuffle3")
BOOKS = [
    "I Chronicles", "II Chronicles", "Ezra", "Nehemiah", "Esther", "Job", "Ecclesiastes", "Song of Solomon",
    "Isaiah", "Jeremiah", "Lamentations", "Ezekiel", "Daniel", "Hosea", "Joel", "Amos", "Obadiah", "Jonah",
    "Micah", "Nahum", "Habakkuk", "Zephaniah", "Haggai", "Zechariah", "Malachi",
]


def collect(info, books, phase):
    docs = {}
    for book in verified_books(info, SOURCES):
        name = book["name" if phase == "final" else "book"]
        if name not in books:
            continue
        for ch in book["chapters"]:
            key = name + ":" + str(ch["chapter"])
            if key in docs:
                raise ValueError("duplicate chapter")
            docs[key] = [v["text"] for v in ch["verses"] if line_length(v["text"])]
    if {k.split(":")[0] for k in docs} != set(books):
        raise ValueError("missing book")
    return docs


def prepare(phase):
    meta = json.loads((RESULTS / "latin-meta.json").read_text())
    editions, books = (EDITIONS, BOOKS) if phase == "final" else ([meta["english"], meta["latin"]], meta["books"])
    sides = [collect(info, books, phase) for info in editions]
    folder = CACHE / phase
    folder.mkdir(parents=True, exist_ok=True)
    rng = random.Random(551 if phase == "final" else 550)
    for case in CASES:
        natural = case == "natural"
        keys = sorted(k for k in sides[0].keys() & sides[1].keys()
                      if all(8 <= len(s[k]) <= 14 if natural else len(s[k]) >= 12 for s in sides))
        rng.shuffle(keys)
        n = len(keys) // 5 if case == "partial" else 0
        inputs, ids = [], []
        for i, side in enumerate(sides):
            order = sorted(set(keys) - set(keys[i*n:(i+1)*n]))
            rng.shuffle(order)
            mapping = {k: f"{'LR'[i]}{pos:04}" for pos, k in enumerate(order)}
            docs = []
            for k, label in mapping.items():
                lines = side[k][:] if natural else side[k][:12]
                if i and case.startswith("shuffle"):
                    rng.shuffle(lines)
                docs.append({"id": label, "sentences": lines})
            inputs.append({"documents": docs})
            ids.append(mapping)
        gold = {} if case.startswith("shuffle") else {label: ids[1][k] for k, label in ids[0].items() if k in ids[1]}
        (folder / f"{case}.json").write_text(json.dumps(inputs, ensure_ascii=False))
        (folder / f"{case}-key.json").write_text(json.dumps({"input": digest(inputs), "gold": gold}))


def save(phase, name, value):
    save_result(phase, name, value, output=OUTPUT)


if __name__ == "__main__":
    cli(prepare)
