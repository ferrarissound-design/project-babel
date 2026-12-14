"""Prepare anonymous length-only collections and separate scoring keys."""
import json
import random

from babel.chain.cross_language import line_length
from babel.experiments.chain_data import RESULTS, ROOT, digest, verified_books
from babel.experiments.realign_data import cli

CACHE = ROOT / ".cache/v54"
OUTPUT = ROOT / "results/v54"
CASES = ("paired", "missing", "partial", "shuffle1", "shuffle2", "shuffle3")
BOOKS = ["Leviticus", "Joshua", "Judges", "Ruth", "I Samuel", "II Samuel", "I Kings", "II Kings", "Psalms", "Proverbs"]
PIN = "https://raw.githubusercontent.com/scrollmapper/bible_databases/59b18c5af5845728c275d5b7178ad0d024172b1f/formats/json/"
EDITIONS = [
    {"url": PIN + "JapBungo.json", "sha256": "5b5d0e4ded64bf46f554250a5caf02e8bd37c3d42460be98df1f74791a8d8262"},
    {"url": PIN + "SpaRV1865.json", "sha256": "bce26de39969fbf16d7970ba29be7724ac738c5ac7639aaa55ea3f20819d75bb"},
]


def collect(info, books, phase):
    docs = {}
    for book in verified_books(info, CACHE):
        name = book["name" if phase == "final" else "book"]
        if name in books:
            for chapter in book["chapters"]:
                key = name + ":" + str(chapter["chapter"])
                if key in docs:
                    raise ValueError("duplicate chapter")
                docs[key] = [n for v in chapter["verses"] if (n := line_length(v["text"]))]
    if {k.split(":")[0] for k in docs} != set(books):
        raise ValueError("missing book")
    return docs


def prepare(phase):
    meta = json.loads((RESULTS / "latin-meta.json").read_text())
    editions, books = (EDITIONS, BOOKS) if phase == "final" else ([meta["english"], meta["latin"]], meta["books"])
    left, right = [collect(e, books, phase) for e in editions]
    rng = random.Random(541 if phase == "final" else 540)
    folder = CACHE / phase
    folder.mkdir(exist_ok=True, parents=True)
    for case in CASES:
        keys = sorted(left.keys() & right.keys())
        rng.shuffle(keys)
        remove = len(keys) // 5 if case == "partial" else 0
        inputs, ids = [], []
        for side, data in enumerate((left, right)):
            excluded = set(keys[side * remove:(side + 1) * remove])
            order = sorted(data.keys() - excluded)
            rng.shuffle(order)
            mapping = {k: f"{'LR'[side]}{i:04}" for i, k in enumerate(order)}
            docs = []
            for k, label in mapping.items():
                lengths = data[k].copy()
                if side and case == "missing" and lengths:
                    lengths.pop(rng.randrange(len(lengths)))
                if side and case.startswith("shuffle"):
                    rng.shuffle(lengths)
                docs.append({"id": label, "lengths": lengths})
            inputs.append({"documents": docs})
            ids.append(mapping)
        gold = {} if case.startswith("shuffle") else {i: ids[1][k] for k, i in ids[0].items() if k in ids[1]}
        (folder / f"{case}.json").write_text(json.dumps(inputs))
        (folder / f"{case}-key.json").write_text(json.dumps({"input": digest(inputs), "gold": gold}))


def save(phase, name, value, *, output=OUTPUT):
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{phase}-{name}.json"
    text = json.dumps(value, separators=(",", ":"), sort_keys=True) + "\n"
    if phase == "final" and path.exists() and path.read_text() != text:
        raise ValueError("changed final file")
    path.write_text(text)


if __name__ == "__main__":
    cli(prepare)
