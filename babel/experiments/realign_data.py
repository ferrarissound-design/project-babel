"""Prepare test copies. Only the evaluator reads the separate answer file."""
import argparse
import json
import random

from babel.context import GAP
from babel.experiments.chain_data import RESULTS, ROOT, corpus, digest, verified_books, verse_words
from babel.experiments.witness_data import DEV, ENCODE

FINAL = ["Ps", "Esth", "Obad", "Jonah"]
CACHE = ROOT / ".cache/v53"
OUTPUT = ROOT / "results/v53"
CASES = ("clean", "noisy", "random")


def mutate(rows, rng):
    out, links = [], []
    i = 0
    while i < len(rows):
        x, j = rng.random(), len(out)
        row = rows[i]
        if x < .10:
            i += 1
            continue
        if x < .25 and len(row) >= 6:
            cut = len(row) // 2
            out.extend([row[:cut], row[cut:]])
            links.append(([i], [j, j+1], "split"))
        elif .25 <= x < .4 and i + 1 < len(rows):
            out.append(row + rows[i+1])
            links.append(([i, i+1], [j], "join"))
            i += 1
        elif .4 <= x < .55 and i + 1 < len(rows):
            out.extend([rows[i+1], row])
            links.extend([([i], [j+1], "swap"), ([i+1], [j], "swap")])
            i += 1
        else:
            out.append(row)
            links.append(([i], [j], "same"))
        i += 1
    return [[GAP if rng.random() < .08 else w for w in row] for row in out], links


def prepare(phase):
    rng = random.Random(531 if phase == "final" else 530)
    names = FINAL if phase == "final" else DEV
    meta = json.loads((RESULTS / "latin-meta.json").read_text())
    docs = {}
    for book in verified_books(meta["latin"]):
        if book["book"] in names:
            for ch in book["chapters"]:
                words = [verse_words(v) for v in ch["verses"]]
                docs[book["book"] + ":" + str(ch["chapter"])] = [[w.translate(ENCODE) for w in row] for row in words if row]
    if {key.split(":")[0] for key in docs} != set(names):
        raise ValueError("study books missing")
    folder = CACHE / phase
    folder.mkdir(parents=True, exist_ok=True)
    for case in CASES:
        order = list(docs)
        rng.shuffle(order)
        if case == "random":
            pool = [w for lines in docs.values() for row in lines for w in row]
            rng.shuffle(pool)
        target, gold = {}, {}
        for i, k in enumerate(order):
            label = f"copy-{i}"
            if case == "random":
                target[label] = [[pool.pop() for _ in row] for row in docs[k]]
                continue
            if case == "noisy":
                target[label], links = mutate(docs[k], rng)
            else:
                target[label] = docs[k]
                links = [([j], [j], "same") for j in range(len(docs[k]))]
            gold[k] = {"copy": label, "links": links}
        data = [corpus(docs), corpus(target)]
        (folder / f"{case}.json").write_text(json.dumps(data))
        (folder / f"{case}-key.json").write_text(json.dumps({"input": digest(data), "answers": gold}))


def save(phase, name, data):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / f"{phase}-{name}.json"
    raw = json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n"
    if phase == "final" and path.exists() and path.read_text() != raw:
        raise ValueError("published result changed")
    path.write_text(raw)


def cli(action):
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["dev", "final"])
    action(parser.parse_args().phase)


if __name__ == "__main__":
    cli(prepare)
