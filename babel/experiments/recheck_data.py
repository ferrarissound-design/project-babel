"""Split each anonymous chapter into two disjoint sets of lines before retrieval."""
import json
import random

from babel.experiments import cross_data, repeat_data, witness_data
from babel.experiments.chain_data import RESULTS, ROOT, digest
from babel.experiments.realign_data import cli

CACHE = ROOT / ".cache/v56"
OUTPUT = ROOT / "results/v56"
BOOKS = ([b for b in cross_data.BOOKS if b != "Psalms"] + repeat_data.BOOKS
         + [witness_data.NAMES[n] for n in witness_data.FINAL])
EDITIONS = [
    {"url": cross_data.PIN + "GerElb1871.json", "sha256": "c3b413584f96302f369ca8c069c5b8816de2d93d9371820317daa0f396bf9356"},
    {"url": cross_data.PIN + "RusSynodal.json", "sha256": "5fbf2ff04f3e87d0cc9ee465fd276f3a8727b4688cdbd8988b99312566b4978e"},
]
SEED = {"dev": 560, "final": 561}
CASES = ("natural", "stress", "shuffle1", "shuffle2", "shuffle3", "missing", "replay")


def prepare(phase):
    meta = json.loads((RESULTS / "latin-meta.json").read_text())
    editions, books = (EDITIONS, BOOKS) if phase == "final" else ([meta["english"], meta["latin"]], meta["books"])
    sides = [repeat_data.collect(info, books, phase) for info in editions]
    split(sides, SEED[phase], CACHE / phase, minimum=24, stop=24)


def split(sides, seed, folder, *, minimum, stop):
    keys = sorted(k for k in sides[0].keys() & sides[1].keys() if all(len(s[k]) >= minimum for s in sides))
    rng = random.Random(seed)
    folder.mkdir(exist_ok=True, parents=True)
    ids, inputs = [], {}
    for i, side in enumerate(sides):
        order = keys.copy()
        rng.shuffle(order)
        mapping = {k: f"{'LR'[i]}{pos:04}" for pos, k in enumerate(order)}
        ids.append(mapping)
        for start, group in [(0, "first"), (12, "next")]:
            docs = [{"id": label, "sentences": side[k][start:min(start+12, stop)]} for k, label in mapping.items()]
            name = group + "-" + "LR"[i]
            inputs[name] = {"documents": docs}
            (folder / f"{name}.json").write_text(json.dumps(inputs[name], ensure_ascii=False))
    gold = {ids[0][k]: ids[1][k] for k in keys}
    (folder / "key.json").write_text(json.dumps({"input": digest(inputs), "gold": gold}))


def load(phase, cache=CACHE):
    return {name: json.loads((cache / phase / f"{name}.json").read_text())
            for name in ("first-L", "first-R", "next-L", "next-R")}


def save(phase, name, value):
    cross_data.save(phase, name, value, output=OUTPUT)


if __name__ == "__main__":
    cli(prepare)
