"""Generate anonymous study collections and separately stored scoring keys."""
import json
import random

from babel.experiments import recheck_data, short_data
from babel.experiments.chain_data import ROOT

CACHE = ROOT / ".cache/v58"
OUTPUT = ROOT / "results/v58"
SEED = {"dev": 580, "nl-sv": 581, "mi-pl": 582, "ja-es": short_data.SEED["ja-es"]}
FINAL = ("nl-sv", "mi-pl")
BOOKS = dict(zip(FINAL, (short_data.BOOKS[k] for k in short_data.FINAL), strict=True))
EDITIONS = {
    "nl-sv": [("DutSVV", "3e26f268bfceb22ac99863f369351fc6c9c5fec3132a5d456fc005f705e73f4f"),
              ("Swe1917", "beb36627021eaa6a05fdcbdecd37e880eab534305f780a8a88417dff0248f035")],
    "mi-pl": [("Maori", "80ac24be319bf336008e870f4b7b9c506a2c243f15cebcfc892e26842541fdfc"),
              ("PolGdanska", "fd5e97a1cdb856944bffff1a31fc755b124e7bc7c23a2a31bac36831cf5577b6")],
}
CONTROLS = ("shuffle1", "shuffle2", "shuffle3", "missing", "replay")
CASES = ("full", "partial", "absent", "damage", *CONTROLS)


def cli(action):
    short_data.cli(action, SEED)


def subset(data, excluded):
    return {name: {"documents": [d for d in value["documents"] if d["id"] not in excluded[name[-1]]]}
            for name, value in data.items()}


def prepare(phase):
    short_data.prepare_blocks(phase, CACHE, SEED, EDITIONS, BOOKS)
    folder = CACHE / phase
    if phase == "ja-es":
        return
    gold = json.loads((folder / "key.json").read_text())["gold"]
    order = sorted(gold)
    random.Random(SEED[phase]).shuffle(order)
    n = len(order) // 5
    partial = subset(load(phase), {"L": set(order[:n]), "R": {gold[k] for k in order[n:2*n]}})
    (folder / "partial.json").write_text(json.dumps(partial, ensure_ascii=False))


def load(phase):
    return recheck_data.load(phase, CACHE)


def save(phase, name, value):
    short_data.save(phase, name, value, OUTPUT)


def read(phase, name):
    return short_data.read(phase, name, OUTPUT)


if __name__ == "__main__":
    cli(prepare)
