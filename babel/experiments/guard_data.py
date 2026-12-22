"""A fifth set of articles, with all v7.3 and v7.4 articles excluded."""
import json

from babel.experiments import context_data, local_data, moved_data, short_data
from babel.experiments.chain_data import ROOT

CACHE = ROOT / ".cache/v75"
OUTPUT = ROOT / "results/v75"
FINAL = ("en-ru", "en-fr", "en-es")
ORDER = ("en-ru", "en-it", "en-fr", "en-es")
SEED = {p: i for i, p in enumerate(("en-it", *FINAL), 750)}


def cli(action):
    short_data.cli(action, SEED)


def load(phase):
    return context_data.load(phase, CACHE)


def read(phase, name):
    return short_data.read(moved_data.stage(phase), name, OUTPUT)


def save(phase, name, value):
    short_data.save(moved_data.stage(phase), name, value, OUTPUT)


def previous():
    return {f"{path.name}-{p}": group for path in (moved_data.OUTPUT, local_data.OUTPUT)
            for p, group in json.loads((path/"partitions.json").read_text()).items()}


def prepare(phase):
    used = {item for group in previous().values() for ids in group.values() for item in ids}
    moved_data.prepare(phase, previous=used, cache=CACHE, seeds=SEED, limit=400 if phase in FINAL else 90,
                       order=ORDER, fifth=True)


if __name__ == "__main__":
    cli(prepare)
