"""Hold out every Global Voices article used by the v7.3 study."""
import json

from babel.experiments import context_data, moved_data, short_data
from babel.experiments.chain_data import ROOT

CACHE = ROOT / ".cache/v74"
OUTPUT = ROOT / "results/v74"
FINAL = moved_data.FINAL
SEED = {p: i for i, p in enumerate(("en-it", *FINAL), 740)}


def cli(action):
    short_data.cli(action, SEED)


def load(phase):
    return context_data.load(phase, CACHE)


def read(phase, name):
    return short_data.read(moved_data.stage(phase), name, OUTPUT)


def save(phase, name, value):
    short_data.save(moved_data.stage(phase), name, value, OUTPUT)


def previous():
    return json.loads((moved_data.OUTPUT/"partitions.json").read_text())


def prepare(phase):
    used = {item for group in previous().values() for ids in group.values() for item in ids}
    moved_data.prepare(phase, previous=used, cache=CACHE, seeds=SEED, limit=480 if phase in FINAL else 120)


if __name__ == "__main__":
    cli(prepare)
