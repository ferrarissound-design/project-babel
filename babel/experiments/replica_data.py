"""Disjoint evaluation books for replicated endpoints on unmarked editions."""
from babel.experiments import confirm_data, context_data, lexical_data, short_data
from babel.experiments.chain_data import ROOT

CACHE = ROOT / ".cache/v69"
OUTPUT = ROOT / "results/v69"
SEED = {"dev": 690, "sr-de": 691, "nl-es": 692}
FINAL = ("sr-de", "nl-es")
BOOKS = dict(zip(FINAL, confirm_data.BOOKS.values(), strict=True))
EDITIONS = {
    "sr-de": [("SrKDIjekav", "0f67b8572062b980171ba6b0dfda49bfee075b5dd3f1753d5ebed4136b3b2834"),
              ("GerTextbibel", "bcf6ffc368875ad5dd5dfe25ad094dc0c71076c85eb9067309720b71309ba615")],
    "nl-es": [("DutSVVA", "8e74116f9fd99f48525ce33c43cd70c7ade539bc4a7f73327af89a6e2ca716e5"),
              ("SpaPlatense", "37e16ce62e52d26cfe3c02c2832c1a494f08ae972ed433eeec3d2ae9a0e0f7ad")],
}


def cli(action):
    short_data.cli(action, SEED)


def load(phase):
    return context_data.load(phase, CACHE)


def read(phase, name):
    return short_data.read(phase, name, OUTPUT)


def save(phase, name, data):
    short_data.save(phase, name, data, OUTPUT)


def prepare(phase):
    lexical_data.prepare_unmarked(phase, CACHE, SEED, EDITIONS, BOOKS)


if __name__ == "__main__":
    cli(prepare)
