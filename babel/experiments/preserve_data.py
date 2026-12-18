"""Disjoint evaluation books for observed-boundary reviews on unmarked editions."""
from babel.experiments import confirm_data, context_data, lexical_data, short_data
from babel.experiments.chain_data import ROOT

CACHE = ROOT / ".cache/v71"
OUTPUT = ROOT / "results/v71"
SEED = {"dev": 710, "fr-de": 711, "ko-en": 712}
FINAL = ("fr-de", "ko-en")
BOOKS = dict(zip(FINAL, confirm_data.BOOKS.values(), strict=True))
EDITIONS = {
    "fr-de": [("FrePGR", "5cf33630fcef34847ba3da1b940daa462afda4b73c1d7a9e427fef28aede4a89"),
              ("GerGruenewald", "d1762ef209c0d56fe4269858db35c0127db5b16ef905fa274a06347e7927af8b")],
    "ko-en": [("KorHKJV", "ffbc52acaa05287e0613c1efb826855fc11cbf75535d6ee93a6a6604742a97cb"),
              ("BBE", "2396c027cfd1c47c9bb325c5c1ed1b1c125b95ef4c5382ddba4f8e50651f8068")],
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
    books = ["Ps", "Isa", "Jer"] if phase == "dev" else ["Psalms", "Luke", "John", "Acts"]
    lexical_data.prepare_unmarked(phase, CACHE, SEED, EDITIONS, BOOKS, third_books=books)


if __name__ == "__main__":
    cli(prepare)
