"""Disjoint evaluation books for two-candidate cut reviews on unmarked editions."""
from babel.experiments import confirm_data, context_data, lexical_data, short_data
from babel.experiments.chain_data import ROOT

CACHE = ROOT / ".cache/v70"
OUTPUT = ROOT / "results/v70"
SEED = {"dev": 700, "cu-de": 701, "sv-en": 702}
FINAL = ("cu-de", "sv-en")
BOOKS = dict(zip(FINAL, confirm_data.BOOKS.values(), strict=True))
EDITIONS = {
    "cu-de": [("CSlElizabeth", "b5e2444d93a128d9aaf6f135211a64bac86c82344ef19835a623ebde85f7cb89"),
              ("GerZurcher", "fa4f0724d51464604a60a5291290ca9ce8a3845c95cece424bcb75e21d9f1fc8")],
    "sv-en": [("SweKarlXII", "f29b23fd0c7440c08e3b4ff73d08245a1610fea836cff0fed771ec5355ed572f"),
              ("ASV", "602445e22c280a682ac4c489117ead179271f5ee50a78ee4531b249c71e7ce99")],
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
