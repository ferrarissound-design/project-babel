"""Variable displacements on separate editions, with the v6.6 blind split."""
from functools import partial

from babel.experiments import boundary_data, confirm_data, context_data, short_data
from babel.experiments.chain_data import ROOT

CACHE = ROOT / ".cache/v67"
OUTPUT = ROOT / "results/v67"
SEED = {"dev": 670, "cs-fr": 671, "fi-pt": 672}
FINAL = ("cs-fr", "fi-pt")
BOOKS = dict(zip(FINAL, confirm_data.BOOKS.values(), strict=True))
EDITIONS = {
    "cs-fr": [("CzeCSP", "1defccd7d66a6ec530f9fae42b1ffcf69b4edea5cf751e6f5db35ec9f9fd424b"),
              ("FreJND", "ce296c9bd8b397d5e5aae1595f504fa88b9abd077a3f810bb90662301ed756d7")],
    "fi-pt": [("FinSTLK2017", "f221941af5716278012745ca99262562e34f722ce6680c2256d025dbc9c193e0"),
              ("PorNVA", "636555248a52398aa138015fa02e459f7dc30a38120ce636f6f1fb70550db04f")],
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
    books = confirm_data.SECOND_DEV if phase == "dev" else confirm_data.SECOND
    change = partial(boundary_data.change, fractions=(4, 5, 6, 7))
    context_data.prepare_study(phase, CACHE, SEED, EDITIONS, BOOKS, boundary_data.CASES,
                               change, books, boundary_data.eligible)


if __name__ == "__main__":
    cli(prepare)
