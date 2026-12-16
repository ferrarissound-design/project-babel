"""Shift a single right-side boundary without changing the sequence of words."""
import re
from unicodedata import normalize

from babel.chain.context_audit import forms
from babel.experiments import confirm_data, context_data, restore_data, short_data
from babel.experiments.chain_data import ROOT

CACHE = ROOT / ".cache/v66"
OUTPUT = ROOT / "results/v66"
SEED = {"dev": 660, "pl-de": 661, "es-sv": 662}
FINAL = ("pl-de", "es-sv")
BOOKS = dict(zip(FINAL, confirm_data.BOOKS.values(), strict=True))
EDITIONS = {
    "pl-de": [("PolUGdanska", "da0e0b1860b210a350e98aecebea25441c2f2624c338c4a92127dfc78cf31365"),
              ("GerElb1905", "c3bc2115750db82fb7c9ab650fcd05e22251d29fbb1c7870db6e81c6a1b54557")],
    "es-sv": [("SpaRV", "94675a8b71785e4468918227b2496f9c7d407be658190e47795bdd5daade953d"),
              ("SweKarlXII1873", "32ace9720b6c0797724f535041c37e0ab8cda68310fee55903d696968e8b37f4")],
}
SHIFTS = ("early", "late")
CONTROLS = ("clean", "swap", "disorder", "wrong", "random")
CASES = SHIFTS + CONTROLS


def eligible(rows):
    sizes = [len(forms(row)) for row in rows]
    return [i for i in range(12, 17) if min(sizes[i:i+2]) >= 5]


def change(case, y, rng, *, fractions=None):
    if case not in SHIFTS:
        return restore_data.change(case, y, rng)
    i = rng.choice(eligible(y))
    a, b = (normalize("NFC", v) for v in y[i:i+2])
    original = len(forms(a))
    fraction = rng.choice(fractions) if fractions else 6
    donor = original if case == "early" else len(forms(b))
    count = max(3, fraction*donor//10)
    cut = original - count if case == "early" else original + count
    joined = a + " " + b
    start = list(re.finditer(r"[^\W\d_]+", joined))[cut].start()
    pair = [joined[:start].rstrip(), joined[start:]]
    if len(forms(pair[0])) != cut or forms(pair[0])+forms(pair[1]) != forms(a)+forms(b):
        raise ValueError("tokenization changed during split")
    return y[:i] + pair + y[i+2:], [i, original]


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
    context_data.prepare_study(phase, CACHE, SEED, EDITIONS, BOOKS, CASES, change, books, eligible)


if __name__ == "__main__":
    cli(prepare)
