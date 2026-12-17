"""Keep word boundaries only. Strip typography before both training and corruption."""
from functools import partial

from babel.chain.context_audit import forms
from babel.experiments import boundary_data, confirm_data, context_data, short_data
from babel.experiments.chain_data import ROOT

CACHE = ROOT / ".cache/v68"
OUTPUT = ROOT / "results/v68"
SEED = {"dev": 680, "sl-de": 681, "ceb-fr": 682}
FINAL = ("sl-de", "ceb-fr")
BOOKS = dict(zip(FINAL, confirm_data.BOOKS.values(), strict=True))
EDITIONS = {
    "sl-de": [("SloKJV", "311f8e41675edc4cf43286819faa91cddb6ed3124c3f56a20c951224487ccc27"),
              ("GerSch", "f784c4a5c5842df02aa1ee25d8d6eb2a11c93398b607351f4b5b3c1d7263cc85")],
    "ceb-fr": [("CebPinadayag", "9f94ad535759776c3f191ab60911c4d33148ea24976ef2fb3b76bce1cd9ee88a"),
               ("FreBBB", "d69061b5873419149de67ded5642cfaf6e207a97894df65cbd57abaf3251bc62")],
}


def plain(line):
    return " ".join(forms(line))


def cli(action):
    short_data.cli(action, SEED)


def load(phase):
    return context_data.load(phase, CACHE)


def read(phase, name):
    return short_data.read(phase, name, OUTPUT)


def save(phase, name, data):
    short_data.save(phase, name, data, OUTPUT)


def prepare(phase):
    prepare_unmarked(phase, CACHE, SEED, EDITIONS, BOOKS)


def prepare_unmarked(phase, cache, seed, editions, groups, *, third_books=()):
    books = confirm_data.SECOND_DEV if phase == "dev" else confirm_data.SECOND
    change = partial(boundary_data.change, fractions=(4, 5, 6, 7))
    context_data.prepare_study(phase, cache, seed, editions, groups, boundary_data.CASES,
                               change, books, boundary_data.eligible, normalize_line=plain, third_books=third_books)


if __name__ == "__main__":
    cli(prepare)
