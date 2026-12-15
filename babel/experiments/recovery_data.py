"""Held-out language pairs and an intact-prefix control for missed swaps."""
from babel.experiments import context_data, short_data
from babel.experiments.chain_data import ROOT

CACHE = ROOT / ".cache/v62"
OUTPUT = ROOT / "results/v62"
SEED = {"dev": 620, "pt-mg": 621, "sq-sl": 622}
FINAL = ("pt-mg", "sq-sl")
BOOKS = dict(zip(FINAL, context_data.BOOKS.values(), strict=True))
CASES = (*context_data.CASES, "rotate")
METHODS = ("v61", "gain", "mutual", "v62")
EDITIONS = {
    "pt-mg": [("PorBLivre", "21b726be1a30abf1bb41dbf06c4bfceda258d5d5f667778713c1803d2dd16f7a"),
              ("Mg1865", "372ecb1fc2543a41c72f929466f19c311b2fa7f181cfd9924c7aa27f3c9a3011")],
    "sq-sl": [("Alb", "1a0d208c6e20bdb4d110eff8c07c231589b2f622b8005f4e9ca7650a98a24111"),
              ("SloChraska", "58042aba43d1df3971508a5a7bab977a3dacca432dc616325e734a8d51ba7457")],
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
    context_data.prepare_study(phase, CACHE, SEED, EDITIONS, BOOKS, CASES)


if __name__ == "__main__":
    cli(prepare)
