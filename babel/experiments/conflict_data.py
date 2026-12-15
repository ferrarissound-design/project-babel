"""Independent editions for the swap review. Share v6.0's split and overwrite protection."""
from babel.experiments import context_data, short_data
from babel.experiments.chain_data import ROOT

CACHE = ROOT / ".cache/v61"
OUTPUT = ROOT / "results/v61"
SEED = {"dev": 610, "vi-uk": 611, "hr-ht": 612}
FINAL = ("vi-uk", "hr-ht")
BOOKS = dict(zip(FINAL, context_data.BOOKS.values(), strict=True))
METHODS = ("v60", "local_only", "surroundings_only", "v61")
EDITIONS = {
    "vi-uk": [("Viet", "f5480b28808c4b7f4e393afb39e1c998742815db6cd111438fc500a70f904931"),
              ("UkrOgienko", "1bbf83f61c6926f4bc7aa049201130e0630acf60d1c4677ae39f7dc4d25f878e")],
    "hr-ht": [("CroSaric", "ebb65c628f69fb38b58249fa354543c8114432c450ba751e1fcf30e041229d4c"),
              ("Haitian", "e9f0b6826df335d85894ae94b5c5dc89654d2cf18f43aea61d49f8e3f67ee63d")],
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
    context_data.prepare_study(phase, CACHE, SEED, EDITIONS, BOOKS)


if __name__ == "__main__":
    cli(prepare)
