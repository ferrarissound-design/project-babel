"""Freeze disjoint primary, secondary and test books before inferring placements."""
from babel.experiments import block_data, context_data, restore_data, short_data
from babel.experiments.chain_data import ROOT

CACHE = ROOT / ".cache/v65"
OUTPUT = ROOT / "results/v65"
SEED = {"dev": 650, "de-fr": 651, "fi-nl": 652}
FINAL = ("de-fr", "fi-nl")
SECOND_DEV = "Lev Josh Judg Ruth 1Sam 2Sam 1Kgs 2Kgs 1Chr 2Chr".split()
SECOND = ["Leviticus", "Joshua", "Judges", "Ruth", "I Samuel", "II Samuel", "I Kings", "II Kings",
          "I Chronicles", "II Chronicles"]
BOOKS = {phase: [name for name in group if name not in SECOND]
         for phase, group in zip(FINAL, block_data.BOOKS.values(), strict=True)}
EDITIONS = {
    "de-fr": [("GerMenge", "de8be8743f521d535966f075577fcfb5b815c63c9e141c06179ca33cd9016b09"),
              ("FreCrampon", "c954a81dfbc0c9b874ef7b069eb0473e36150b721515dd503b17b4972075d628")],
    "fi-nl": [("FinPR", "0f9b2494e5163bafb1003ede657513608f8deaaa690f2d8bf266f29b023f1355"),
              ("NlCanisius1939", "7e8d7fed2adf8aafb0dd4278009f48bbf8c902f99666752876511faf716c91aa")],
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
    context_data.prepare_study(phase, CACHE, SEED, EDITIONS, BOOKS, block_data.CASES,
                               extra_case=restore_data.change, second_books=SECOND_DEV if phase == "dev" else SECOND)


if __name__ == "__main__":
    cli(prepare)
