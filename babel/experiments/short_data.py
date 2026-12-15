"""Two unseen pairs, a separate retrospective, and public unlabeled blocks."""
import argparse
import json

from babel.experiments import cross_data, recheck_data, repeat_data
from babel.experiments.chain_data import RESULTS, ROOT, digest

CACHE = ROOT / ".cache/v57"
OUTPUT = ROOT / "results/v57"
SEED = {"dev": 570, "fi-zh": 571, "fr-hu": 572, "ja-es": 573}
FINAL = ("fi-zh", "fr-hu")
BOOKS = {"fi-zh": repeat_data.BOOKS, "fr-hu": [b for b in recheck_data.BOOKS if b not in repeat_data.BOOKS]}
EDITIONS = {
    "fi-zh": [("FinBiblia", "7f74e0a05f016c9472d37ab8dbdb4cc9204d0f85cde7e7a674c11443f821ab21"),
              ("ChiUn", "7bdc5bd1ed6830dd0e898ccbbe28d0aab844900797e8ea028a239a50c3be8fdf")],
    "fr-hu": [("FreBDM1744", "d1e3f2e4bf0af1546ff76388988c7213ff2a6d7ee216ed65c5a08a53f59a7ea9"),
              ("HunKar", "443dc2bcbfdd21f0196e8ebd07a2e127506e86d41a34cfe448d5b93a351e55fa")],
}


def cli(action, phases=SEED):
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=phases)
    action(parser.parse_args().phase)


def prepare(phase):
    prepare_blocks(phase, CACHE, SEED, EDITIONS, BOOKS)


def prepare_blocks(phase, cache, seeds, editions, books):
    if phase == "dev":
        meta = json.loads((RESULTS / "latin-meta.json").read_text())
        sides = [repeat_data.collect(meta[k], meta["books"], phase) for k in ("english", "latin")]
    elif phase == "ja-es":
        sides = [repeat_data.collect(info, repeat_data.BOOKS, "final") for info in repeat_data.EDITIONS]
    else:
        sides = [repeat_data.collect({"url": cross_data.PIN + name + ".json", "sha256": sha}, books[phase], "final")
                 for name, sha in editions[phase]]
    recheck_data.split(sides, seeds[phase], cache / phase, minimum=12, stop=18)


def load(phase):
    return recheck_data.load(phase, CACHE)


def save(phase, name, value, output=OUTPUT):
    # Use the v5.6 overwrite guard for each held-out language pair.
    stage = "dev" if phase == "dev" else "final"
    cross_data.save(stage, name, value, output=output / phase)
    print(digest(value))


def read(phase, name, output=OUTPUT):
    stage = "dev" if phase == "dev" else "final"
    return json.loads((output / phase / f"{stage}-{name}.json").read_text())


if __name__ == "__main__":
    cli(prepare)
