"""Score changes relative to the deployed v6.8 pair check, including large errors."""
import json

from babel.chain.replicated_cut import LIMITS
from babel.experiments.boundary_data import SHIFTS
from babel.experiments.cut_score import compare, evaluate
from babel.experiments.replica_data import CACHE, FINAL, cli, load, read, save

METHODS = ("pair", "joint", "limited", *LIMITS, "shuffled")


def verdict(reports):
    return compare(reports, FINAL, METHODS, LIMITS, "pair", control="shuffled")


def score(phase):
    key = json.loads((CACHE / phase / "key.json").read_text())
    report = evaluate(read(phase, "predictions"), key, load(phase), methods=METHODS, baseline="pair", track_far=True)
    save(phase, "report", report)
    for case in SHIFTS:
        print(phase, case, {m: (r["exact"], r["near"], r["far"]) for m, r in report[case].items()})


if __name__ == "__main__":
    cli(score)
