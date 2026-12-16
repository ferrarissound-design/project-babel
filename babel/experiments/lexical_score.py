"""Evaluate the locked unmarked predictions and the shuffled-order control."""
import json

from babel.chain.lexical_cut import MODES
from babel.experiments.boundary_data import SHIFTS
from babel.experiments.cut_score import compare, evaluate
from babel.experiments.lexical_data import CACHE, FINAL, cli, load, read, save

METHODS = ("v66", "style", *MODES, "shuffled")


def verdict(reports):
    return compare(reports, FINAL, METHODS, MODES, "style", control="shuffled")


def score(phase):
    key = json.loads((CACHE / phase / "key.json").read_text())
    report = evaluate(read(phase, "predictions"), key, load(phase), methods=METHODS)
    save(phase, "report", report)
    for case in SHIFTS:
        print(phase, case, {m: r["exact"] for m, r in report[case].items()})


if __name__ == "__main__":
    cli(score)
