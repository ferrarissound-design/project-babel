"""Only score locked predictions against matching keys."""
import json

from babel.experiments.conflict_data import CACHE, FINAL, METHODS, cli, load, read, save
from babel.experiments.context_score import compare


def score(phase):
    key = json.loads((CACHE / phase / "key.json").read_text())
    report = compare(phase, read(phase, "predictions"), key, load(phase), METHODS)
    save(phase, "report", report)


def verdict(reports):
    def total(case, key, method):
        return sum(reports[p][case][method][key] for p in FINAL)

    def retained(old, new, percent):
        return old > 0 and 100 * new >= percent * old

    before = total("random", "local", "v60")
    checks = {
        "random": before > 0 and 10 * total("random", "local", "v61") <= 7 * before,
        "clean": total("clean", "local", "v61") <= total("clean", "local", "v60"),
        "wrong": total("wrong", "local", "v61") <= total("wrong", "local", "v60"),
        "retained": retained(total("swap", "correct", "v60"), total("swap", "correct", "v61"), 97),
        "each": all(retained(s["v60"]["correct"], s["v61"]["correct"], 95) for s in (reports[p]["swap"] for p in FINAL)),
        "coverage": 100 * (total("swap", "held", "v61") - total("swap", "held", "v60")) <= 2 * total("swap", "n", "v60"),
    }
    return {"checks": checks, "passed": all(checks.values())}


if __name__ == "__main__":
    cli(score)
