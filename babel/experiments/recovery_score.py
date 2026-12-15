"""Measure false alarms and exact locations recovered from an initial clean verdict."""
import json

from babel.experiments.context_score import compare
from babel.experiments.recovery_data import CACHE, CASES, FINAL, METHODS, cli, load, read, save


def evaluate(phase, locked, key):
    report = compare(phase, locked, key, load(phase), METHODS, CASES)
    for case in (*CASES, "near"):
        ids = [i for i, (c, pos, near) in enumerate(key["gold"])
               if (near if case == "near" else c == case) and locked["v61"][i][0] == "clean"]
        for m in METHODS:
            row = report[case][m]
            row["searched"] = len(ids)
            row["added"] = sum(locked[m][i][0] == "swap" for i in ids)
    return report


def score(phase):
    key = json.loads((CACHE / phase / "key.json").read_text())
    save(phase, "report", evaluate(phase, read(phase, "predictions"), key))


def verdict(reports):
    def total(case, field, method="v62"):
        return sum(reports[p][case][method][field] for p in FINAL)

    def increase(case, key):
        return total(case, key) - total(case, key, "v61")

    checks = {
        "both": all(reports[p]["swap"]["v62"]["correct"] > reports[p]["swap"]["v61"]["correct"] for p in FINAL),
        "gain": 100 * increase("swap", "correct") >= 2 * total("swap", "n"),
        "near": increase("near", "correct") > 0,
        "retained": total("swap", "lost") == 0 and increase("swap", "held") <= 0,
        "precision": total("swap", "added") > 0 and 10 * total("swap", "new_correct") >= 9 * total("swap", "added"),
    }
    for case in ("clean", "wrong", "random", "rotate"):
        checks[case] = 200 * increase(case, "local") <= total(case, "n")
    return {"checks": checks, "passed": all(checks.values())}


if __name__ == "__main__":
    cli(score)
