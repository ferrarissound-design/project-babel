"""Separate exact interval recovery from coarse classification of disorder."""
import json

from babel.experiments.block_data import CACHE, CASES, FINAL, METHODS, cli, load, read, save
from babel.experiments.chain_data import digest
from babel.experiments.context_score import assess


def target(case, pos):
    return ["block", [12, 6, 2]] if case == "rotate" else [case, pos]


def evaluate(locked, key, inputs):
    if key["input"] != locked["input"] or key["input"] != digest(inputs):
        raise ValueError("input mismatch")
    gold = key["gold"]
    if any(len(locked[m]) != len(gold) for m in METHODS) or len(inputs["pairs"]) != len(gold):
        raise ValueError("incomplete predictions")
    report = {"key": digest(key), "predictions": digest(locked)}
    for case in CASES:
        events = [(target(c, pos), {m: locked[m][i] for m in METHODS}) for i, (c, pos, _) in enumerate(gold) if c == case]
        metrics = report[case] = {}
        for m in METHODS:
            row = metrics[m] = assess(events, m, "v62")
            for kind in ("block", "disorder"):
                row[kind] = sum(answers[m][0] == kind for _, answers in events)
            row["edits"] = row["local"] + row["block"] + row["disorder"]
    return report


def score(phase):
    key = json.loads((CACHE / phase / "key.json").read_text())
    report = evaluate(read(phase, "predictions"), key, load(phase))
    for case in CASES:
        print(phase, case, [[report[case][m][f] for f in ("n", "correct", "wrong", "held", "local", "block", "disorder")] for m in METHODS])
    save(phase, "report", report)


def verdict(reports, candidate):
    def total(case, metric, method=candidate):
        return sum(reports[p][case][method][metric] for p in FINAL)

    before = total("rotate", "local", "v62")
    old_hits = total("swap", "correct", "v62")
    checks = {
        "both": all(reports[p]["block"][candidate]["correct"] > reports[p]["block"]["v62"]["correct"] for p in FINAL),
        "rotate_swaps": before > 0 and 2 * total("rotate", "local") <= before,
        "retained": old_hits > 0 and 100 * total("swap", "lost") <= 2 * old_hits,
        "specificity": 10 * total("disorder", "block") <= total("disorder", "n"),
    }
    for case in ("block", "rotate"):
        checks[case] = 5 * total(case, "correct") >= 2 * total(case, "n") > 0
    for case in ("clean", "wrong", "random"):
        checks[case] = 100 * (total(case, "edits") - total(case, "edits", "v62")) <= total(case, "n")
    return {"checks": checks, "passed": all(checks.values())}


if __name__ == "__main__":
    cli(score)
