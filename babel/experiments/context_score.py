"""Exact swap localization, paired gains and errors by condition."""
import json

from babel.experiments.chain_data import digest
from babel.experiments.context_data import CACHE, CASES, FINAL, METHODS, cli, load, read, save


def assess(events, method, baseline="v59"):
    counts = dict.fromkeys(("n", "correct", "wrong", "held", "new_correct", "lost", "local", "mismatch"), 0)
    for gold, rows in events:
        label = rows[method][0]
        counts["n"] += 1
        counts["held"] += label == "held"
        counts["local"] += label == "swap"
        counts["mismatch"] += label == "wrong"
        if gold[0] not in ("random", "rotate"):
            prior = rows[baseline][:2] == gold[:2]
            hit = rows[method][:2] == gold[:2]
            counts["correct"] += hit
            counts["wrong"] += not hit and label != "held"
            counts["new_correct"] += hit and not prior
            counts["lost"] += prior and not hit
    return counts


def score(phase):
    locked = read(phase, "predictions")
    key = json.loads((CACHE / phase / "key.json").read_text())
    report = compare(phase, locked, key, load(phase), METHODS)
    save(phase, "report", report)


def compare(phase, locked, key, inputs, methods, cases=CASES):
    if key["input"] != locked["input"] or key["input"] != digest(inputs):
        raise ValueError("input mismatch")
    gold = key["gold"]
    if any(len(locked[m]) != len(gold) for m in methods):
        raise ValueError("incomplete predictions")
    report = {"key": digest(key), "predictions": digest(locked)}
    for case in (*cases, "near"):
        events = [(g, {m: locked[m][i] for m in methods}) for i, g in enumerate(gold)
                  if (g[2] if case == "near" else g[0] == case)]
        row = report[case] = {m: assess(events, m, methods[0]) for m in methods}
        print(phase, case, len(events), [(row[m]["correct"], row[m]["wrong"], row[m]["local"]) for m in methods])
    return report


def verdict(reports):
    def total(case, field, method="v60"):
        return sum(reports[p][case][method][field] for p in FINAL)
    checks = {
        "increase": total("swap", "correct") - total("swap", "correct", "v59") >= .10 * total("swap", "n"),
        "both": all(reports[p]["swap"]["v60"]["correct"] > reports[p]["swap"]["v59"]["correct"] for p in FINAL),
        "near": total("near", "correct") > total("near", "correct", "v59"),
        "errors": total("swap", "wrong") < total("swap", "wrong", "v59"),
        "controls": all(total(c, "local") < .05 * total(c, "n") for c in ("clean", "wrong", "random")),
        "mismatch": total("wrong", "correct") >= total("wrong", "correct", "v59"),
    }
    return {"checks": checks, "passed": all(checks.values()), "order_gain": total("swap", "correct") - total("swap", "correct", "unordered")}


if __name__ == "__main__":
    cli(score)
