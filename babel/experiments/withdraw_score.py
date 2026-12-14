"""Score abstentions as loss of coverage, never as new correct answers."""
import json

from babel.experiments.chain_data import digest
from babel.experiments.repeat_score import evaluate
from babel.experiments.withdraw_data import CACHE, CASES, CONTROLS, FINAL, cli, load, read, save


def delta(before, after, gold):
    old, new = [{(r["left"], r["right"]) for r in rows} for rows in (before, after)]
    if new - old:
        raise ValueError("new assignments during withdrawal")
    correct = set(gold.items())
    removed = old - new
    lost, retracted = len(removed & correct), len(removed - correct)
    n, m = len(old & correct), len(old - correct)
    return {"lost": lost, "retracted": retracted, "changed": len(removed),
            "loss_rate": round(lost / n, 6) if n else None,
            "retraction_rate": round(retracted / m, 6) if m else None,
            "absent_removed": sum(a not in gold for a, b in removed)}


def score(phase):
    locked = read(phase, "predictions")
    key = json.loads((CACHE / phase / "key.json").read_text())
    if digest(load(phase)) != key["input"] or key["input"] != locked["input"]:
        raise ValueError("changed input")
    report = {"predictions": digest(locked), "key": digest(key)}
    for case in CASES if phase != "ja-es" else ("full",):
        entry = locked[case]
        left, right = map(set, entry["ids"])
        if left - key["gold"].keys() or right - set(key["gold"].values()):
            raise ValueError("unknown document")
        gold = {a: b for a, b in key["gold"].items() if a in left and b in right}
        baseline = entry["v57"]
        row = report[case] = {"truth": len(gold), "left": len(left), "right": len(right),
                              "v57": evaluate(baseline, gold, left, right)}
        for method in ("mean", "v58"):
            rows = entry[method]
            row[method] = {**evaluate(rows, gold, left, right), **delta(baseline, rows, gold)}
        print(phase, case, row["v57"]["correct"], row["v57"]["wrong"],
              [(row[k]["retracted"], row[k]["lost"], row[k]["absent_removed"]) for k in ("mean", "v58")])
    save(phase, "report", report)


def verdict(reports):
    def total(case, method, field):
        return sum(reports[p][case][method][field] for p in FINAL)
    errors = total("absent", "v57", "wrong")
    removed = total("absent", "v58", "retracted")
    checks = {
        "absent": errors > 0 and removed >= .30 * errors and total("absent", "v58", "absent_removed") > 0
        and all(reports[p]["absent"]["v58"]["retracted"] > 0 for p in FINAL),
        "safety": all(total(c, "v58", "lost") == 0 for c in ("absent", "full", "partial", "damage")),
        "controls": all(total(c, "v58", "changed") == 0 for c in CONTROLS),
    }
    return {"checks": checks, "passed": all(checks.values()), "errors": errors, "retracted": removed,
            "natural_observed": any(total(c, "v58", "retracted") > 0 for c in ("full", "partial"))}


if __name__ == "__main__":
    cli(score)
