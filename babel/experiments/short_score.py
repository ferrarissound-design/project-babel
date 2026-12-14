"""Separate transition scoring. No tuning or fallback on a held-out pair."""
import json

from babel.experiments.chain_data import digest
from babel.experiments.recheck_data import CASES
from babel.experiments.recheck_score import transitions
from babel.experiments.repeat_score import evaluate
from babel.experiments.short_data import CACHE, FINAL, cli, load, read, save

METHODS = ("v56", "length", "v57")


def score(phase):
    locked = read(phase, "predictions")
    inputs = load(phase)
    key = json.loads((CACHE / phase / "key.json").read_text())
    if key["input"] != locked["input"] or key["input"] != digest(inputs):
        raise ValueError("input mismatch")
    gold = key["gold"]
    ids = [{d["id"] for d in inputs["first-" + s]["documents"]} for s in "LR"]
    if ids != [set(gold), set(gold.values())] or len(ids[0]) != len(ids[1]):
        raise ValueError("invalid gold")
    report = {"truth": len(gold), "key": digest(key), "predictions": digest(locked)}
    for case in CASES if phase != "ja-es" else ("natural",):
        entry = locked[case]
        prior = entry["prior"]
        row = report[case] = {"prior": evaluate(prior, gold, *ids)}
        for method in METHODS:
            after = entry[method]["matches"]
            row[method] = {**evaluate(after, gold, *ids), **transitions(prior, after, gold)}
        print(phase, len(gold), case, row["prior"]["wrong"],
              [(row[m]["corrected"], row[m]["lost"], row[m]["to_held"], row[m]["wrong_to_wrong"]) for m in METHODS])
    save(phase, "report", report)


def verdict(reports):
    def total(case, method, metric):
        return sum(reports[phase][case][method][metric] for phase in FINAL)
    controls = [reports[p][c] for p in FINAL for c in CASES if c.startswith("shuffle")]
    n = sum(r["prior"]["correct"] + r["prior"]["wrong"] for r in controls)
    changes = sum(r["v57"]["changed"] for r in controls)
    loss = sum(r["v57"]["lost"] for r in controls)
    repairs = total("stress", "v57", "corrected")
    errors = total("stress", "prior", "wrong")
    checks = {
        "natural": total("natural", "v57", "corrected") > 0 and total("natural", "v57", "lost") == 0
        and total("natural", "v57", "wrong") < total("natural", "prior", "wrong"),
        "stress": errors > 0 and repairs >= errors / 2 and repairs >= total("stress", "length", "corrected")
        and total("stress", "v57", "lost") == 0,
        "shuffle": changes < .01 * n and loss == 0,
        "missing_replay": all(total(case, "v57", "changed") == 0 for case in ("missing", "replay")),
    }
    return {"checks": checks, "passed": all(checks.values()), "control_count": n, "changes": changes, "lost": loss}


if __name__ == "__main__":
    cli(score)
