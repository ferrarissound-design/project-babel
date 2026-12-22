"""Score the first answer and the set separately. Every wrong extra incurs a cost."""
import json
from collections import Counter

from babel.chain.alternative_cut import THRESHOLDS
from babel.experiments.alternative_data import CACHE, FINAL, cli, load, read, save
from babel.experiments.alternative_predict import choices
from babel.experiments.boundary_data import CASES, CONTROLS, SHIFTS
from babel.experiments.boundary_score import correct
from babel.experiments.cut_score import evaluate as check_input

METHODS = ("pair", "all", *THRESHOLDS, "shuffle_main", "shuffle_strict")


def evaluate(locked, key, inputs):
    base = check_input(locked, key, inputs, methods=("pair",), baseline="pair")
    report = {k: base[k] for k in ("key", "predictions")}
    keys = ("n", "held", "answered", "single", "double", "first", "included", "won",
            "extra_wrong", "wrong", "candidates")
    for case in CASES:
        report[case] = {m: dict.fromkeys(keys, 0) for m in METHODS}
    for (case, gold, _), row in zip(key["gold"], locked["rows"], strict=True):
        sets = row.get("choices", {})
        if sets != (choices(row["cuts"]) if "cuts" in row else {}):
            raise ValueError("prediction mismatch")
        for mode, stats in report[case].items():
            stats["n"] += 1
            if not sets:
                stats["held"] += 1
                continue
            answers = sets[mode]
            if answers[0] != sets["pair"][0] or not 1 <= len(set(answers)) == len(answers) <= 2:
                raise ValueError("unexpected first answer or size")
            hit = correct(case, gold, row["check"])
            first = hit and answers[0] == gold[1]
            won = hit and gold[1] in answers[1:]
            stats["answered"] += 1
            stats["candidates"] += len(answers)
            stats["single" if len(answers) == 1 else "double"] += 1
            stats["first"] += first
            stats["won"] += won
            stats["included"] += first or won
            stats["extra_wrong"] += len(answers)-1-won
            stats["wrong"] += len(answers)-(first or won)
    for c in CASES:
        for row in report[c].values():
            if (row["answered"], row["first"]) != (base[c]["pair"]["answered"], base[c]["pair"]["exact"]):
                raise ValueError("baseline mismatch")
    return report


def totals(reports, cases=SHIFTS, *, methods=METHODS):
    result = {}
    for method in methods:
        stats = Counter()
        for report in reports.values():
            for case in cases:
                stats.update(report[case][method])
        result[method] = dict(stats)
    return result


def verdict(reports):
    final = {p: reports[p] for p in FINAL}
    stats = totals(final)
    controls = {c: totals(final, [c]) for c in CONTROLS}
    tests, expected = {}, {}
    raw = stats["all"]
    for mode in THRESHOLDS:
        trial, shuffled = stats[mode], stats["shuffle_"+mode]
        n, w = trial["double"], trial["won"]
        expected[mode] = round(n*raw["won"]/raw["double"], 4) if raw["double"] else None
        tests[mode] = {
            "fixed": all((r[c][mode]["answered"], r[c][mode]["first"]) ==
                         (r[c]["pair"]["answered"], r[c]["pair"]["first"]) for r in final.values() for c in CASES),
            "coverage": 100*w >= 5*trial["n"] > 0,
            "both": all(sum(r[c][mode]["won"] for c in SHIFTS) > 0 for r in final.values()),
            "size": 100*n <= 35*trial["answered"],
            "precision": 100*w >= 40*n > 0,
            "lift": 100*(w*raw["double"]-n*raw["won"]) >= 5*n*raw["double"] > 0,
            "shuffle": w*shuffled["double"] > n*shuffled["won"],
            "controls": all(100*v[mode]["double"] <= v[mode]["n"] for v in controls.values()),
        }
    passed = [m for m, gates in tests.items() if all(gates.values())]
    selected = max(passed, key=lambda m: (stats[m]["included"], THRESHOLDS[m]), default=None)
    return {"totals": stats, "controls": controls, "tests": tests, "random_expected_hits": expected, "selected": selected}


def score(phase):
    key = json.loads((CACHE / phase / "key.json").read_text())
    report = evaluate(read(phase, "predictions"), key, load(phase))
    save(phase, "report", report)
    for mode, row in totals({phase: report}).items():
        print(mode, row)


if __name__ == "__main__":
    cli(score)
