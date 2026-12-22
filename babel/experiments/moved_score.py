"""Count both correct and incorrect reversals of the v7.2 first-position hold."""
import json

from babel.chain.moved_words import MODES, decisions
from babel.experiments import preserve_score
from babel.experiments.alternative_score import totals as aggregate
from babel.experiments.boundary_data import CONTROLS, SHIFTS
from babel.experiments.boundary_score import correct
from babel.experiments.moved_data import CACHE, FINAL, cli, load, read, save

METHODS = ("pair", "first", *MODES, "alone", *("rotate_"+m for m in (*MODES, "alone")))
CHANGES = ("restored_exact", "restored_wrong", "held_exact", "held_wrong", "clean_added", "clean_removed")


def totals(reports, cases=SHIFTS):
    return aggregate(reports, cases, methods=METHODS)


def evaluate(locked, key, inputs):
    report = preserve_score.evaluate(locked, key, inputs, methods=METHODS, decide=decisions)
    articles = key["articles"]
    ids = [item for group in articles.values() for item in group]
    if set(articles) != set("ABCD") | {"test"} or len(set(ids)) != len(ids):
        raise ValueError("article reuse")
    if len(articles["test"]) != report["clean"]["pair"]["n"]:
        raise ValueError("unexpected article count")
    report["articles"] = {k: len(v) for k, v in articles.items()}
    changes = report["changes"] = {m: dict.fromkeys(CHANGES, 0) for m in METHODS}
    for (case, gold, _), row in zip(key["gold"], locked["rows"], strict=True):
        if "cuts" not in row or case not in (*SHIFTS, "clean"):
            continue
        result = row["decisions"]
        exact = correct(case, gold, row["check"]) and gold[1] == result["pair"]
        for method, cut in result.items():
            if cut == result["first"]:
                continue
            if case == "clean":
                category = "clean_removed" if cut is None else "clean_added"
            else:
                category = ("held_" if cut is None else "restored_") + ("exact" if exact else "wrong")
            changes[method][category] += 1
    return report


def verdict(reports):
    groups = [totals({p: reports[p]}) for p in FINAL]
    final = {p: reports[p] for p in FINAL}
    stats = totals(final)
    controls = {c: totals(final, [c]) for c in CONTROLS}
    changes = totals(final, ["changes"])
    clean = controls["clean"]
    tests = {}
    for m in MODES:
        tests[m] = {
            **preserve_score.retention(m, stats, groups, controls),
            "clean_vs_first": clean[m]["answered"] <= clean["first"]["answered"],
            "exact_vs_first": stats[m]["exact"] > stats["first"]["exact"],
            "rotated": stats[m]["exact"] > stats["rotate_"+m]["exact"],
        }
    passed = [m for m, criteria in tests.items() if all(criteria.values())]
    selected = max(passed, key=lambda m: (stats[m]["exact"], -clean[m]["answered"], m == "joint"), default=None)
    return {"totals": stats, "changes": changes, "controls": controls, "tests": tests, "selected": selected}


def score(phase):
    key = json.loads((CACHE/phase/"key.json").read_text())
    report = evaluate(read(phase, "predictions"), key, load(phase))
    save(phase, "report", report)
    print(phase, {k: (r["answered"], r["exact"], report["clean"][k]["answered"])
                  for k, r in totals({phase: report}).items()})


if __name__ == "__main__":
    cli(score)
