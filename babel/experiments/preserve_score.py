"""Paired safety/coverage comparison of reversible holds on cut proposals."""
import json

from babel.chain.preserve_cut import THRESHOLDS
from babel.experiments.alternative_score import totals as aggregate
from babel.experiments.boundary_data import CASES, CONTROLS, SHIFTS
from babel.experiments.cut_score import evaluate as check_input
from babel.experiments.cut_score import metrics, offset
from babel.experiments.preserve_data import CACHE, FINAL, cli, load, read, save
from babel.experiments.preserve_predict import decisions

METHODS = ("pair", *THRESHOLDS, *("shuffle_"+m for m in THRESHOLDS))


def totals(reports, cases=SHIFTS):
    return aggregate(reports, cases, methods=METHODS)


def evaluate(locked, key, inputs, *, methods=METHODS, decide=decisions):
    base = check_input(locked, key, inputs, methods=("pair",), baseline="pair", track_far=True)
    report = {k: base[k] for k in ("key", "predictions")}
    events = {c: [] for c in CASES}
    for (case, gold, _), row in zip(key["gold"], locked["rows"], strict=True):
        if (offset(row, "pair") is not None) != ("decisions" in row):
            raise ValueError("changed eligibility")
        if "decisions" in row and row["decisions"] != decide(row["cuts"]):
            raise ValueError("changed prediction")
        events[case].append((case, gold, row))
    for c in CASES:
        old = base[c]["pair"]
        report[c] = {}
        for mode in methods:
            kept = [e for e in events[c] if e[2].get("decisions", {}).get(mode) is not None]
            stats = metrics(kept, "pair", baseline="pair", track_far=True)
            row = {k: stats[k] for k in ("answered", "correct", "exact", "near", "far")}
            lost = old["exact"] - row["exact"]
            held = old["answered"] - row["answered"]
            row.update(n=old["n"], held=old["n"]-row["answered"], suspended=held, lost=lost, prevented=held-lost)
            report[c][mode] = row
    return report


def verdict(reports, phases=FINAL):
    final = {p: reports[p] for p in phases}
    stats = totals(final)
    groups = [totals({p: r}) for p, r in final.items()]
    controls = {c: totals(final, [c]) for c in CONTROLS}
    clean = controls["clean"]
    tests = {}
    for m in THRESHOLDS:
        tests[m] = retention(m, stats, groups, controls)
        tests[m]["shuffled"] = clean[m]["answered"] < clean["shuffle_"+m]["answered"]
    selected = select(tests, stats, clean)
    return {"totals": stats, "controls": controls, "tests": tests, "selected": selected}


def retention(m, stats, groups, controls):
    clean = controls["clean"]
    reduced = clean["pair"]["answered"] - clean[m]["answered"]
    return {
        "clean": reduced >= 3 and 100*reduced >= 30*clean["pair"]["answered"],
        "controls": all(r[m]["answered"] <= r["pair"]["answered"] for r in controls.values()),
        "exact": 100*stats[m]["exact"] >= 98*stats["pair"]["exact"] > 0,
        "balance": stats[m]["lost"] < reduced,
        "answers": all(100*g[m]["answered"] >= 90*g["pair"]["answered"] > 0 for g in groups),
        "near": all(100*g[m]["near"] >= 90*g["pair"]["near"] > 0 for g in groups),
    }


def select(tests, stats, clean):
    passed = [m for m, gates in tests.items() if all(gates.values())]
    return max(passed, key=lambda m: (-clean[m]["answered"], stats[m]["exact"],
                                         stats[m]["answered"], m == "first"), default=None)


def score(phase):
    key = json.loads((CACHE / phase / "key.json").read_text())
    report = evaluate(read(phase, "predictions"), key, load(phase))
    save(phase, "report", report)
    for mode, row in totals({phase: report}).items():
        print(mode, row, "clean", report["clean"][mode]["answered"])


if __name__ == "__main__":
    cli(score)
