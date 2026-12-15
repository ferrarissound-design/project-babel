"""Paired evaluation of exact offsets on the same detected pairs and directions."""
import json

from babel.chain.cut import MODES
from babel.experiments.boundary_data import CASES, CONTROLS, SHIFTS
from babel.experiments.boundary_score import accepted, correct
from babel.experiments.chain_data import digest
from babel.experiments.cut_data import CACHE, FINAL, cli, load, read, save

METHODS = ("v66", *MODES)


def offset(row, mode):
    if not accepted(row, "both"):
        return None
    return row["check"]["cut"] if mode == "v66" else row["cuts"][mode]["cut"]


def metrics(events, mode):
    stats = dict.fromkeys(("n", "answered", "correct", "exact", "near", "won", "lost", "veto", "changed"), 0)
    for case, gold, row in events:
        stats["n"] += 1
        cut = offset(row, mode)
        if cut is None:
            continue
        stats["answered"] += 1
        old = row["check"]["cut"]
        stats["changed"] += cut != old
        if mode != "v66":
            stats["veto"] += row["cuts"][mode]["candidate"] != cut
        if correct(case, gold, row["check"]):
            stats["correct"] += 1
            stats["exact"] += cut == gold[1]
            stats["near"] += abs(cut-gold[1]) <= 2
            stats["won"] += old != gold[1] and cut == gold[1]
            stats["lost"] += old == gold[1] and cut != gold[1]
    return stats


def evaluate(locked, key, inputs):
    if locked["input"] != key["input"] or digest(inputs) != key["input"]:
        raise ValueError("input mismatch")
    if len(locked["rows"]) != len(inputs["pairs"]):
        raise ValueError("incomplete predictions")
    events = [(case, gold, row) for (case, gold, _), row in zip(key["gold"], locked["rows"], strict=True)]
    report = {"predictions": digest(locked), "key": digest(key)}
    for c in CASES:
        rows = [e for e in events if e[0] == c]
        if not rows or len(rows)*len(CASES) != len(events):
            raise ValueError("incomplete condition")
        report[c] = {mode: metrics(rows, mode) for mode in METHODS}
    return report


def verdict(reports):
    def totals(mode, phases=FINAL):
        return {k: sum(reports[p][case][mode][k] for p in phases for case in SHIFTS)
                for k in reports[FINAL[0]][SHIFTS[0]][mode]}

    summary = {mode: totals(mode) for mode in METHODS}
    old = summary["v66"]
    tests = {}
    for mode in MODES:
        new = summary[mode]
        tests[mode] = {
            "three_points": 100*(new["exact"]-old["exact"]) >= 3*old["n"] > 0,
            "both_pairs": all(totals(mode, [p])["exact"] > totals("v66", [p])["exact"] for p in FINAL),
            "near": new["near"] >= old["near"],
            "fixed": all(reports[p][c][mode][k] == reports[p][c]["v66"][k]
                         for p in FINAL for c in SHIFTS for k in ("answered", "correct")),
            "controls": all(reports[p][c][mode]["answered"] == reports[p][c]["v66"]["answered"]
                            for p in FINAL for c in CONTROLS),
        }
    passed = [mode for mode in MODES if all(tests[mode].values())]
    return {"totals": summary, "tests": tests, "selected": max(passed, key=lambda m: summary[m]["exact"], default=None)}


def score(phase):
    key = json.loads((CACHE / phase / "key.json").read_text())
    report = evaluate(read(phase, "predictions"), key, load(phase))
    save(phase, "report", report)
    for case in SHIFTS:
        print(phase, case, report[case])


if __name__ == "__main__":
    cli(score)
