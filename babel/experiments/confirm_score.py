"""Join frozen predictions to isolated keys and count gains and losses separately."""
import json
from collections import Counter

from babel.experiments.block_data import CASES
from babel.experiments.chain_data import digest
from babel.experiments.confirm_data import CACHE, FINAL, cli, load, read, save
from babel.experiments.restore_score import placements

METHODS = ("v64", "existing", "v65", "shuffled")
CONTROLS = tuple(c for c in CASES if c != "disorder")


def positions(row, method):
    return row.get(method, {}).get("original_positions", [None]*6)


def outcome(order, gold):
    if not any(v is not None for v in order):
        return "none"
    if None in order:
        return "partial"
    return "exact" if order == gold else "incorrect"


def evaluate(locked, key, inputs):
    if key["input"] != locked["input"] or key["input"] != digest(inputs):
        raise ValueError("input mismatch")
    if len(locked["rows"]) != len(inputs["pairs"]):
        raise ValueError("incomplete predictions")
    report = {"key": digest(key), "predictions": digest(locked), "controls": {}}
    records = list(zip(key["gold"], locked["rows"], strict=True))
    target = [(pos, r) for (c, pos, _), r in records if c == "disorder"]
    if not target or len(target)*len(CASES) != len(records):
        raise ValueError("incomplete study")
    for c in CONTROLS:
        rows = [r for (case, _, _), r in records if case == c]
        if len(rows) != len(target):
            raise ValueError("missing control")
        report["controls"][c] = {m: sum(any(v is not None for v in positions(r, m)) for r in rows) for m in METHODS}
    for m in METHODS:
        report[m] = placements([(gold, {"selective": row.get(m, {})}) for gold, row in target], "selective")
    transitions, changes = Counter(), Counter()
    for gold, row in target:
        before, after = [positions(row, m) for m in ("v64", "v65")]
        transitions[outcome(before, gold)+"_"+outcome(after, gold)] += 1
        for a, b, correct in zip(before, after, gold, strict=True):
            if a != b:
                change = "added" if a is None else "withdrawn"
                changes[change + ("_right" if correct in (a, b) else "_wrong")] += 1
    report.update(transitions=dict(transitions), changes=dict(changes))
    return report


def verdict(reports):
    totals = {m: {k: sum(reports[p][m][k] for p in FINAL) for k in reports[FINAL[0]][m]} for m in METHODS}
    old, new = totals["v64"], totals["v65"]
    checks = {
        "two_points": 100*(new["exact"]-old["exact"]) >= 2*new["n"] > 0,
        "both": all(reports[p]["v65"]["exact"] > reports[p]["v64"]["exact"] for p in FINAL),
        "incorrect": new["incorrect"] <= old["incorrect"],
        "row_errors": new["placed"]-new["right"] <= old["placed"]-old["right"],
        "shuffled_reference": new["exact"] > totals["shuffled"]["exact"],
    }
    for c in CONTROLS:
        checks[c] = sum(reports[p]["controls"][c]["v65"]-reports[p]["controls"][c]["v64"] for p in FINAL) <= 0
    return {"totals": totals, "checks": checks, "passed": all(checks.values())}


def score(phase):
    key = json.loads((CACHE / phase / "key.json").read_text())
    report = evaluate(read(phase, "predictions"), key, load(phase))
    print(phase, report)
    save(phase, "report", report)


if __name__ == "__main__":
    cli(score)
