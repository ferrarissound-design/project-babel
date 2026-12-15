"""Exact six-row, partial placement and boundary checks. Classification is separate."""
import json
from collections import Counter

from babel.experiments.block_data import CASES
from babel.experiments.block_score import target
from babel.experiments.chain_data import digest
from babel.experiments.context_score import assess
from babel.experiments.restore_data import CACHE, FINAL, cli, load, read, save

METHODS = ("v63", "raw", "selective")


def placements(events, method):
    counts = dict.fromkeys(("n", "full", "exact", "incorrect", "partial", "none", "placed", "right", "partial_placed", "partial_right"), 0)
    for gold, row in events:
        counts["n"] += 1
        order = None
        if method == "raw":
            order = row.get("raw")
        elif method == "selective":
            order = row.get("selective", {}).get("original_positions")
        if not order or not any(v is not None for v in order):
            counts["none"] += 1
            continue
        placed = [v for v in order if v is not None]
        if len(order) != 6 or len(set(placed)) != len(placed) or not set(placed).issubset(range(12, 18)):
            raise ValueError("invalid placement")
        right = sum(a == b for a, b in zip(gold, order, strict=True))
        counts["placed"] += len(placed)
        counts["right"] += right
        if len(placed) == 6:
            counts["full"] += 1
            counts["exact" if right == 6 else "incorrect"] += 1
        else:
            counts["partial"] += 1
            counts["partial_placed"] += len(placed)
            counts["partial_right"] += right
    return counts


def evaluate(locked, key, inputs):
    if key["input"] != locked["input"] or key["input"] != digest(inputs):
        raise ValueError("input mismatch")
    if len(locked["rows"]) != len(inputs["pairs"]):
        raise ValueError("incomplete predictions")
    report = {"key": digest(key), "predictions": digest(locked)}
    records = list(zip(key["gold"], locked["rows"], strict=True))
    for case in CASES:
        rows = [(pos, r) for (c, pos, _), r in records if c == case]
        events = [(target(case, None if case == "disorder" else pos), r) for pos, r in rows]
        metrics = report[case] = {}
        for m in ("v63", "edges"):
            stats = metrics[m] = assess(events, m, "v63")
            stats["edits"] = sum(r[m][0] in ("swap", "block", "disorder") for _, r in rows)
        metrics["withheld_errors"] = metrics["v63"]["wrong"] - metrics["edges"]["wrong"]
        metrics["proposals"] = sum(any(v is not None for v in r["selective"]["original_positions"]) for _, r in rows if "selective" in r)
        if case == "disorder":
            report["restoration"] = {m: placements(rows, m) for m in METHODS}
    return report


def score(phase):
    key = json.loads((CACHE / phase / "key.json").read_text())
    report = evaluate(read(phase, "predictions"), key, load(phase))
    print(phase, report["restoration"])
    print([(k, report[k]["proposals"], report[k]["withheld_errors"], report[k]["edges"]["lost"]) for k in CASES])
    save(phase, "report", report)


def verdict(reports):
    def total(case, method, field):
        return sum(reports[p][case][method][field] for p in FINAL)

    results = sum((Counter(reports[p]["restoration"]["selective"]) for p in FINAL), Counter())
    tests = {
        "coverage": 10 * results["full"] >= 3 * results["n"] > 0,
        "precision": 10 * results["exact"] >= 9 * results["full"] > 0,
        "positions": 100 * results["right"] >= 93 * results["placed"] > 0,
        "both": all(reports[p]["restoration"]["selective"]["exact"] > 0 for p in FINAL),
    }
    for c in ("clean", "wrong", "random"):
        tests[c] = 100 * sum(reports[p][c]["proposals"] for p in FINAL) <= total(c, "v63", "n")
    withheld = sum(reports[p][c]["withheld_errors"] for p in FINAL for c in CASES if c != "random")
    lost = sum(total(c, "edges", "lost") for c in CASES if c != "random")
    edges = {"more_errors_than_hits": withheld > lost}
    for c in ("block", "rotate"):
        edges[c] = 100 * total(c, "edges", "lost") <= 2 * total(c, "v63", "correct")
    return {"restoration": {"checks": tests, "passed": all(tests.values())},
            "edges": {"checks": edges, "withheld_errors": withheld, "lost": lost, "passed": all(edges.values())}}


if __name__ == "__main__":
    cli(score)
