"""Compare the locked fifth-source checks against both v6.8 and v7.4."""
import json

from babel.chain.guard_cut import CONTROLS, MODES, WIDTH, decide
from babel.chain.moved_words import MARGIN
from babel.experiments.alternative_score import totals
from babel.experiments.boundary_data import CONTROLS as CASE_CONTROLS
from babel.experiments.boundary_score import correct
from babel.experiments.cut_score import compare, evaluate
from babel.experiments.guard_data import CACHE, FINAL, cli, load, read, save
from babel.experiments.local_score import verify as verify_local

METHODS = ("pair", "combined", *MODES, *CONTROLS)


def verify(row):
    verify_local(row, modes=("combined",))
    if "cuts" not in row:
        return
    cuts = row["cuts"]
    old, proposed = cuts["pair"]["cut"], cuts["combined"]["cut"]
    if ("guard" in cuts) != (old != proposed):
        raise ValueError("unexpected review scope")
    if "guard" in cuts:
        evidence = cuts["guard"]
        if evidence["prior"] != next(o["words"] for o in cuts["options"] if o["cut"] == proposed):
            raise ValueError("wrong D evidence")
        for name in ("real", "rotated", "span"):
            trace = evidence[name]
            if trace == {"status": "overlap"}:
                continue
            delta = trace["delta"]
            status = "move" if delta >= MARGIN else "stay" if delta <= -MARGIN else "uncertain"
            bound = abs(proposed-old) if name == "span" else WIDTH
            if status != trace["status"] or not 1 <= trace["distinct"] <= trace["count"] <= bound:
                raise ValueError("invalid guard evidence")
    for mode in MODES+CONTROLS:
        if cuts[mode]["cut"] != decide(cuts, mode):
            raise ValueError("changed guard decision")


def evaluate_locked(locked, key, inputs):
    for row in locked["rows"]:
        verify(row)
    report = evaluate(locked, key, inputs, methods=METHODS, baseline="pair", track_far=True)
    changes = report["large"] = {m: {"added": 0, "prevented": 0} for m in METHODS}
    for (case, gold, _), row in zip(key["gold"], locked["rows"], strict=True):
        if "cuts" not in row or not correct(case, gold, row["check"]):
            continue
        far = {m: abs(row["cuts"][m]["cut"]-gold[1]) >= 5 for m in METHODS}
        for mode, new in far.items():
            if new != far["pair"]:
                changes[mode]["added" if new else "prevented"] += 1
    return report


def verdict(reports):
    final = {p: reports[p] for p in FINAL}
    summary = compare(final, FINAL, METHODS, MODES, "pair")
    stats = summary["totals"]
    tests = summary["tests"]
    for m in MODES:
        tests[m]["vs_local"] = stats[m]["far"] <= stats["combined"]["far"]
        tests[m]["rotated"] = stats[m]["exact"] > stats["rotate_"+m]["exact"]
    passed = [m for m in MODES if all(tests[m].values())]
    summary["selected"] = max(passed, key=lambda m: (stats[m]["exact"], -stats[m]["far"], m == "window"), default=None)
    summary["large"] = totals(final, ["large"], methods=METHODS)
    summary["controls"] = {c: totals(final, [c], methods=METHODS) for c in CASE_CONTROLS}
    return summary


def score(phase):
    key = json.loads((CACHE/phase/"key.json").read_text())
    report = evaluate_locked(read(phase, "predictions"), key, load(phase))
    save(phase, "report", report)
    print(phase, totals({phase: report}, methods=METHODS))


if __name__ == "__main__":
    cli(score)
