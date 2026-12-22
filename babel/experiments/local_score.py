"""Apply the preregistered exact, near, far and coverage gates to locked offsets."""
import json

from babel.chain.local_cut import CONTROLS, MODES, choose
from babel.experiments.alternative_score import totals
from babel.experiments.boundary_data import CONTROLS as CASE_CONTROLS
from babel.experiments.cut_score import compare, evaluate
from babel.experiments.local_data import CACHE, FINAL, cli, load, read, save

METHODS = ("pair", *MODES, *CONTROLS)


def verify(row, *, modes=METHODS[1:]):
    if not row.get("check", {}).get("supported"):
        if "cuts" in row:
            raise ValueError("unexpected answer")
        return
    cuts = row["cuts"]
    old, observed = cuts["pair"]["cut"], row["check"]["observed"]
    if (old-observed)*(row["check"]["cut"]-observed) <= 0:
        raise ValueError("changed direction")
    for option in cuts["options"]:
        k = option["cut"]
        if (not 1 <= abs(k-old) <= 2 or (k-observed)*(old-observed) <= 0 or
                abs(k-observed) < 3 or option["order_margin"] < .025 or option["second_gain"] < .005):
            raise ValueError("ineligible offset")
    for mode in modes:
        if cuts[mode]["cut"] != choose(old, cuts["options"], mode):
            raise ValueError("changed prediction")


def verdict(reports):
    summary = compare(reports, FINAL, METHODS, MODES, "pair")
    stats = summary["totals"]
    tests = summary["tests"]
    tests["edges"]["shuffle"] = stats["edges"]["exact"] > stats["shuffle"]["exact"]
    tests["combined"]["rotate"] = stats["combined"]["exact"] > stats["rotate"]["exact"]
    tests["combined"]["edges"] = stats["combined"]["exact"] > stats["edges"]["exact"]
    passed = [mode for mode in MODES if all(tests[mode].values())]
    summary["selected"] = max(passed, key=lambda mode: stats[mode]["exact"], default=None)
    final = {p: reports[p] for p in FINAL}
    summary["controls"] = {c: totals(final, [c], methods=METHODS) for c in CASE_CONTROLS}
    return summary


def evaluate_locked(locked, key, inputs):
    for row in locked["rows"]:
        verify(row)
    return evaluate(locked, key, inputs, methods=METHODS, baseline="pair", track_far=True)


def score(phase):
    key = json.loads((CACHE/phase/"key.json").read_text())
    report = evaluate_locked(read(phase, "predictions"), key, load(phase))
    save(phase, "report", report)
    print(phase, totals({phase: report}, methods=METHODS))


if __name__ == "__main__":
    cli(score)
