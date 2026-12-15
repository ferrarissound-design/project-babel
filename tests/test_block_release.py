"""Audit all published candidate rows and the aggregate recommendation offline."""
import json

import pytest

from babel.chain.block_moves import decide
from babel.experiments.block_data import BOOKS, CASES, FINAL, METHODS, OUTPUT, SEED, read
from babel.experiments.block_predict import encode
from babel.experiments.block_score import verdict
from babel.experiments.chain_data import ROOT, digest
from babel.experiments.witness_data import DEV, FIT, NAMES


def published():
    return json.loads((ROOT / "docs/data/blocks.json").read_text())


def test_protocol_and_recommendations():
    a, b = (set(BOOKS[p]) for p in FINAL)
    assert (len(a), len(b)) == (25, 31) and a.isdisjoint(b)
    assert (a | b).isdisjoint(NAMES[k] for k in FIT + DEV)
    reports = {p: read(p, "report") for p in FINAL}
    summary = {m: verdict(reports, m) for m in ("v63", "guarded")}
    assert summary == published()["summary"] == json.loads((OUTPUT / "summary.json").read_text())
    reports["he-ko"]["random"]["guarded"]["edits"] = reports["he-ko"]["random"]["guarded"]["n"]
    assert not verdict(reports, "guarded")["checks"]["random"]


@pytest.mark.parametrize("phase", SEED)
def test_every_decision_and_counterfactual(phase):
    data = published()["studies"][phase]
    report, locked = read(phase, "report"), read(phase, "predictions")
    assert data["metrics"] == report and digest(locked) == report["predictions"]
    assert all(len(locked[m]) == len(CASES)*report["clean"][m]["n"] for m in METHODS)
    listed = set()
    for case in CASES:
        group = data["examples"][case]
        for e in group:
            i = e["index"]
            assert i not in listed
            listed.add(i)
            assert e["answers"] == [locked[m][i][:2] for m in METHODS]
            assert e["trace"] == (locked["guarded"][i][2:] or [None])[0]
        for j, m in enumerate(METHODS):
            r = report[case][m]
            assert r["edits"] == r["block"] + r["disorder"] + r["local"]
            if case != "random":
                assert r["correct"] + r["wrong"] + r["held"] == r["n"]
                assert r["correct"] == report[case]["v62"]["correct"] + r["new_correct"] - r["lost"]
            if case in ("block", "rotate", "disorder"):
                assert r["n"] == len(group)
                assert r["correct"] == sum(e["answers"][j] == e["gold"] for e in group)
    for i, baseline in enumerate(locked["v62"]):
        final = locked["guarded"][i]
        if i not in listed or len(final) == 2:
            assert all(locked[m][i][:2] == baseline for m in METHODS)
        if len(final) == 3:
            old = dict(zip(("kind", "position"), baseline, strict=True))
            t = final[2]
            assert encode(decide(old, t, unrestricted=False)) == locked["restricted"][i]
            assert encode(decide(old, t)) == locked["v63"][i]
            control = t.get("control")
            if control:
                assert (control["observed"] > control["max_shuffled"]) == (control["at_least"] == 0)
            assert final[:2] == (baseline if control and control["at_least"] else locked["v63"][i])
