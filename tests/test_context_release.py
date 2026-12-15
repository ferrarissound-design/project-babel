"""Audit v6.0 study metadata and all aggregate counts without fetching source text."""
import json

import pytest

from babel.experiments.chain_data import ROOT, digest
from babel.experiments.context_data import BOOKS, CASES, FINAL, METHODS, OUTPUT, SEED, read
from babel.experiments.context_score import assess, verdict
from babel.experiments.witness_data import DEV, FIT, NAMES


def test_splits_and_summary():
    a, b = [set(BOOKS[p]) for p in FINAL]
    assert (len(a), len(b)) == (25, 31)
    assert a.isdisjoint(b) and (a | b).isdisjoint(NAMES[k] for k in FIT + DEV)
    reports = {p: read(p, "report") for p in FINAL}
    summary = json.loads((OUTPUT / "summary.json").read_text())
    assert verdict(reports) == summary == json.loads((ROOT / "docs/data/context.json").read_text())["summary"]
    assert summary["passed"] and summary["order_gain"] == -2
    reports["cs-tl"]["random"]["v60"]["local"] = 100
    assert not verdict(reports)["passed"]


@pytest.mark.parametrize("phase", SEED)
def test_context_records(phase):
    data = json.loads((ROOT / "docs/data/context.json").read_text())[phase]
    locked, report = read(phase, "predictions"), read(phase, "report")
    assert report == data["metrics"] and report["predictions"] == digest(locked)
    assert data["reference"] == locked["reference_lines"]
    n = report["swap"]["v60"]["n"]
    assert all(len(locked[m]) == n * len(CASES) for m in METHODS)
    for case in (*CASES, "near"):
        for m in METHODS:
            row = report[case][m]
            if case != "random":
                assert row["correct"] + row["held"] + row["wrong"] == row["n"]
                assert row["correct"] == report[case]["v59"]["correct"] + row["new_correct"] - row["lost"]
    for group in data["examples"].values():
        for sample in group:
            i = sample["index"]
            assert [locked[m][i][:2] for m in METHODS] == sample["answers"]
            if "contrast" in sample:
                assert locked["v60"][i][2] == sample["contrast"]
                assert 12 <= sample["contrast"]["position"] <= 16
    swaps = data["examples"]["swap"]
    assert len(swaps) == len({s["index"] for s in swaps}) == n
    for case in ("near", "swap"):
        events = [(["swap", s["position"], s["near"]], dict(zip(METHODS, s["answers"], strict=True)))
                  for s in swaps if case == "swap" or s["near"]]
        for m in METHODS:
            assert assess(events, m) == report[case][m]
