"""Offline consistency checks for the signed-off predictions and public audit."""
import json

import pytest

from babel.experiments.chain_data import ROOT, digest
from babel.experiments.recheck_data import BOOKS, CASES, OUTPUT
from babel.experiments.witness_data import DEV, FIT, NAMES


@pytest.mark.parametrize("phase", ["dev", "final"])
def test_review_release(phase):
    assert len(set(BOOKS)) == 56
    assert not set(BOOKS).intersection(["Psalms", *(NAMES[k] for k in FIT + DEV)])
    data = json.loads((ROOT / "docs/data/recheck.json").read_text())[phase]
    report = json.loads((OUTPUT / f"{phase}-report.json").read_text())
    locked = json.loads((OUTPUT / f"{phase}-predictions.json").read_text())
    assert data["metrics"] == report and report["predictions"] == digest(locked)
    for case in CASES:
        entry, row = locked[case], report[case]
        old = {m["left"]: m["right"] for m in entry["prior"]}
        assert len(old) == row["prior"]["correct"] + row["prior"]["wrong"]
        if case != "stress":
            assert entry["prior"] == locked["natural"]["prior"]
        else:
            assert sum(old[r["left"]] != r["right"] for r in locked["natural"]["prior"]) == len(old)*15//100
        for method in ("length", "v56"):
            state, arm = entry[method], row[method]
            for side in ("left", "right"):
                ids = [m[side] for m in state["matches"]] + state["held_" + side]
                assert len(ids) == len(set(ids)) == report["truth"]
            assert {r["left"]: r["before"] for r in state["history"]} == old
            pairs = {r["left"]: r["after"] for r in state["history"] if r["after"]}
            assert pairs == {m["left"]: m["right"] for m in state["matches"]}
            assert arm["correct"] == row["prior"]["correct"] + arm["corrected"] - arm["lost"]
            assert arm["changed"] == arm["lost"] + arm["retracted"]
            assert arm["changed"] == sum(old[k] != pairs.get(k) for k in old)
            if case in ("missing", "replay"):
                assert pairs == old
        samples = data["examples"][case]
        assert sum(h["before"] != h["gold"] for h in samples) == row["prior"]["wrong"]
        assert sum(h["before"] != h["after"] for h in samples) == row["v56"]["changed"]
        assert sum(h["after"] == h["gold"] for h in samples) == row["v56"]["corrected"]
