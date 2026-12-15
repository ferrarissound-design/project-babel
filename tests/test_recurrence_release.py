"""Offline checks for frozen v5.5 predictions, metrics and matrix examples."""
import json

import pytest

from babel.experiments.chain_data import ROOT, digest
from babel.experiments.cross_data import BOOKS as PREVIOUS
from babel.experiments.repeat_data import BOOKS, CASES, OUTPUT


@pytest.mark.parametrize("phase", ["dev", "final"])
def test_recurrence_release(phase):
    assert not set(BOOKS).intersection(PREVIOUS)
    assert len(set(BOOKS)) == 25
    data = json.loads((ROOT / "docs/data/recurrence.json").read_text())[phase]
    report = json.loads((OUTPUT / f"{phase}-report.json").read_text())
    locked = json.loads((OUTPUT / f"{phase}-predictions.json").read_text())
    assert data["metrics"] == report
    assert digest(locked) == report["predictions"]
    for case in CASES:
        state = locked[case]["state"]
        row = report[case]
        assert state["baseline_count"] == row["v54"]["correct"] + row["v54"]["wrong"]
        for method in ("length", "v55"):
            arm = row[method]
            assert arm["correct"] == arm["added_correct"] + row["v54"]["correct"]
            assert arm["wrong"] == arm["added_wrong"] + row["v54"]["wrong"]
            assert arm["correct"] + arm["missed"] == row["truth"]
        for side in ("left", "right"):
            ids = [r[side] for r in state["matches"]] + list(state["held_" + side])
            assert len(set(ids)) == len(ids) == row[side]
        for example in data["examples"][case]:
            match, n = example["link"], example["size"]
            assert match in state["matches"][state["baseline_count"]:]
            assert 8 <= n <= 14
            assert len(example["left"]) == len(example["right"]) == n * (n-1) // 2
            for i, j in match["repeated_pairs"]:
                assert 0 <= i < j < n
                index = i * (2*n-i-1) // 2 + j-i-1
                assert min(example[side][index] for side in ("left", "right")) > 0
