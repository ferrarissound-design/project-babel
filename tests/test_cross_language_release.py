"""Check the locked reports and displayed examples without opening a scoring key."""
import json

import pytest

from babel.experiments.chain_data import ROOT, digest
from babel.experiments.cross_data import CASES, OUTPUT


@pytest.mark.parametrize("phase", ["dev", "final"])
def test_cross_language_release(phase):
    study = json.loads((ROOT / "docs/data/cross-language.json").read_text())[phase]
    metrics = json.loads((OUTPUT / f"{phase}-report.json").read_text())
    locked = json.loads((OUTPUT / f"{phase}-predictions.json").read_text())
    assert study["metrics"] == metrics
    assert metrics["predictions"] == digest(locked)
    assert set(locked) == set(CASES)
    for case in CASES:
        row = metrics[case]
        state = locked[case]["v54"]
        shown = study["cases"][case]
        for method in ("v54", "sorted", "count"):
            arm = row[method]
            assert arm["correct"] + arm["missed"] == row["truth"]
            for side in ("left", "right"):
                assert arm["correct"] + arm["wrong"] + arm["held_" + side] == row[side]
        for side in ("left", "right"):
            ids = [m[side] for m in state["matches"]] + list(state["held_" + side])
            assert len(ids) == len(set(ids)) == row[side]
        for ex in shown["examples"]:
            assert ex["match"] in state["matches"]
            assert all(type(n) is int and n > 0 for k in ("left", "right") for n in ex[k])
        assert sum(not x["correct"] for x in shown["examples"]) == row["v54"]["wrong"]
        assert sum(shown["held"].values()) == row["v54"]["held_left"]
        assert sum(hit for hit, total in shown["lengths"].values()) == row["v54"]["correct"]
        assert sum(total for hit, total in shown["lengths"].values()) == row["truth"]
