"""Check the published study without downloading or examining raw language data."""
import json

import pytest

from babel.experiments.chain_data import ROOT, digest


@pytest.mark.parametrize("phase", ["dev", "final"])
def test_contrast_publication(phase):
    pages = ROOT / "docs/data"
    folder = ROOT / "results/v51"
    report = json.loads((folder / f"{phase}.json").read_text())
    locked = json.loads((folder / f"{phase}-predictions.json").read_text())
    assert json.loads((pages / "chain-contrast-metrics.json").read_text())[phase] == report
    assert set(locked) == set(report) == {"paired", "shift", "within_51", "within_52", "within_53"}
    for name, row in report.items():
        assert row["input"] == locked[name]["input"]
        for method in ("v50", "v51"):
            predictions = locked[name][method]["dictionary"]
            assert digest(predictions) == row[method]["hash"]
            assert len(predictions) == row[method]["claims"] == len(set(predictions.values()))
            if name == "paired":
                for metric, total in [("meaning", 47), ("numbers", 17)]:
                    scores = row[method][metric]
                    assert scores["right"] + scores["wrong"] + scores["held"] == total
    state = json.loads((pages / f"chain-contrast-{phase}.json").read_text())
    assert digest(state) == report["paired"]["v51"]["prediction_hash"]
    assert state["dictionary"] == locked["paired"]["v51"]["dictionary"]
    active = {n["id"] for n in state["nodes"] if n["state"] in ("tentative", "verified")}
    for n in state["nodes"]:
        if n["id"] in active:
            assert active.issuperset(n["depends"])
