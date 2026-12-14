"""Check spelling snapshots offline without scoring or downloading trial material."""
import json

import pytest

from babel.experiments.chain_data import ROOT, digest
from babel.experiments.contrast_eval import BOOKS as CONTRAST
from babel.experiments.witness_data import DEV, FINAL, FIT, OUTPUT


def test_witness_books_are_disjoint():
    from babel.experiments.chain_data import BOOKS
    assert len(FINAL) == 22 and len(set(FIT + DEV + FINAL)) == len(FIT + DEV + FINAL)
    assert not set(FINAL).intersection(BOOKS + CONTRAST)


@pytest.mark.parametrize("phase", ["dev", "final"])
def test_witness_snapshots(phase):
    data = ROOT / "docs/data"
    locked = json.loads((OUTPUT / f"{phase}-predictions.json").read_text())
    report = json.loads((OUTPUT / f"{phase}-report.json").read_text())
    state = json.loads((data / f"chain-witness-{phase}.json").read_text())
    assert report == json.loads((data / "chain-witness-metrics.json").read_text())[phase]
    assert digest(locked) == report["prediction_hash"]
    assert digest(state) == locked["state_hash"]
    assert state["dictionary"] == locked["dictionary"]
    assert state["spelling"] == locked["spelling"]
    result = state["spelling"]
    assert not set(result["train"]).intersection(result["check"])
    assert not set(result["train"] + result["check"]).intersection(state["inputs"]["train"] + state["inputs"]["check"])
    for note in result["notes"]:
        if note["reason"] == "replicated":
            assert not note["against"] and len(note["peers"]) >= 2
            assert len({h["doc"] for h in note["support"]} & set(result["check"])) >= 2
            assert len({h["doc"] for h in note["training"]} & set(result["train"])) >= 2
            assert result["proposals"][note["word"]] == note["reading"]
    for method in ("raw", "control", "spelling"):
        stats = report[method]["copy"]
        assert stats["changed"] == stats["improved"] + stats["damaged"] + stats["still_wrong"]
        assert stats["tokens"] + stats["excluded_tokens"] == stats["all_tokens"]
        assert stats["agreement"] == round((stats["tokens"] - stats["different"] + stats["improved"] - stats["damaged"]) / stats["tokens"], 6)
        for key, total in (("meaning", 47), ("numbers", 17)):
            row = report[method][key]
            assert row["held"] == report["raw"][key]["held"]
            assert row["right"] + row["wrong"] + row["held"] == total
