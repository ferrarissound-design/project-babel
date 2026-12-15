"""Verify frozen reports and every review trace offline."""
import json

import pytest

from babel.chain.context_audit import reconsider
from babel.experiments.chain_data import ROOT, digest
from babel.experiments.conflict_data import BOOKS, EDITIONS, FINAL, METHODS, OUTPUT, SEED, read
from babel.experiments.conflict_score import verdict
from babel.experiments.context_data import CASES
from babel.experiments.context_data import EDITIONS as PREVIOUS
from babel.experiments.witness_data import DEV, FIT, NAMES


def dashboard():
    return json.loads((ROOT / "docs/data/conflict.json").read_text())


def test_trial_separation_and_verdict():
    a, b = [set(BOOKS[k]) for k in FINAL]
    assert (len(a), len(b)) == (25, 31) and a.isdisjoint(b)
    assert (a | b).isdisjoint(NAMES[k] for k in FIT + DEV)
    assert {s for pair in EDITIONS.values() for s in pair}.isdisjoint(s for pair in PREVIOUS.values() for s in pair)
    summary = verdict({k: read(k, "report") for k in FINAL})
    assert summary == json.loads((OUTPUT / "summary.json").read_text()) == dashboard()["summary"]


@pytest.mark.parametrize("phase", SEED)
def test_diagnostics_never_add_positions(phase):
    locked, report = read(phase, "predictions"), read(phase, "report")
    data = dashboard()["studies"][phase]
    assert report == data["metrics"] and digest(locked) == report["predictions"]
    examples = {s["index"]: s for group in data["examples"].values() for s in group}
    assert set(examples) == {i for i, (label, pos) in enumerate(locked["v60"]) if label == "swap"}
    for i, old in enumerate(locked["v60"]):
        for method in METHODS[1:]:
            row = locked[method][i]
            if i not in examples:
                assert row == old
                continue
            sample = examples[i]
            assert sample["position"] == old[1]
            evidence = {k: sample[k] for k in ("lexical_delta", "surrounding_margin", "surrounding_rows")}
            item = reconsider({"kind": "swap", "position": old[1]}, evidence, check_local=method != "surroundings_only",
                              check_surroundings=method != "local_only")
            assert row[:2] == [item["kind"], item["position"]]
            if method == "v61":
                assert row[2] == {**evidence, "reasons": sample["reasons"]} == item["review"]
    for case in (*CASES, "near"):
        group = [s for s in data["examples"]["swap"] if s["near"]] if case == "near" else data["examples"][case]
        baseline = report[case]["v60"]
        assert len(group) == baseline["local"]
        for m in METHODS:
            r = report[case][m]
            kept = [s for s in group if locked[m][s["index"]][0] == "swap"]
            assert r["local"] == len(kept) and r["held"] == baseline["held"] + len(group) - len(kept)
            if case != "random":
                assert r["correct"] + r["wrong"] + r["held"] == r["n"]
                assert r["correct"] + r["lost"] == baseline["correct"] and r["new_correct"] == 0
            if case in ("swap", "near"):
                assert r["correct"] == sum(s["position"] == s["actual"] for s in kept)
