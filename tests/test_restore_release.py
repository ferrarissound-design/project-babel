"""Verify released order directions, held positions, edge decisions and gold joins."""
import json

import pytest

from babel.experiments.block_data import CASES
from babel.experiments.chain_data import ROOT, digest
from babel.experiments.restore_data import BOOKS, FINAL, OUTPUT, SEED, read
from babel.experiments.restore_score import METHODS, placements, verdict
from babel.experiments.witness_data import DEV, FIT, NAMES


def dashboard():
    return json.loads((ROOT / "docs/data/restore.json").read_text())


def test_split_and_recommendations():
    a, b = [set(BOOKS[p]) for p in FINAL]
    assert (len(a), len(b)) == (25, 30) and a.isdisjoint(b)
    assert (a | b).isdisjoint(NAMES[k] for k in FIT + DEV)
    assert b.isdisjoint(("Exodus", "Leviticus", "Numbers", "Deuteronomy"))
    reports = {p: read(p, "report") for p in FINAL}
    assert verdict(reports) == dashboard()["summary"] == json.loads((OUTPUT / "summary.json").read_text())
    reports["nn-eo"]["clean"]["proposals"] = 200
    reports["nn-eo"]["block"]["edges"]["lost"] = 200
    failed = verdict(reports)
    assert not failed["edges"]["checks"]["block"] and not failed["restoration"]["checks"]["clean"]


@pytest.mark.parametrize("phase", SEED)
def test_complete_release(phase):
    locked, report = read(phase, "predictions"), read(phase, "report")
    data = dashboard()["studies"][phase]
    rows = locked["rows"]
    assert report == data["metrics"] and digest(locked) == report["predictions"]
    n = report["disorder"]["v63"]["n"]
    assert len(rows) == len(CASES)*n
    examples = data["examples"]
    assert len(examples) == len({e["index"] for e in examples}) == n
    for e in examples:
        assert e["result"] == rows[e["index"]].get("selective")
        assert sorted(e["gold"]) == list(range(12, 18))
    for method in METHODS:
        events = [(e["gold"], rows[e["index"]]) for e in examples]
        assert placements(events, method) == report["restoration"][method]
    linked = {e["index"]: e for e in data["edges"]}
    assert set(linked) == {i for i, row in enumerate(rows) if row["v63"][0] == "block"}
    for i, row in enumerate(rows):
        if i in linked:
            e = linked[i]
            assert row["deltas"] == e["deltas"] and row["v63"][1] == e["interval"]
            assert e["held"] == (min(row["deltas"]) <= -.020)
            assert row["edges"] == (["held", None] if e["held"] else row["v63"])
        else:
            assert row["edges"] == row["v63"]
        if row["v63"][0] == "disorder":
            raw, answer = row["raw"], row["selective"]
            assert sorted(raw) == list(range(12, 18))
            selected = [v if gap >= .035 else None for v, gap in zip(raw, answer["gaps"], strict=True)]
            assert selected == answer["original_positions"]
            expected = None if None in selected else [12+selected.index(j) for j in range(12, 18)]
            assert answer["read_right_in_order"] == expected
        else:
            assert "raw" not in row and "selective" not in row
    for c in CASES:
        held = [e for e in data["edges"] if e["case"] == c and e["held"]]
        assert len(held) == report[c]["edges"]["held"] - report[c]["v63"]["held"]
        assert report[c]["edges"]["lost"] == sum(e["correct"] is True for e in held)
        assert report[c]["withheld_errors"] == sum(e["correct"] is False for e in held)
