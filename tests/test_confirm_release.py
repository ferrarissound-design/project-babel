import json

import pytest

from babel.experiments.block_data import CASES
from babel.experiments.chain_data import ROOT, digest
from babel.experiments.confirm_data import BOOKS, FINAL, OUTPUT, SECOND, SEED, read
from babel.experiments.confirm_score import CONTROLS, METHODS, outcome, positions, verdict
from babel.experiments.restore_score import placements
from babel.experiments.witness_data import DEV, FIT, NAMES


def dashboard():
    return json.loads((ROOT / "docs/data/confirm.json").read_text())


def test_study_separation_and_gate():
    a, b = [set(BOOKS[p]) for p in FINAL]
    assert len(a) == len(b) == 23 and a.isdisjoint(b)
    assert len(set(SECOND)) == 10
    assert (a | b).isdisjoint(SECOND)
    assert (a | b | set(SECOND)).isdisjoint(NAMES[k] for k in FIT + DEV)
    reports = {p: read(p, "report") for p in FINAL}
    assert verdict(reports) == dashboard()["summary"] == json.loads((OUTPUT / "summary.json").read_text())
    reports["fi-nl"]["controls"]["wrong"]["v65"] += 100
    reports["fi-nl"]["v65"]["right"] = 0
    decision = verdict(reports)
    assert not decision["passed"] and not decision["checks"]["wrong"] and not decision["checks"]["row_errors"]


@pytest.mark.parametrize("phase", SEED)
def test_published_examples_and_every_change(phase):
    locked, report = read(phase, "predictions"), read(phase, "report")
    study = dashboard()["studies"][phase]
    assert report == study["metrics"] and digest(locked) == report["predictions"]
    assert locked["models"] == study["models"] and locked["overlap"] == study["overlap"]
    rows, examples = locked["rows"], study["examples"]
    assert len(rows) == len(CASES)*len(examples)
    assert len({e["index"] for e in examples}) == len(examples) == report["v65"]["n"]
    for e in examples:
        row = rows[e["index"]]
        assert sorted(e["gold"]) == list(range(12, 18))
        assert e["review"] == row.get("review")
        for m, k, status in (("v64", "before", "from"), ("v65", "after", "to")):
            assert positions(row, m) == e[k] and outcome(e[k], e["gold"]) == e[status]
    for m in METHODS:
        events = [(e["gold"], {"selective": rows[e["index"]].get(m, {})}) for e in examples]
        assert placements(events, "selective") == report[m]
    for row in rows:
        assert "gold" not in row and "case" not in row
        assert row.get("existing") == (row.get("v65") if "v64" in row else None)
        before, after = positions(row, "v64"), positions(row, "v65")
        if before != after:
            trace = row["review"]
            for i, (a, b) in enumerate(zip(before, after, strict=True)):
                if a != b:
                    assert (a is None) != (b is None)
                    assert trace["agrees"][i] == (a is None)
                    assert i+12 in trace["added" if a is None else "withdrawn"]
        if "v65" in row:
            expected = None if None in after else [12+after.index(j) for j in range(12, 18)]
            assert row["v65"]["read_right_in_order"] == expected
    for case in CONTROLS:
        for m, field in (("v64", "before"), ("v65", "after")):
            assert report["controls"][case][m] == sum(any(e[field]) for e in study["controls"] if e["case"] == case)
