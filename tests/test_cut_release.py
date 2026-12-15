import json

import pytest

from babel.experiments.boundary_data import CASES, SHIFTS
from babel.experiments.chain_data import ROOT, digest
from babel.experiments.cut_data import FINAL, OUTPUT, SEED, read
from babel.experiments.cut_score import METHODS, metrics, offset, verdict


def dashboard():
    return json.loads((ROOT / "docs/data/cut.json").read_text())


def test_published_selection():
    reports = {p: read(p, "report") for p in FINAL}
    decision = verdict(reports)
    assert decision == dashboard()["summary"] == json.loads((OUTPUT / "summary.json").read_text())
    assert decision["selected"] == "style"
    for phase in FINAL:
        reports[phase]["clean"]["style"]["answered"] += 1
    assert verdict(reports)["selected"] == "both"


@pytest.mark.parametrize("phase", SEED)
def test_all_pairs_directions_offsets_and_reports(phase):
    locked, report = read(phase, "predictions"), read(phase, "report")
    study = dashboard()["studies"][phase]
    assert digest(locked) == report["predictions"] and report == study["metrics"]
    rows = locked["rows"]
    examples = study["examples"]
    assert len(rows) == len(CASES)*report["early"]["v66"]["n"]
    assert len(examples) == len({e["index"] for e in examples}) == 2*report["early"]["v66"]["n"]
    for row in rows:
        assert set(row) <= {"base", "order", "check", "cuts"}
        before = offset(row, "v66")
        assert (before is not None) == ("cuts" in row)
        if before is not None:
            observed = row["check"]["observed"]
            for r in row["cuts"].values():
                assert (r["cut"]-observed)*(before-observed) > 0
                assert r["order_margin"] >= .025
                assert r["cut"] == (before if r["second_gain"] < .005 else r["candidate"])
    for e in examples:
        row = rows[e["index"]]
        if "cuts" in row:
            assert e["cuts"] == {m: offset(row, m) for m in METHODS}
            assert e["position"] == row["check"]["position"]
            assert e["counts"][e["position"]-12] == row["check"]["observed"]
            assert e["veto"] == {m: r["candidate"] for m, r in row["cuts"].items() if r["second_gain"] < .005}
        else:
            assert "cuts" not in e
    for c in SHIFTS:
        events = [(c, e["gold"], rows[e["index"]]) for e in examples if e["case"] == c]
        assert report[c] == {m: metrics(events, m) for m in METHODS}
        for m in METHODS:
            s = report[c][m]
            assert s["exact"] == report[c]["v66"]["exact"]+s["won"]-s["lost"]


@pytest.mark.parametrize("phase", FINAL)
def test_post_hoc_removal_preserves_coverage_and_plain_baseline(phase):
    from babel.experiments.cut_publish import removal

    study = dashboard()["studies"][phase]
    assert removal(phase, study["examples"]) == study["removal"]
    assert read(phase, "ablation")["plain"] == [offset(r, "v66") for r in read(phase, "predictions")["rows"]]
