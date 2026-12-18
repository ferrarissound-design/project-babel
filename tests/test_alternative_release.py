import json

import pytest

from babel.chain.alternative_cut import THRESHOLDS
from babel.experiments.alternative_data import FINAL, OUTPUT, SEED, read
from babel.experiments.alternative_predict import choices
from babel.experiments.alternative_score import METHODS, totals, verdict
from babel.experiments.boundary_data import CASES, CONTROLS, SHIFTS
from babel.experiments.chain_data import ROOT, digest


def dashboard():
    return json.loads((ROOT / "docs/data/alternative.json").read_text())


def test_coverage_alone_does_not_trigger_adoption():
    reports = {p: read(p, "report") for p in FINAL}
    result = verdict(reports)
    assert result == dashboard()["summary"] == json.loads((OUTPUT / "summary.json").read_text())
    assert result["selected"] is None
    for gates in result["tests"].values():
        assert {k for k, passed in gates.items() if not passed} == {"size", "controls"}
    # Change only a copy to exercise both safeguards and the shuffled comparison.
    for report in reports.values():
        report["clean"]["main"]["double"] = 0
    assert verdict(reports)["selected"] is None
    for report in reports.values():
        for case in SHIFTS:
            report[case]["main"]["double"] = report[case]["main"]["won"]
    assert verdict(reports)["selected"] == "main"
    reports["cu-de"]["clean"]["main"]["double"] = 3
    assert verdict(reports)["selected"] is None
    reports["cu-de"]["clean"]["main"]["double"] = 2
    for report in reports.values():
        for case in SHIFTS:
            report[case]["shuffle_main"]["double"] = 0
            report[case]["shuffle_main"]["won"] = 0
    assert verdict(reports)["selected"] is None


@pytest.mark.parametrize("phase", SEED)
def test_locked_candidates_and_dashboard_counts(phase):
    locked, report = read(phase, "predictions"), read(phase, "report")
    data = dashboard()
    study = data["studies"][phase]
    assert data["thresholds"] == THRESHOLDS and study["lines"] == locked["lines"]
    assert report["predictions"] == digest(locked)
    assert study["totals"] == totals({phase: report})
    assert study["controls"] == {c: report[c] for c in CONTROLS}
    rows = locked["rows"]
    assert len(rows) == len(CASES)*report["early"]["pair"]["n"]
    assert len({e["index"] for e in study["examples"]}) == len(study["examples"])
    for e in study["examples"]:
        row = rows[e["index"]]
        assert (e["gold"] is None) == (e["case"] in CONTROLS)
        if "cuts" not in row:
            assert "choices" not in e and "choices" not in row
            continue
        cuts = row["cuts"]
        assert e["position"] == row["check"]["position"]
        assert e["choices"] == row["choices"] == choices(cuts)
        assert e["witness"] == cuts["witness"] and e["shuffled"] == cuts["shuffled"]
        for answer in e["choices"].values():
            assert answer[0] == cuts["pair"]["cut"]
            assert len(answer) == len(set(answer)) <= 2
            assert all((k-row["check"]["observed"])*(row["check"]["cut"]-row["check"]["observed"]) > 0
                       for k in answer)
    for case in CASES:
        events = [e for e in study["examples"] if e["case"] == case]
        for m in METHODS:
            stats = report[case][m]
            answers = [e for e in events if "choices" in e]
            assert len(events) == stats["n" if case in SHIFTS else "answered"]
            assert len(answers) == stats["answered"] == stats["double"]+stats["single"]
            assert stats["n"] == len(answers)+stats["held"]
            assert stats["candidates"] == sum(len(e["choices"][m]) for e in answers)
            hits = [e for e in answers if e["gold"] and e["position"] == e["gold"][0]
                    and e["gold"][1] in e["choices"][m]]
            assert stats["included"] == len(hits) == stats["first"]+stats["won"]
            assert stats["first"] == sum(e["gold"][1] == e["choices"][m][0] for e in hits)
            assert stats["extra_wrong"] == stats["double"]-stats["won"]
            assert stats["wrong"] == stats["candidates"]-len(hits)
