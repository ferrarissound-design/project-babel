import json

import pytest

from babel.chain.preserve_cut import THRESHOLDS
from babel.experiments.boundary_data import CASES, CONTROLS, SHIFTS
from babel.experiments.chain_data import ROOT, digest
from babel.experiments.preserve_data import FINAL, OUTPUT, SEED, read
from babel.experiments.preserve_predict import decisions
from babel.experiments.preserve_score import METHODS, totals, verdict


def dashboard():
    return json.loads((ROOT / "docs/data/preserve.json").read_text())


def test_clean_count_floor_and_per_language_retention():
    reports = {p: read(p, "report") for p in FINAL}
    result = verdict(reports)
    assert result == dashboard()["summary"] == json.loads((OUTPUT / "summary.json").read_text())
    assert result["selected"] is None
    assert {k for k, v in result["tests"]["both"].items() if not v} == {"clean"}
    assert {k for k, v in result["tests"]["first"].items() if not v} == {"clean", "answers", "near"}
    # One more avoided error on a copy clears only the clean-count threshold.
    for m in THRESHOLDS:
        reports["ko-en"]["clean"][m]["answered"] -= 1
    assert verdict(reports)["selected"] == "both"
    reports["ko-en"]["late"]["both"]["near"] -= 10
    assert verdict(reports)["selected"] is None


@pytest.mark.parametrize("phase", SEED)
def test_held_decisions_never_mutate_previous_cuts(phase):
    locked, report = read(phase, "predictions"), read(phase, "report")
    data = dashboard()
    study = data["studies"][phase]
    assert digest(locked) == report["predictions"]
    assert data["thresholds"] == THRESHOLDS and study["lines"] == locked["lines"]
    assert study["totals"] == totals({phase: report})
    assert study["controls"] == {c: report[c] for c in CONTROLS}
    rows = locked["rows"]
    assert len(rows) == len(CASES)*report["early"]["pair"]["n"]
    assert len({e["index"] for e in study["examples"]}) == len(study["examples"])
    for row in rows:
        if not row.get("check", {}).get("supported"):
            assert "decisions" not in row
            continue
        old = row["cuts"]["pair"]["cut"]
        assert decisions(row["cuts"]) == row["decisions"]
        assert row["decisions"]["pair"] == old and set(row["decisions"].values()) <= {old, None}
    for e in study["examples"]:
        row = rows[e["index"]]
        assert (e["gold"] is None) == (e["case"] in CONTROLS)
        if "cuts" not in row:
            assert "decisions" not in e
            continue
        assert e["position"] == row["check"]["position"]
        assert e["counts"][e["position"]-12] == row["check"]["observed"]
        assert e["decisions"] == row["decisions"]
        assert e["joint"] == row["cuts"]["joint"]["cut"]
        for source in ("witness", "shuffled"):
            assert e[source] == row["cuts"][source]
            assert ("joint" in e[source]) == (e["joint"] != e["decisions"]["pair"])
    for case in CASES:
        events = [e for e in study["examples"] if e["case"] == case]
        baseline = report[case]["pair"]
        assert len(events) == baseline["n" if case in SHIFTS else "answered"]
        for m in METHODS:
            stats = report[case][m]
            proposals = [e for e in events if e.get("decisions", {}).get(m) is not None]
            assert stats["answered"] == len(proposals) == stats["n"] - stats["held"]
            assert baseline["answered"] - len(proposals) == stats["suspended"] == stats["lost"] + stats["prevented"]
            distances = [abs(e["decisions"][m]-e["gold"][1]) for e in proposals
                         if e["gold"] and e["position"] == e["gold"][0] and
                         (e["decisions"][m] > e["counts"][e["position"]-12]) == (case == "early")]
            assert stats["correct"] == len(distances)
            assert stats["exact"] == distances.count(0) == baseline["exact"]-stats["lost"]
            assert stats["near"] == sum(d <= 2 for d in distances)
            assert stats["far"] == sum(d >= 5 for d in distances)
