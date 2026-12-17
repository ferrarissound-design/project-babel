import json

import pytest

from babel.chain.replicated_cut import LIMITS, decide
from babel.experiments.boundary_data import CASES, SHIFTS
from babel.experiments.chain_data import ROOT, digest
from babel.experiments.cut_score import metrics, offset
from babel.experiments.replica_data import FINAL, OUTPUT, SEED, read
from babel.experiments.replica_score import METHODS, verdict


def dashboard():
    return json.loads((ROOT / "docs/data/replica.json").read_text())


def test_no_release_when_near_or_far_errors_regress():
    reports = {p: read(p, "report") for p in FINAL}
    result = verdict(reports)
    assert result == dashboard()["summary"] == json.loads((OUTPUT / "summary.json").read_text())
    assert result["selected"] is None
    assert all(not test["near"] for test in result["tests"].values())
    # Repair only the near misses in a copy. The unbounded method still loses on far errors.
    for mode in LIMITS:
        reports["sr-de"]["late"][mode]["near"] += 399 - result["totals"][mode]["near"]
    assert verdict(reports)["selected"] == "two"
    reports["sr-de"]["late"]["open"]["far"] -= 2
    assert verdict(reports)["selected"] == "open"
    reports["nl-es"]["clean"]["open"]["answered"] += 1
    assert verdict(reports)["selected"] == "two"


@pytest.mark.parametrize("phase", SEED)
def test_decisions_and_display_use_locked_positions(phase):
    locked, report = read(phase, "predictions"), read(phase, "report")
    study = dashboard()["studies"][phase]
    assert digest(locked) == report["predictions"] and report == study["metrics"]
    rows, examples = locked["rows"], study["examples"]
    assert len(rows) == len(CASES)*report["early"]["pair"]["n"]
    assert len(examples) == len({e["index"] for e in examples}) == 2*report["early"]["pair"]["n"]
    for row in rows:
        if offset(row, "pair") is None:
            assert "cuts" not in row
            continue
        cuts = row["cuts"]
        old, new = cuts["pair"]["cut"], cuts["joint"]["cut"]
        for mode, limit in {**LIMITS, "shuffled": 2, "limited": 2}.items():
            trace = cuts["shuffled" if mode == "shuffled" else "two"]
            assert trace["distance"] == abs(new-old)
            expected = decide(old, new, trace, limit, verify=mode != "limited")
            assert all(cuts[mode][k] == v for k, v in expected.items())
    for e in examples:
        row = rows[e["index"]]
        if "cuts" not in row:
            assert "cuts" not in e and "trace" not in e
            continue
        cuts = row["cuts"]
        assert e["position"] == row["check"]["position"]
        assert e["cuts"] == {m: offset(row, m) for m in METHODS}
        assert e["reasons"] == {m: r["reasons"] for m, r in cuts.items() if "reasons" in r}
        assert e["veto"] == {m: r["candidate"] for m, r in cuts.items() if r["candidate"] != r["cut"]}
        assert e["trace"]["shuffled"] == cuts["shuffled"]["edge_delta"]
        for k in ("edge_delta", "lexical_delta", "distance"):
            assert e["trace"][k] == cuts["two"][k]
    for case in SHIFTS:
        events = [(case, e["gold"], rows[e["index"]]) for e in examples if e["case"] == case]
        assert report[case] == {m: metrics(events, m, baseline="pair", track_far=True) for m in METHODS}
