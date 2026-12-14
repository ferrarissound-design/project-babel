"""Offline integrity checks for v5.8 withdrawal studies."""
import json

import pytest

from babel.experiments import short_data
from babel.experiments.chain_data import ROOT, digest
from babel.experiments.withdraw_data import BOOKS, CASES, CONTROLS, FINAL, OUTPUT, SEED, read
from babel.experiments.withdraw_score import verdict


def test_verdict_and_scoring_boundary():
    assert not set(BOOKS["nl-sv"]).intersection(BOOKS["mi-pl"])
    assert [len(BOOKS[k]) for k in FINAL] == [25, 31]
    reports = {p: read(p, "report") for p in FINAL}
    summary = json.loads((OUTPUT / "summary.json").read_text())
    assert verdict(reports) == summary == json.loads((ROOT / "docs/data/withdrawal.json").read_text())["summary"]
    assert summary["passed"] and not summary["natural_observed"]
    assert (summary["retracted"], summary["errors"]) == (30, 84)
    reports["nl-sv"]["damage"]["v58"]["lost"] = 1
    assert not verdict(reports)["passed"]


@pytest.mark.parametrize("phase", SEED)
def test_withdrawal_release(phase):
    report, locked = read(phase, "report"), read(phase, "predictions")
    data = json.loads((ROOT / "docs/data/withdrawal.json").read_text())[phase]
    assert data["metrics"] == report and digest(locked) == report["predictions"]
    if phase == "ja-es":
        prior = short_data.read(phase, "predictions")
        assert prior["input"] == locked["input"]
        assert prior["natural"]["v57"]["matches"] == locked["full"]["v57"]
    for case in CASES if phase != "ja-es" else ("full",):
        entry, row = locked[case], report[case]
        old = {(r["left"], r["right"]) for r in entry["v57"]}
        assert len(old) == row["v57"]["correct"] + row["v57"]["wrong"]
        assert row["left"] == row["right"] == len(entry["ids"][0]) == len(entry["ids"][1])
        if case == "partial":
            assert row["truth"] == report["full"]["truth"] - 2 * (report["full"]["truth"] // 5)
        for method in ("mean", "v58"):
            m = row[method]
            pairs = {(r["left"], r["right"]) for r in entry[method]}
            assert pairs <= old and len(pairs) == len(entry[method])
            assert m["correct"] + m["lost"] == row["v57"]["correct"]
            assert m["wrong"] + m["retracted"] == row["v57"]["wrong"]
            assert m["correct"] + m["missed"] == row["truth"]
            assert m["held_left"] + len(pairs) == row["left"]
            assert m["changed"] == m["retracted"] + m["lost"] == len(old - pairs)
        samples = data["cases"][case]["samples"]
        assert sum(s["before"] != s["gold"] for s in samples) == row["v57"]["wrong"]
        assert sum(s["withdrawn"] for s in samples) == row["v58"]["changed"]
        if case in CONTROLS:
            assert not row["v58"]["changed"]
        for h in entry["audits"]:
            if h["after"] is not None:
                continue
            assert entry["withdrawal_ready"] and entry["reciprocal_count"] >= .2 * row["left"]
            assert h["audit"]["hits"] >= 3 and h["audit"]["trimmed"] > .32 and h["old"]["repeat"] < .30
            assert h["previous_decision"] == "unverified" and "candidate" not in h
            assert (h["left"], h["before"]) in old - pairs
