"""Offline regression checks for preregistered scores and dashboard traces."""
import json

import pytest

from babel.experiments.chain_data import ROOT, digest
from babel.experiments.recheck_data import CASES
from babel.experiments.short_data import BOOKS, FINAL, OUTPUT, SEED, read
from babel.experiments.short_score import METHODS, verdict


def test_short_verdict():
    reports = {phase: read(phase, "report") for phase in FINAL}
    assert not set(BOOKS["fi-zh"]).intersection(BOOKS["fr-hu"])
    assert [len(BOOKS[p]) for p in FINAL] == [25, 31]
    summary = json.loads((OUTPUT / "summary.json").read_text())
    assert verdict(reports) == summary == json.loads((ROOT / "docs/data/short-review.json").read_text())["summary"]
    assert summary["passed"] and summary["changes"] == summary["lost"] == 0
    reports["fi-zh"]["natural"]["v57"]["corrected"] = 0
    assert not verdict(reports)["passed"]


@pytest.mark.parametrize("phase", SEED)
def test_short_release(phase):
    report, locked = read(phase, "report"), read(phase, "predictions")
    data = json.loads((ROOT / "docs/data/short-review.json").read_text())[phase]
    assert data["metrics"] == report and digest(locked) == report["predictions"]
    for name in CASES if phase != "ja-es" else ("natural",):
        entry, stats = locked[name], report[name]
        prior = {r["left"]: r["right"] for r in entry["prior"]}
        assert len(prior) == stats["prior"]["correct"] + stats["prior"]["wrong"]
        swaps = sum(prior[r["left"]] != r["right"] for r in locked["natural"]["prior"])
        assert swaps == (2*(15*len(prior)//200) if name == "stress" else 0)
        for method in METHODS:
            m, rows = stats[method], entry[method]["matches"]
            after = {r["left"]: r["right"] for r in rows}
            assert after.keys() <= prior.keys()
            assert len(after) == len(rows) == len(set(after.values())) == m["correct"] + m["wrong"]
            assert m["changed"] == sum(prior[k] != after.get(k) for k in prior)
            assert m["correct"] == stats["prior"]["correct"] + m["corrected"] - m["lost"]
            assert m["correct"] + m["missed"] == report["truth"]
            if name in ("missing", "replay") or method == "v56":
                assert after == prior
        if name in data["examples"]:
            examples = data["examples"][name]
            assert sum(h["before"] != h["gold"] for h in examples) == stats["prior"]["wrong"]
            assert sum(h["after"] == h["gold"] for h in examples) == stats["v57"]["corrected"]
            for h in examples:
                assert all(len(seq) <= 6 for seq in h["profiles"])
                assert h["after"] == after.get(h["left"])
                if h["decision"] == "replaced":
                    assert h["candidate"]["shared"] >= 4 and h["old"]["shared"] > 0
                    assert h["after"] == h["candidate"]["right"]
