import json

import pytest

from babel.chain.moved_words import MARGIN, decisions
from babel.experiments.boundary_data import CASES, CONTROLS
from babel.experiments.chain_data import ROOT, digest
from babel.experiments.moved_data import FINAL, OUTPUT, SEED, read
from babel.experiments.moved_publish import check_partitions
from babel.experiments.moved_score import METHODS, totals, verdict


def dashboard():
    return json.loads((ROOT/"docs/data/moved.json").read_text())


def test_partitions_and_final_verdict():
    groups = json.loads((OUTPUT/"partitions.json").read_text())
    assert set(groups) == set(SEED)
    check_partitions(groups)
    reports = {p: read(p, "report") for p in SEED}
    for phase, group in groups.items():
        assert set(group) == {"A", "B", "C", "D", "test"}
        assert reports[phase]["articles"] == {k: len(v) for k, v in group.items()}
        assert len(group["test"]) == (540 if phase in FINAL else 120)
    result = verdict(reports)
    assert result == verdict({p: reports[p] for p in FINAL})
    assert result == dashboard()["summary"] == json.loads((OUTPUT/"summary.json").read_text())
    assert result["controls"]["clean"]["pair"]["n"] == 1620
    groups["en-it"]["test"][0] = groups["en-de"]["D"][0]
    with pytest.raises(ValueError, match="twice"):
        check_partitions(groups)


@pytest.mark.parametrize("phase", SEED)
def test_traces_and_aggregate_reversals(phase):
    report, locked = read(phase, "report"), read(phase, "predictions")
    data = dashboard()
    study = data["studies"][phase]
    assert data["margin"] == MARGIN
    assert digest(locked) == report["predictions"]
    assert len(locked["rows"]) == len(CASES)*report["clean"]["pair"]["n"]
    assert study["lines"] == locked["lines"] and study["associations"] == locked["associations"]
    assert study["totals"] == totals({phase: report})
    assert study["changes"] == report["changes"]
    assert study["controls"] == {c: report[c] for c in CONTROLS}
    for row in locked["rows"]:
        if not row.get("check", {}).get("supported"):
            assert "decisions" not in row
            continue
        assert row["decisions"] == decisions(row["cuts"])
        assert set(row["decisions"]) == set(METHODS)
        assert set(row["decisions"].values()) <= {row["cuts"]["pair"]["cut"], None}
        for source in ("real", "rotated"):
            trace = row["cuts"][source]
            assert trace["status"] in {"move", "stay", "overlap", "uncertain"}
            if "delta" in trace:
                assert trace["count"] == abs(row["check"]["observed"]-row["decisions"]["pair"])
                assert 1 <= trace["distinct"] <= trace["count"]
    examples = study["examples"]
    assert len(examples) == len({e["index"] for e in examples})
    for e in examples:
        row = locked["rows"][e["index"]]
        assert e["decisions"] == row["decisions"]
        assert e["observed"] == row["check"]["observed"] and e["position"] == row["check"]["position"]
        assert e["edge"] == row["cuts"]["position"].get("delta")
        for k in ("real", "rotated"):
            assert e[k] == row["cuts"][k]
    for mode in METHODS:
        s, t = study["totals"][mode], study["totals"]["first"]
        c = report["changes"][mode]
        assert s["exact"]-t["exact"] == c["restored_exact"]-c["held_exact"]
        assert s["answered"]-t["answered"] == (c["restored_exact"]+c["restored_wrong"]
                                              -c["held_exact"]-c["held_wrong"])
        assert sum(e["gold"] is None and e["decisions"][mode] is not None for e in examples) == report["clean"][mode]["answered"]
        counts = dict.fromkeys(c, 0)
        for e in examples:
            d = e["decisions"]
            if d[mode] == d["first"]:
                continue
            if e["gold"] is None:
                counts["clean_added" if d["first"] is None else "clean_removed"] += 1
            else:
                exact = [e["position"], d["pair"]] == e["gold"]
                counts[("restored_" if d["first"] is None else "held_")+("exact" if exact else "wrong")] += 1
        assert counts == c


def test_post_scoring_breakdown_for_restored_proposals():
    examples = [e for p in FINAL for e in dashboard()["studies"][p]["examples"]]
    for mode in ("joint", "rescue"):
        restored = [e for e in examples if e["gold"] and e["decisions"]["first"] is None
                    and e["decisions"][mode] is not None]
        adjustments = [abs(e["decisions"][mode]-e["observed"])-abs(e["gold"][1]-e["observed"])
                       for e in restored if e["position"] == e["gold"][0]
                       and (e["decisions"][mode]-e["observed"])*(e["gold"][1]-e["observed"]) > 0]
        assert len(restored) == 144 and len(adjustments) == 140
        assert adjustments.count(0) == 5
        assert sum(n > 0 for n in adjustments) == 83
        assert sum(n < 0 for n in adjustments) == 52
        assert sum(1 <= abs(n) <= 2 for n in adjustments) == 105


def test_gate_requires_rescue_without_restoring_false_clean_proposals():
    reports = {phase: read(phase, "report") for phase in FINAL}
    result = verdict(reports)
    assert result["selected"] is None
    assert {k for k, passes in result["tests"]["rescue"].items() if not passes} == {"clean", "clean_vs_first"}
    # Counterfactual counts only. Even matching C's 19 proposals misses the 30% reduction.
    reports["en-de"]["clean"]["rescue"]["answered"] -= 4
    assert verdict(reports)["selected"] is None
    reports["en-de"]["clean"]["rescue"]["answered"] -= 1
    assert verdict(reports)["selected"] == "rescue"
    for report in reports.values():
        for case in ("early", "late"):
            report[case]["rotate_rescue"]["exact"] = report[case]["rescue"]["exact"]
    assert verdict(reports)["selected"] is None
