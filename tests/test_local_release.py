import json

import pytest

from babel.chain.local_cut import MARGIN, score
from babel.experiments.alternative_score import totals
from babel.experiments.boundary_data import CASES, CONTROLS
from babel.experiments.chain_data import ROOT, digest
from babel.experiments.local_data import FINAL, OUTPUT, SEED, previous, read
from babel.experiments.local_score import METHODS, verdict, verify
from babel.experiments.moved_publish import check_partitions


def dashboard():
    return json.loads((ROOT/"docs/data/local.json").read_text())


def test_disjoint_articles_and_preregistered_verdict():
    groups = json.loads((OUTPUT/"partitions.json").read_text())
    assert set(groups) == set(SEED)
    check_partitions({**groups, **{"previous-"+p: g for p, g in previous().items()}})
    for p, group in groups.items():
        assert set(group) == {"A", "B", "C", "D", "test"}
        assert len(group["test"]) == (480 if p in FINAL else 120)
    reports = {p: read(p, "report") for p in SEED}
    result = verdict({p: reports[p] for p in FINAL})
    assert result == verdict(reports) == dashboard()["summary"] == json.loads((OUTPUT/"summary.json").read_text())
    assert result["totals"]["pair"]["n"] == 2880
    for c in CONTROLS:
        controls = result["controls"][c]
        assert {r["answered"] for r in controls.values()} == {controls["pair"]["answered"]}
        assert controls["pair"]["n"] == 1440


@pytest.mark.parametrize("phase", SEED)
def test_replay_changed_offsets_and_examples(phase):
    locked, report = read(phase, "predictions"), read(phase, "report")
    assert digest(locked) == report["predictions"]
    assert len(locked["rows"]) == len(CASES)*report["clean"]["pair"]["n"]
    data = dashboard()
    assert data["margin"] == MARGIN
    study = data["studies"][phase]
    assert study["totals"] == totals({phase: report}, methods=METHODS)
    assert study["controls"] == {c: report[c] for c in CONTROLS}
    for row in locked["rows"]:
        verify(row)
    examples = study["examples"]
    assert len(examples) == len({e["index"] for e in examples})
    for e in examples:
        row = locked["rows"][e["index"]]
        assert (row["check"]["position"], row["check"]["observed"]) == (e["position"], e["observed"])
        assert e["cuts"] == {m: row["cuts"][m]["cut"] for m in METHODS}
        assert e["aligned"] == (e["position"] == e["gold"][0] and
                                (e["cuts"]["pair"]-e["observed"])*(e["gold"][1]-e["observed"]) > 0)
        for shown, original in zip(e["options"], row["cuts"]["options"], strict=True):
            assert shown == {**original, "scores": {m: score(original, m) for m in METHODS[1:]}}
    old = study["totals"]["pair"]
    for mode, stats in study["totals"].items():
        changes = [e for e in examples if e["cuts"][mode] != e["cuts"]["pair"]]
        assert stats["changed"] == len(changes)
        assert stats["won"] == sum(e["aligned"] and e["cuts"][mode] == e["gold"][1] for e in changes)
        assert stats["lost"] == sum(e["aligned"] and e["cuts"]["pair"] == e["gold"][1] for e in changes)
        assert stats["exact"]-old["exact"] == stats["won"]-stats["lost"]
        assert stats["answered"] == old["answered"]
