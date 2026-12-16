import json

import pytest

from babel.__main__ import main
from babel.experiments.boundary_data import CASES, SHIFTS
from babel.experiments.chain_data import ROOT, digest
from babel.experiments.cut_score import metrics, offset
from babel.experiments.lexical_data import FINAL, OUTPUT, SEED, read
from babel.experiments.lexical_score import METHODS, verdict


def dashboard():
    return json.loads((ROOT / "docs/data/lexical.json").read_text())


def test_precision_and_near_misses_both_matter():
    reports = {p: read(p, "report") for p in FINAL}
    result = verdict(reports)
    assert result == dashboard()["summary"] == json.loads((OUTPUT / "summary.json").read_text())
    assert result["selected"] == "pair"
    assert not result["tests"]["joint"]["near"]
    reports["sl-de"]["early"]["shuffled"]["exact"] += 150
    assert verdict(reports)["selected"] is None


@pytest.mark.parametrize("phase", SEED)
def test_unmarked_evidence_and_old_predictions(phase):
    locked, report = read(phase, "predictions"), read(phase, "report")
    study = dashboard()["studies"][phase]
    assert digest(locked) == report["predictions"] and report == study["metrics"]
    rows, examples = locked["rows"], study["examples"]
    assert len(rows) == len(CASES)*report["early"]["style"]["n"]
    assert len(examples) == len({e["index"] for e in examples}) == 2*report["early"]["style"]["n"]
    for row in rows:
        assert set(row) <= {"base", "order", "check", "cuts"}
        assert offset(row, "style") == offset(row, "v66")
        if "cuts" not in row:
            continue
        observed = row["check"]["observed"]
        for mode in METHODS[2:]:
            review = row["cuts"][mode]
            assert (review["cut"]-observed)*(row["check"]["cut"]-observed) > 0
            assert review["cut"] == (review["candidate"] if review["second_gain"] >= .005 else row["check"]["cut"])
            assert review["order_margin"] >= .025
            assert "style_bonus" not in review and "local_delta" not in review
            assert "evidence" in review and "prior_evidence" in review
    for e in examples:
        row = rows[e["index"]]
        if "cuts" in row:
            assert e["position"] == row["check"]["position"]
            assert e["cuts"] == {m: offset(row, m) for m in METHODS}
            assert e["evidence"] == {m: row["cuts"][m]["evidence"] for m in METHODS[2:]}
            assert e["priorPenalty"] == row["cuts"]["pair"]["prior_evidence"]["pair_penalty"]
        else:
            assert "cuts" not in e
    for c in SHIFTS:
        events = [(c, e["gold"], rows[e["index"]]) for e in examples if e["case"] == c]
        assert report[c] == {m: metrics(events, m) for m in METHODS}


def test_cli_requires_scope_and_separates_old_method(tmp_path):
    def store(name, data):
        p = tmp_path / name
        p.write_text(json.dumps(data))
        return str(p)

    def doc(s):
        return {"documents": [{"id": "d", "sentences": list(s)}]}

    first, tail = store("first", doc("abcdefghijkl")), store("tail", doc("mnopqr"))
    links = [{"left": "d", "right": "d"}]
    out = tmp_path / "out"
    args = ["cross-language", first, first, "--line-audit", tail, tail, "--prior-links", store("links", {"matches": links}),
            "--context-pairs", store("a", {"parallel": []}), "--confirm-pairs", store("b", {"parallel": []}),
            "--pair-cuts", "--out", str(out)]
    with pytest.raises(SystemExit):
        main(args)
    with pytest.raises(SystemExit):
        main([*args, "--check-boundaries", "all", "--refine-cuts"])
    main([*args, "--check-boundaries", "moves"])
    data = json.loads(out.read_text())
    assert data["version"] == "6.8" and data["matches"] == links and data["refine_cuts"] == "pair"
