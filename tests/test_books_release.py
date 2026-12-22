import json

import pytest

from babel.chain.preserve_cut import THRESHOLDS
from babel.experiments.books_data import EXCLUDED, FINAL, OUTPUT, SEED, read
from babel.experiments.books_score import verdict
from babel.experiments.boundary_data import CASES, CONTROLS
from babel.experiments.chain_data import ROOT, digest
from babel.experiments.preserve_predict import decisions
from babel.experiments.preserve_score import METHODS, totals


def dashboard():
    return json.loads((ROOT / "docs/data/books.json").read_text())


def test_replication_excludes_development_supplement_and_duplicate_books():
    reports = {p: read(p, "report") for p in SEED}
    result = verdict(reports)
    assert result == verdict({p: reports[p] for p in FINAL})
    assert result == dashboard()["summary"] == json.loads((OUTPUT/"summary.json").read_text())
    assert result["selected"] is None
    assert {k for k, v in result["tests"]["first"].items() if not v} == {"clean"}
    assert result["sign"]["first"] == {"wins": 10, "losses": 0, "ties": 20, "p": 1/1024, "improved_pairs": 4}
    assert result["controls"]["clean"]["pair"]["n"] == 1486
    works = reports[FINAL[1]]["works"]
    row = works.pop(next(iter(works)))
    for name in (next(iter(reports[FINAL[0]]["works"])), next(iter(EXCLUDED))):
        works[name] = row
        with pytest.raises(ValueError, match="reused"):
            verdict(reports)
        del works[name]


@pytest.mark.parametrize("phase", SEED)
def test_panel_and_visible_exceptions_match_locked_predictions(phase):
    locked, report = read(phase, "predictions"), read(phase, "report")
    data = dashboard()
    study = data["studies"][phase]
    assert digest(locked) == report["predictions"]
    assert study["lines"] == locked["lines"] and data["thresholds"] == THRESHOLDS
    assert study["totals"] == totals({phase: report})
    assert study["controls"] == {c: report[c] for c in CONTROLS}
    assert study["works"] == report.get("works", {})
    rows, cases = locked["rows"], study["cases"]
    assert len(rows) == len(CASES)*report["clean"]["pair"]["n"]
    assert len({e["index"] for e in cases}) == len(cases)
    for row in rows:
        if "cuts" in row:
            assert row["decisions"] == decisions(row["cuts"])
            assert set(row["decisions"].values()) <= {None, row["cuts"]["pair"]["cut"]}
    for e in cases:
        row = rows[e["index"]]
        assert e["observed"] == row["check"]["observed"] and e["position"] == row["check"]["position"]
        assert e["decisions"] == row["decisions"] and e["joint"] == row["cuts"]["joint"]["cut"]
        for source in ("witness", "shuffled"):
            assert e[source] == {k: v.get("delta", v["status"]) for k, v in row["cuts"][source].items()}
    for mode in METHODS:
        stats = study["totals"][mode]
        clean = [e for e in cases if not e["gold"] and e["decisions"][mode] is not None]
        assert len(clean) == report["clean"][mode]["answered"]
        for name, work in study["works"].items():
            assert sum(e["work"] == name for e in clean) == work[mode]
        held = [e for e in cases if e["gold"] and e["decisions"][mode] is None]
        assert len(held) == stats["suspended"] == stats["prevented"]+stats["lost"]
        assert stats["lost"] == sum(e["gold"] == [e["position"], e["decisions"]["pair"]] for e in held)
        assert stats["n"] == stats["answered"]+stats["held"]
