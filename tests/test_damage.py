"""Regression checks for alignment ambiguity and the two frozen diagnostic trials."""
import json

import pytest

from babel.__main__ import main
from babel.chain.damage import audit, diagnose
from babel.experiments.chain_data import ROOT
from babel.experiments.damage import EDITS, OUTPUT
from babel.experiments.damage_publish import publish

PREFIX = [10, 30, 15, 52, 21, 64, 31, 77, 12, 57, 27, 89]
TAIL = [33, 80, 19, 62, 14, 53]


@pytest.mark.parametrize(("tail", "kind", "position"), [
    (TAIL, "clean", None),
    ([33, 19, 62, 14, 53], "missing", 13),
    ([33, 80, 8, 11, 62, 14, 53], "split", 14),
    ([33, 80, 81, 14, 53], "join", 14),
    ([33, 80, 62, 19, 14, 53], "swap", 14),
    ([33, 80, 62, 14, 53], "held", None),
])
def test_scale_independent_localization(tail, kind, position):
    result = diagnose(PREFIX + TAIL, [3*n for n in PREFIX + tail])
    assert (result["kind"], result["position"]) == (kind, position)


def test_unsupported_or_ambiguous_edits():
    assert diagnose(PREFIX + TAIL, PREFIX + [1, 2])["kind"] == "held"
    assert diagnose([10]*18, [10]*17)["reason"] == "close_rival"
    with pytest.raises(ValueError, match="positive"):
        diagnose(PREFIX + TAIL, PREFIX + [0]*6)


def doc(seq, name="d", field="lengths"):
    return {"documents": [{"id": name, field: seq}]}


def test_replay_missing_and_invalid_links():
    old = doc(["x"*n for n in PREFIX], field="sentences")
    new = doc(["x"*n for n in PREFIX[:6]], field="sentences")
    link = [{"left": "d", "right": "d"}]
    for side in (new, {"documents": []}):
        result = audit((old, old), (side, side), link)
        assert result["diagnostics"][0]["reason"] == "missing_or_reused"
        assert result["matches"] == link
    with pytest.raises(ValueError, match="one-to-one"):
        audit((old, old), (new, new), link * 2)
    with pytest.raises(ValueError, match="unknown"):
        audit((old, old), (new, doc(TAIL, "b")), link)


def test_diagnostic_cli_preserves_assignments(tmp_path):
    files = []
    prior = {"matches": [{"left": "d", "right": "d"}]}
    for i, data in enumerate([doc(PREFIX), doc(PREFIX), doc(TAIL), doc([33, 80, 81, 14, 53]), prior]):
        path = tmp_path / f"{i}.json"
        path.write_text(json.dumps(data))
        files.append(str(path))
    out = tmp_path / "report.json"
    args = ["cross-language", *files[:2], "--line-audit", *files[2:4], "--prior-links", files[4], "--out"]
    main([*args, str(out)])
    result = json.loads(out.read_text())
    assert result["diagnostic_only"] and result["matches"] == prior["matches"]
    assert result["diagnostics"][0]["kind"] == "join"
    with pytest.raises(SystemExit):
        main([*args, files[4]])


@pytest.mark.parametrize(("phase", "count"), [("dev", 49), ("final", 122)])
def test_frozen_predictions_and_public_evidence(phase, count):
    data = json.loads((ROOT / "docs/data/damage.json").read_text())[phase]
    assert len(json.loads((OUTPUT / f"{phase}-lengths.json").read_text())) == count
    assert publish(phase) == data
    assert data["metrics"]["passed"]
    for method in ("fixed", "v59"):
        for kind, row in data["metrics"][method].items():
            assert row["n"] == count == len(data["samples"][kind])
            if kind != "random":
                assert row["correct"] + row["held"] + row["wrong"] == count
    if phase == "final":
        assert sum(data["metrics"]["v59"][k]["correct"] for k in EDITS) == 302
