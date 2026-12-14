import json

import pytest

from babel.__main__ import main
from babel.decode import fusion


def record(j=0, positions=(0, 1, 2), p=.6, concept="ruler"):
    return dict(doc="d", sent=j, tokens=["ka", "mi", "su"], complete_source=True,
                concepts=dict(subject=concept, predicate="take", object="rice"),
                evidence={"subject": {"anchor": .98}, "predicate": {"lexical_mass": 1, "concept_mass": 3}},
                triple=None, best_guess=list(positions), calibrated_confidence=p)


def test_alignment_by_sentence_and_conflict():
    a = [record(), record(1, p=.2), record(2)]
    b = [record(2, positions=(2, 1, 0)), record(1), record(p=.4)]
    rows = fusion.combine(a, b, .45)
    assert [r["reason"] for r in rows] == ["agreement", "low_score", "model_conflict"]
    assert rows[0]["words"] == a[0]["tokens"]
    assert fusion.summarize(rows)["claimed"] == 1
    with pytest.raises(ValueError):
        fusion.combine(a, b[:2], .45)
    with pytest.raises(ValueError):
        fusion.combine(a, a[:2] + [record()], .45)
    with pytest.raises(ValueError):
        fusion.combine(a, b[:2] + [dict(record(), tokens=["x"])], .45)


def test_conflicting_grammar_can_never_override_strong_decision(monkeypatch):
    monkeypatch.setattr(fusion, "_rules", lambda records: {("d", 0): [0, 2, 1]})
    low = [record(p=.1)]
    high = [record(p=.9)]
    assert fusion.combine(low, low, .45)[0]["reason"] == "marker_pair"
    assert fusion.combine(low, low, .45, allow_patterns=False)[0]["selected"] is None
    assert fusion.combine(high, high, .45)[0]["reason"] == "rule_conflict"
    assert not fusion.combine(high, low, .45)[0]["selected"]


def test_context_no_recursion_cross_document_or_silent_conflicts():
    a = [record(), record(3, concept="priest")]
    rows = fusion.combine(a, a, .45)
    sentences = [(("d", i), ["ka", "mi"]) for i in range(7)] + [(("another", 1), ["ka"])]
    result = fusion.context(rows, a, sentences)
    assert [h["sent"] for h in result["clues"]] == [4, 5]
    assert result["clues"][0]["sources"] == {"priest": [3]}
    assert [h["sent"] for h in result["conflicts"]] == [1, 2]
    assert result["conflicts"][0]["sources"] == {"ruler": [0], "priest": [3]}


def test_v3_cli_handles_missing_evidence(tmp_path):
    src = tmp_path / "in.json"
    src.write_text(json.dumps({"documents": [{"id": "d", "sentences": ["a b c"]}]}))
    out = tmp_path / "out.json"
    main(["decode", str(src), "--v3", "--out", str(out), "--threshold", "0.8"])
    layer = json.loads(out.read_text())["v3"]
    assert layer["summary"]["eligible"] == 0 and not layer["allow_patterns"]
    assert "v3 統合結果" in out.with_suffix(".md").read_text()


def test_rule_cannot_transfer_lexical_evidence_from_another_position():
    source = record()
    row = fusion.combine([source], [source], .45)[0]
    matches = [(("d", 1), ["ka"])]
    row["reason"] = "marker_pair"
    assert fusion.context([row], [source], matches)["clues"]
    row["selected"] = [1, 0, 2]
    assert not fusion.context([row], [source], matches)["clues"]


def test_example_recovers_synthetic_order_and_meanings():
    from pathlib import Path

    from babel.decode.engine import decode

    public = json.loads((Path(__file__).resolve().parents[1] / "examples/v3/corpus.json").read_text())
    result = decode(public, {"v3": True})
    layer = result["v3"]
    assert layer["summary"]["eligible"] == 108
    assert all(row["selected"] == [0, 4, 2] for row in layer["decisions"])
    words = "tala nimi kura hanu sere puso reco mina dora banu lome yaku mese kelte viku pelo sadi gume"
    meanings = "king queen farmer merchant child priest sailor hunter scribe soldier teacher artist see greet help follow teach thank"
    glossary = dict(zip(words.split(), meanings.split(), strict=True))
    assert layer["context"]["clues"] and not layer["context"]["conflicts"]
    for h in layer["context"]["clues"]:
        assert h["sent"] % 4 == 3
        assert list(h["sources"]) == [glossary[h["token"]]]
