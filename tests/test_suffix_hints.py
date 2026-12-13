from babel.decode import suffix_hints
from babel.decode.engine import Decoder, decode
from babel.decode.report import render


def records():
    return [dict(doc=str(i // 10), sent=i % 10, tokens=[f"ka{i % 10}α", f"ka{(i+1) % 10}β", "read"],
                 complete_source=True, triple=None, best_guess=[0, 2, 1], status="undetermined",
                 reason_code="below_threshold", reason="low", roles={}) for i in range(50)]


def test_endings_require_alternating_stems_in_other_documents():
    rows = records()
    result = suffix_hints.predict(rows)
    assert result["profile"]["shared_stems"] == 10
    assert result["profile"]["endings"] == {"subject": ["α"], "object": ["β"]}
    assert len(result["predictions"]) == 100
    assert result["predictions"][0]["training_sentences"] == 40
    for row in rows[10:]:
        row["tokens"][1] = row["tokens"][1].replace("ka", "mi")
    result = suffix_hints.predict(rows)
    assert result["profile"]["shared_stems"] == 10
    assert all(h["doc"] != "0" for h in result["predictions"])
    assert not suffix_hints.predict(rows[10:])["profile"]


def test_excludes_claims_incomplete_rows_and_ambiguous_endings():
    rows = records()
    rows[0]["triple"] = dict(subject=0, predicate=2, object=1)
    rows[1]["complete_source"] = False
    rows[2]["best_guess"] = None
    rows[3]["tokens"][0] = "[…]"
    rows[4]["tokens"][1] = "β"
    rows[5]["best_guess"] = [1, 2, 0]
    result = suffix_hints.predict(rows)
    assert [(h["sent"], h["role"]) for h in result["predictions"] if h["doc"] == "0" and h["sent"] < 6] == [(3, "object"), (4, "subject")]
    clues = suffix_hints.transfer(result["profile"], [(("a", 1), ["xα", "yα", "zβ"])])
    assert [h["role"] for h in clues] == ["object"]


def test_no_evidence_when_one_document_or_one_repeated_form():
    rows = records()
    assert not suffix_hints.predict([dict(r, doc="only") for r in rows])["predictions"]
    assert not suffix_hints.predict([dict(r, tokens=rows[0]["tokens"]) for r in rows])["profile"]


def test_optional_suffix_output_is_separate(monkeypatch):
    rows = records()
    monkeypatch.setattr(Decoder, "grounded", lambda self: rows)
    public = {"documents": [{"id": "a", "sentences": ["kaα miβ read"]}]}
    base = decode(public)
    result = decode(public, {"suffix_hints": True})
    assert "suffix_hints" not in base and result["sentences"] == base["sentences"]
    assert result["summary"]["claimed"] == 0 and result["summary"]["suffix_hints"] == 100
    assert result["summary"]["sentences_with_suffix_hints"] == 50
    assert "主語候補 `ka0α`@0（語尾 `α`）" in render(result, max_sentences=1)
