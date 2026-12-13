from babel.decode import case_patterns as cp
from babel.decode.engine import decode
from babel.decode.report import render


def records():
    return [dict(doc=f"d{i // 10}", sent=i % 10, tokens=[f"s{i}", "α", f"o{i}", "β", f"v{i}", "γ"],
                 complete_source=True, triple=None, best_guess=[0, 4, 2]) for i in range(50)]


def test_markers_are_learned_outside_the_current_document():
    rows = records()
    rows[0]["best_guess"] = [1, 3, 2]
    rows[1]["triple"] = {"subject": 0, "predicate": 4, "object": 2}
    result = cp.predict(rows)
    first = result["predictions"][0]
    assert first["training_sentences"] == 40
    assert first["triple"] == {"subject": 0, "predicate": 4, "object": 2}
    assert first["following"] == {"subject": "α", "predicate": "γ", "object": "β"}
    assert len(result["predictions"]) == 49
    assert cp.predict(rows[:-1])["predictions"][0]["doc"] != "d0"
    assert not cp.predict([dict(r, doc="only") for r in rows])["predictions"]


def test_transfer_requires_unambiguous_markers_and_local_context():
    pattern = cp.predict(records())["pattern"]
    sentences = ["x α y β z γ", "x α y β z γ α", "x β y α z γ", "x α y β z δ",
                 "x α y β […] γ", "x α y β z γ a b c", "x α y β", "x α β z γ"]
    results = cp.transfer(pattern, [(("t", i), s.split()) for i, s in enumerate(sentences)])
    assert [r["sent"] for r in results] == [0]
    assert results[0]["triple_tokens"]["predicate"] == "z"
    assert cp.transfer(None, []) == []


def test_no_profile_when_argument_contexts_coincide():
    rows = records()
    for r in rows:
        r["tokens"][3] = "α"
    assert cp.predict(rows)["pattern"] is None


def test_optional_pattern_report_preserves_claims_and_respects_hypotheses(monkeypatch):
    from babel.decode.engine import Decoder

    monkeypatch.setattr(Decoder, "grounded", lambda self: [
        dict(r, status="undetermined", reason_code="below_threshold", reason="low", roles={}) for r in records()])
    public = {"documents": [{"id": "new", "sentences": ["x α y β z γ"]}]}
    base = decode(public)
    result = decode(public, {"case_patterns": True})
    assert "case_patterns" not in base
    assert result["sentences"] == base["sentences"] and result["word_order"] == base["word_order"]
    assert result["summary"]["claimed"] == 0 and result["summary"]["case_candidates"] == 50
    assert result["summary"]["case_untranslated"] == 1
    assert "主語 `x`@0（直後 `α`）" in render(result)
    assert not decode(public, {"case_patterns": True}, hypotheses=False)["case_patterns"]["untranslated"]
