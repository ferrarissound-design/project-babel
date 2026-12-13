import math

from babel.decode.engine import Decoder, decode
from babel.decode.hints import supported_roles
from babel.decode.report import render
from babel.experiments.role_hints import score


def test_hint_requires_support_and_marginal_and_respects_abstention():
    features = {"s_marg": .95, "s_anchor": .9, "o_marg": .94, "o_anchor": 1,
                "v_marg": .99, "v_anchor": 0, "v_lex": math.log1p(2), "v_concept": math.log1p(2.3)}
    assert supported_roles(features) == [(0, "anchor"), (1, "lexicon")]
    features["v_concept"] = math.log1p(4)
    assert supported_roles(features) == [(0, "anchor")]
    assert supported_roles(None) == []
    row = dict(doc="a", sent=0, source_full=True, selected=None, best=[0, 1, 2], meta=features)
    rows = [row, dict(row, selected=row["best"]), dict(row, source_full=False), dict(row, sent=1, best=None)]
    result = score(rows, {("a", 0): [{"deprel": "nsubj"}]})
    assert result["pending"] == 2 and result["covered"] == 1
    assert result["roles"]["subject"] == {"total": 1, "correct": 1}
    assert result["roles"]["object"]["total"] == 0


def test_hints_are_only_shown_for_pending_translated_sentences():
    public = {"documents": [{"id": "a", "sentences": ["ka to mi"]}]}
    d = Decoder(public, {"calibration": "off"}).fit()
    triple = (0, 1, 2)
    comb = dict(marg={"S": [.99, .01, 0, 0], "V": [.05, .9, .05], "O": [0, 0, .98, .02]},
                p=.4, best=triple, agree=1, runs=1, alts=[(triple, .4)],
                evidence={"S": {"anchor": .97}, "V": {}, "O": {"lexical_mass": 2, "concept_mass": 2}})
    args = (("a", 0), ["ka", "to", "mi"], comb, None)
    pending = d._record(*args, "translation", .5, True)
    assert pending["triple"] is None and pending["status"] == "undetermined"
    assert [(h["role"], h["token"]) for h in pending["role_hints"]] == [("subject", "ka"), ("object", "mi")]
    assert "role_hints" not in d._record(*args, "structure", .5, True)
    assert "role_hints" not in d._record(*args, "translation", .3, True)
    assert "role_hints" not in d._record(*args, "translation", .5, False)
    report = decode(public)
    report["sentences"] = [pending]
    md = render(report)
    assert "主語候補 `ka`@0（文字対応）" in md and "目的語候補 `mi`@2（語彙の反復）" in md


def test_smooth_grammar_cli_and_threshold_override(tmp_path):
    import json

    from babel.__main__ import main

    source = tmp_path / "input.json"
    source.write_text(json.dumps({"documents": [{"id": "d", "sentences": ["a b c"]}]}))
    out = tmp_path / "decoded.json"
    args = ["decode", str(source), "--out", str(out), "--smooth-grammar"]
    main(args)
    cfg = json.loads(out.read_text())["config"]
    assert cfg["feature_smoothing"] == 100 and cfg["claim_threshold"] == 0.5
    main(args + ["--threshold", "0.75"])
    assert json.loads(out.read_text())["config"]["claim_threshold"] == 0.75
