from copy import deepcopy
from math import log

import pytest

from babel.chain.cut import cue, cues, learn_cues, refine_cuts, scales
from babel.experiments.cut_score import evaluate, metrics


def test_cue_model_uses_unique_pairs_only_and_ignores_spacing():
    rows = [["abc", "Hello there."], ["def", "Other words."]]
    model = learn_cues(rows)
    assert model == learn_cues(rows[::-1] + rows)
    assert model[(".", "upper")] == log(3)
    assert model[("", "lower")] == log(1/3)
    assert learn_cues([["abc", "Hello there."], ["abc", "Other words."]]) == {}
    assert cue(" \n。 ", "前") == ("。", "other")
    assert cues("a\t b.  C")[3] == [("", "lower"), (".", "upper")]
    assert cues("123") is None


def test_local_windows_are_confined_to_tail_and_include_one_neighbor():
    left, right = ["aaa"]*18, ["aaa"]*18
    left[12] = "a"*12
    assert scales(left, right, 12) == (0, log(2)/2)
    assert scales(left, right, 13) == (0, log(2)/4)
    assert scales(left, right, 14) == (0, 0)
    left[17] = "a"*12
    assert scales(left, right, 16) == (0, log(2)/2)


def test_secondary_can_only_veto_and_cannot_change_pair_or_direction(monkeypatch):
    from babel.chain import cut

    left = ["a b c d e f g h"]*18
    right = left.copy()
    right[13:15] = ["a b c", "d e f g. H a b c d e f g h"]
    old = {"supported": True, "position": 13, "cut": 8, "observed": 3, "gain": .1, "order_margin": .1}
    def options(*args, **kwargs):
        for k in (7, 8, 9):
            yield dict(old, cut=k, lexical_gain=.01, length_gain=.9)
    monkeypatch.setattr(cut, "candidates", options)
    calls = []
    def veto(x, y, start, end, weights):
        calls.append(end)
        return 0
    monkeypatch.setattr(cut, "gain", veto)
    initial = deepcopy((old, left, right))
    result = refine_cuts(left, right, ({}, None), ({}, None), old, style={(".", "upper"): 3}, modes=["style"])
    assert calls == [7] and result["style"]["candidate"] == 7 and result["style"]["cut"] == 8
    assert (old, left, right) == initial
    assert refine_cuts(left, right, None, None, {"supported": False}, style={}) == {}


def test_credit_requires_correct_pair_and_direction():
    row = {"check": {"supported": True, "position": 13, "observed": 3, "cut": 6},
           "cuts": {"style": {"candidate": 7, "cut": 7}}}
    events = [("early", [13, 7], row), ("early", [13, 6], row), ("late", [13, 7], row), ("early", [12, 7], row)]
    m = metrics(events, "style")
    assert m["won"] == m["lost"] == m["exact"] == 1
    assert m["near"] == m["correct"] == 2 and m["answered"] == 4
    with pytest.raises(ValueError, match="input mismatch"):
        evaluate({"input": "a"}, {"input": "b"}, {})


def test_refinement_preserves_evidence_and_abstentions(monkeypatch):
    from babel.chain import cut

    check = {"cut": 5, "rival_margin": .1, "position": 13, "second_gain": .02}
    original = {"kind": "boundary", "boundary_check": check}
    review = {"candidate": 7, "cut": 7, "second_gain": .03}
    monkeypatch.setattr(cut, "refine_cuts", lambda *a, **kw: {"style": review})
    result = cut.apply_style(None, None, None, None, original, {})
    assert result["previous"] == original and original["boundary_check"]["cut"] == 5
    assert result["boundary_check"] == {"cut": 7, "position": 13, "second_gain": .03}
    assert cut.apply_style(None, None, None, None, {"kind": "held"}, {}) == {"kind": "held"}


def test_cli_requires_boundary_scope(tmp_path):
    import json

    from babel.__main__ import main

    def store(name, value):
        path = tmp_path / name
        path.write_text(json.dumps(value))
        return str(path)

    def doc(rows):
        return {"documents": [{"id": "d", "sentences": list(rows)}]}

    a, b = store("a", doc("abcdefghijkl")), store("b", doc("mnopqr"))
    links = [{"left": "d", "right": "d"}]
    out = tmp_path / "out"
    args = ["cross-language", a, a, "--line-audit", b, b, "--prior-links", store("prior", {"matches": links}),
            "--context-pairs", store("first", {"parallel": []}), "--confirm-pairs", store("second", {"parallel": []}),
            "--refine-cuts", "--out", str(out)]
    with pytest.raises(SystemExit):
        main(args)
    main([*args, "--check-boundaries", "all"])
    data = json.loads(out.read_text())
    assert data["version"] == "6.7" and data["refine_cuts"] == "style" and data["matches"] == links
