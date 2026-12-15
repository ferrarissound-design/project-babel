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
