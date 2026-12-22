from copy import deepcopy

import pytest

from babel.chain.local_cut import choose, score
from babel.chain.moved_words import movement
from babel.experiments.local_score import verify


def test_only_words_between_alternatives_count_in_either_direction():
    left, right = ["one common", "two common"], ["a", "internal b c d e"]
    weights = {("one", "inter"): .99, ("two", "d"): .2, ("common", "d"): 1.}
    model = weights, (set(), set())
    original = deepcopy((left, right, model))
    assert movement(left, right, 0, 5, model, baseline=4)["delta"] == -.2
    assert movement(left, right, 0, 4, model, baseline=5)["delta"] == .2
    assert movement(left, right, 0, 4, model, baseline=3)["delta"] == 0
    assert (left, right, model) == original
    for copied in [("a",), ("d", "e"), ("e",)]:
        assert movement(left, right, 0, 5, (weights, (set(), {copied})), baseline=4) == {"status": "overlap"}


def test_margins_missing_evidence_and_tie_breaks():
    option = dict(base=-.008, edges=.02, shuffle=-.02, words=-.1, rotate=.8)
    options = [dict(option, cut=k) for k in (12, 11, 9)]
    assert choose(10, options, "edges") == choose(10, options[::-1], "edges") == 9
    assert choose(10, options, "combined") == choose(10, options, "shuffle") == 10
    assert score(option, "rotate") == .025
    assert score(dict(option, edges=None), "combined") is None
    assert score(dict(option, words=None), "combined") is None
    assert score(dict(option, words=0), "combined") == .005
    assert choose(10, [], "words") == 10


def test_locked_predictions_cannot_reopen_or_reverse():
    with pytest.raises(ValueError, match="unexpected answer"):
        verify({"cuts": {}})
    row = {"check": {"supported": True, "cut": 12, "observed": 8},
           "cuts": {"pair": {"cut": 12}, "options": []}}
    for k in (12, 15, 10):
        row["cuts"]["options"] = [dict(cut=k, order_margin=.1, second_gain=.2)]
        with pytest.raises(ValueError, match="ineligible"):
            verify(row)
    row["cuts"]["pair"]["cut"] = 3
    with pytest.raises(ValueError, match="changed direction"):
        verify(row)
