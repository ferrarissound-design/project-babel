from copy import deepcopy
from random import Random

import pytest

from babel.chain.block_moves import inspect_order
from babel.chain.boundary import apply_boundary, compete, inspect_boundary
from babel.chain.context_audit import forms, recovered_pair
from babel.experiments.boundary_data import change
from babel.experiments.boundary_score import correct, evaluate, metrics


@pytest.mark.parametrize("case", ["early", "late"])
def test_two_directions_cut_preserves_sequence_and_prior(case):
    left = [" ".join(chr(97+i)+chr(97+j) for j in range(10)) for i in range(18)]
    right, gold = change(case, left, Random(66))
    assert forms(" ".join(left)) == forms(" ".join(right))
    model = ({(w, w): .6 for w in forms(" ".join(left))}, (set(), set()))
    base, scores = inspect_order(left, right, model, recovered_pair(left, right, model))
    original = deepcopy((base, scores, left, right))
    check = inspect_boundary(left, right, model, model, base, scores)
    assert check["supported"] and correct(case, gold, check)
    assert check["cut"] == 10 and check["observed"] == (4 if case == "early" else 16)
    result = apply_boundary(base, check)
    assert result["previous"] == base and result["kind"] == "boundary"
    assert (base, scores, left, right) == original
    for b in [({}, (set(), set())), (model[0], ({tuple(forms(left[12]))}, set()))]:
        rejected = inspect_boundary(left, right, model, b, base, scores)
        assert not rejected["supported"] and rejected["cut"] == check["cut"]
        assert apply_boundary(base, rejected)["kind"] == base["kind"]
    assert inspect_boundary(left, right, model, model, base, None) is None
    assert apply_boundary(base, None) == base


def test_alternative_pairs_directions_and_order_margins():
    scores = [[0.]*6 for _ in range(6)]
    a = {"position": 13, "observed": 8, "cut": 12, "gain": .1}
    assert compete([a, dict(a, cut=13)], scores)["cut"] == 12
    assert compete([a, dict(a, cut=4)], scores) is None
    assert compete([a, dict(a, position=14, gain=.081)], scores) is None
    scores[0][1] = .075
    assert compete([a, dict(a, position=14, gain=.08)], scores)["order_margin"] == .025
    scores[0][1] = .076
    assert compete([a], scores) is None


def test_near_is_not_exact_and_unconfirmed_is_not_an_answer():
    check = {"position": 13, "observed": 4, "cut": 9, "supported": False}
    row = {"base": ["swap", 13], "check": check}
    case = [([13, 10], row)]
    assert metrics(case, "early", "both")["held"] == 1
    m = metrics(case, "early", "primary")
    assert m["correct"] == m["near"] == m["saved"] == 1 and not m["exact"]
    assert metrics(case, "late", "primary")["wrong"] == 1
    assert metrics([(13, row)], "swap", "primary")["lost"] == 1
    with pytest.raises(ValueError, match="input mismatch"):
        evaluate({"input": "a"}, {"input": "b"}, {})
