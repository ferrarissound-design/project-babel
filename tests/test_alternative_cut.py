from copy import deepcopy

import pytest

from babel.chain.alternative_cut import alternatives, assess, shortlist, witness
from babel.experiments.alternative_predict import choices


def test_copied_ambiguous_and_missing_witnesses_never_vote():
    a, b = [["a", "hi"], ["a", "ho"]], [["b", "it"]]
    c = [["a", "c"], ["z", "it"], ["k", "same"], ["l", "same"], ["n", "independent"]]
    source = witness(a, b, c+c)
    assert source.positions.lines == 1 and source.right == {("indep",)}
    empty = witness(a, b, a+b)
    assert assess([], [], {}, 3, 4, empty) == {"status": "empty"}
    assert alternatives(None, None, None, None, {"supported": False}, positions=None, source=None) == {}
    with pytest.raises(ValueError):
        witness(a, b, [["bad"]])


@pytest.mark.parametrize("line", [["left", "z"], ["x", "a b"], ["x", "a b c"], ["x", "c d e"], ["x", "d e"]])
def test_cannot_use_a_copy_of_either_reconstruction(line):
    source = witness([], [], [line])
    result = assess(["left", "right"], ["a", "b c d e"], {"position": 0, "observed": 1}, 2, 3, source)
    assert result == {"status": "overlap"}
    assert shortlist(2, 3, result, .005) == [2]


def test_frozen_first_answer_and_thresholds():
    cuts = {"pair": {"cut": 9, "candidate": 10}, "joint": {"cut": 7, "candidate": 5},
            "witness": {"status": "compared", "delta": .005}, "shuffled": {"status": "compared", "delta": .03}}
    prior = deepcopy(cuts)
    assert choices(cuts) == {"pair": [9], "all": [9, 7], "main": [9, 7], "strict": [9],
                             "shuffle_main": [9, 7], "shuffle_strict": [9, 7]}
    assert cuts == prior
    assert shortlist(9, 7, dict(cuts["witness"], delta=.004999), .005) == [9]
    assert shortlist(9, 9, {"status": "same"}, .005) == [9]
