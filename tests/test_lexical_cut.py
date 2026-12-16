from copy import deepcopy

import pytest

from babel.chain.lexical_cut import adjustment, learn_positions
from babel.experiments.lexical_data import plain


def test_plain_preserves_existing_word_boundaries_only():
    assert plain(" ÉTÉ :  22\nFin!  ß ") == "été fin ss"
    assert plain("abba") == "abba"


def test_no_credit_for_copies_or_ambiguous_sources():
    rows = [["a", "First middle end"], ["b", "First next end"]]
    model = learn_positions(rows)
    assert model == learn_positions(rows + rows[::-1] + [["c", "blank"], ["c", "other"]])
    assert model.lines == 2 and model.tokens == 6
    assert model.evidence("end", "first")["edge_bonus"] > 0
    assert model.evidence("first", "end")["edge_bonus"] < 0
    assert model.evidence("new", "other")["edge_bonus"] == 0
    assert learn_positions([]).evidence("a", "b")["pair_penalty"] == 0
    assert learn_positions([["a", "b"]]).evidence("b", "b")["expected"] == 0


def test_repeated_internal_pair_is_not_a_good_cut():
    rows = [[c, f"{c} one two three {c}"] for c in "abcdefgh"]
    before = deepcopy(rows)
    model = learn_positions(rows)
    words = ("one", "two")
    edge, evidence = adjustment(model, words, 1, "edge")
    pair = adjustment(model, words, 1, "pair")[0]
    joint = adjustment(model, words, 1, "joint")[0]
    assert evidence["adjacent"] == 8 and evidence["expected"] == 2
    assert pair < 0 and edge < 0 and joint == pytest.approx(edge + pair)
    assert model.evidence("a", "one")["pair_penalty"] == 0
    shuffled = learn_positions(rows, shuffle_seed=1680)
    assert shuffled == learn_positions(rows[::-1], shuffle_seed=1680)
    assert shuffled.frequency == model.frequency and shuffled.adjacent != model.adjacent
    assert rows == before
