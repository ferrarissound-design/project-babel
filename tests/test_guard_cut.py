import pytest

from babel.chain.guard_cut import decide
from babel.chain.moved_words import movement
from babel.experiments.guard_score import verify


def test_only_the_extended_end_votes_and_can_reverse_the_moved_word():
    left = ["one", "two"]
    right = ["outer fit a b c d", "go more"]
    model = {("two", "outer"): .95, ("one", "a"): .4, ("two", "go"): .2}, (set(), set())
    assert movement(left, right, 0, 7, model)["delta"] == -.2
    trace = movement(left, right, 0, 7, model, window=5)
    assert trace["delta"] == .2 and trace["count"] == 5
    right = ["more go", "d c b a fit outer"]
    assert movement(left, right, 0, 1, model, window=5)["delta"] == -.2
    assert movement(left, right, 0, 1, model)["delta"] == .2
    with pytest.raises(ValueError):
        movement(left, right, 0, 1, model, window=0)


def test_short_extended_row_never_wraps_and_replay_blocks_fallback():
    left, right = ["first", "last"], ["a", "x y z"]
    model = {("first", "a"): .1, ("last", "z"): .5}, (set(), set())
    trace = movement(left, right, 0, 2, model, window=5)
    assert trace["count"] == 2 and trace["status"] == "move"
    for copy in [("a",), ("a", "x"), ("a", "x", "y")]:
        assert movement(left, right, 0, 2, ({}, (set(), {copy})), baseline=3, window=5) == {"status": "overlap"}


def test_unknown_and_counterevidence_are_distinct():
    cuts = {"pair": {"cut": 12}, "combined": {"cut": 14},
            "guard": {"prior": .1, "real": {"status": "uncertain"}, "rotated": {"status": "move"}}}
    assert decide(cuts, "window") == 12
    assert decide(cuts, "fallback") == decide(cuts, "rotate_window") == 14
    for status in ("stay", "overlap"):
        cuts["guard"]["real"]["status"] = status
        assert decide(cuts, "fallback") == 12
    cuts["combined"]["cut"] = 12
    assert decide(cuts, "rotate_window") == 12
    with pytest.raises(ValueError, match="scope"):
        verify({"check": {"observed": 5, "supported": True, "cut": 12}, "cuts": {**cuts, "options": []}})
