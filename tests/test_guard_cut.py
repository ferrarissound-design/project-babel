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


def test_selected_offset_gets_its_own_scores_and_retains_prior(monkeypatch):
    from babel.chain import cut
    from babel.chain.guard_cut import apply_guard

    check = {"position": 13, "observed": 4, "cut": 9, "gain": .8, "rival_margin": .4, "second_gain": .15,
             "order_margin": .3, "supported": True, "length_gain": .67, "lexical_gain": .733}
    decision = {"kind": "boundary", "position": 13, "boundary_check": check}
    frozen = {"pair": {"cut": 10, "gain": .72}, "combined": {"cut": 11}, "fallback": {"cut": 11},
              "options": [{"cut": 11, "order_margin": .1, "second_gain": .06}]}
    chosen = {"position": 13, "observed": 4, "cut": 11, "gain": .6, "length_gain": .7, "lexical_gain": .53}
    monkeypatch.setattr(cut, "eligible_cuts", lambda *args: [(chosen, .1)])

    def run(item):
        return apply_guard([], [], None, None, item, lambda *args: frozen)

    result = run(decision)
    assert result["boundary_check"] == {**chosen, "order_margin": .1, "second_gain": .06, "supported": True}
    assert result["previous"]["boundary_check"]["cut"] == 10
    assert result["previous"]["previous"] == decision
    assert check["cut"] == 9 and check["rival_margin"] == .4
    frozen["fallback"]["cut"] = 10
    restored = run(decision)
    assert restored["boundary_check"] == result["previous"]["boundary_check"]
    assert restored["guard_review"]["selected"] == 10
    assert run({"kind": "held"}) == {"kind": "held"}
