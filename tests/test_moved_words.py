from copy import deepcopy

import pytest

from babel.chain.moved_words import associations, choose, decisions, movement
from babel.experiments.moved_data import metadata, split


def test_opposite_directions_and_equality_at_threshold():
    left, right = ["left both", "right both"], ["a b", "go go z"]
    model = {("left", "go"): .2, ("right", "go"): .1, ("both", "go"): 1.}, (set(), set())
    before = deepcopy((left, right, model))
    moved = movement(left, right, 0, 4, model)
    assert moved == {"status": "move", "count": 2, "distinct": 1, "origin": .1, "destination": .2, "delta": .1}
    back = movement(left, ["a b go go", "z"], 0, 2, model)
    assert back["status"] == "stay" and back["delta"] == -.1
    assert (left, right, model) == before
    assert movement(left, right, 0, 3, ({}, (set(), set())))["status"] == "uncertain"
    with pytest.raises(ValueError):
        movement(left, right, 0, 2, model)


def test_ambiguous_references_and_target_copies_do_not_vote():
    a = [["copy", "old"]]
    d = [["copy", "new"], ["one", "old"], ["A", "x"], ["B", "x"], ["C", "y"], ["D", "z"]]
    (weights, seen), (_, control) = associations(a, d+d, control_seed=4)
    assert seen == control == ({("c",), ("d",)}, {("y",), ("z",)})
    assert movement(["one", "two"], ["a", "b z"], 0, 2, (weights, seen)) == {"status": "overlap"}
    assert movement(["C", "two"], ["a", "b c"], 0, 2, (weights, seen)) == {"status": "overlap"}


def test_d_is_not_independent_when_unavailable_and_cannot_change_position():
    cuts = {"pair": {"cut": 17}, "position": {"status": "compared", "delta": .080},
            "real": {"status": "move"}, "rotated": {"status": "stay"}}
    result = decisions(cuts)
    assert result["first"] is None and result["rescue"] == result["joint"] == 17
    assert result["rotate_joint"] is None and result["rotate_rescue"] is None
    for status in ("overlap", "uncertain"):
        assert choose(17, True, status, "joint") is None and choose(17, False, status, "joint") == 17
    assert choose(17, False, "stay", "rescue") == 17
    assert choose(17, False, "stay", "joint") is None


def test_article_split_and_metadata_use_whole_articles():
    xml = b'<cesAlign><linkGrp fromDoc="en/a" toDoc="fr/b"><link/></linkGrp>'
    assert list(metadata(xml, "en-fr")) == [("en/a", "fr/b", 1)]
    records = {str(i): (i*18, i*18+18) for i in range(6)}
    lines = ["a b c d e"]*108
    panels, pairs, ids = split(records, lines, lines, 2, sizes=(1, 2, 3, 4))
    assert [len(p) for p in panels] == [1, 2, 3, 4] and len(pairs) == 2
    assert len(set().union(*ids.values())) == sum(map(len, ids.values())) == 6
