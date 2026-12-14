import json

import pytest

from babel.__main__ import main
from babel.chain.realign import align_rows, realign
from babel.experiments.chain_data import corpus
from babel.experiments.realign_score import measures


def rows(*strings):
    return [s.split() for s in strings]


def test_find_unknown_ids_and_hold_unrelated_documents():
    left = corpus({"a": rows("t u v w x"), "b": rows("a b c d e f g"), "c": rows("1 2 3 4")})
    right = corpus({"a": rows("a b c d e f g"), "b": rows("t u v w x"), "c": rows("4 3 2 1")})
    data = realign(left, right)
    assert [(r["left"], r["right"]) for r in data["matches"]] == [("a", "b"), ("b", "a")]
    assert data["held_left"] == data["held_right"] == ["c"]


def test_duplicate_and_ambiguous_rows_are_not_forced():
    doc = rows("a b c d")
    dup = corpus({"a": doc, "b": doc})
    single = corpus({"a": doc})
    assert not realign(dup, single)["matches"]
    assert not realign(single, dup)["matches"]
    assert not align_rows(doc + doc, doc)
    assert not align_rows(doc, doc + doc)
    assert not align_rows(rows("[MASK] […] [MASK]"), rows("[MASK] […] [MASK]"))


def test_split_join_swap_deletion_and_noise():
    left = rows("a b c d e f", "n o p", "q r s", "t u v", "w x y", "gone forever", "1 2 3 4 5")
    right = rows("a b c", "d e f", "n o p q r s", "w x y", "t u v", "1 2 [MASK] 4 5")
    result = realign(corpus({"x": left}), corpus({"y": right}))["matches"][0]
    assert result["held_left"] == [5] and result["held_right"] == []
    assert [(e["left"], e["right"], e["kind"]) for e in result["links"]] == [
        ([0], [0, 1], "split"), ([1, 2], [2], "join"), ([3], [4], "swap"), ([4], [3], "swap"), ([6], [5], "same")]
    assert result["links"][-1]["shared"] == 4


def test_unmatched_and_empty():
    assert align_rows([], rows("a b c")) == []
    assert realign(corpus({"x": []}), corpus({}))["held_left"] == ["x"]
    assert not realign(corpus({"x": rows("a b c d e")}), corpus({"x": rows("e d c b a")}))["matches"]
    assert measures(set(), set())["precision"] is None
    assert measures({1, 3}, {1, 2}) == {"correct": 1, "missed": 1, "wrong": 1, "precision": .5, "recall": .5, "f1": .5}


def test_cli_refuses_to_overwrite_inputs(tmp_path):
    files = [tmp_path / n for n in ("x.json", "y.json", "out.json")]
    for path in files[:2]:
        path.write_text(json.dumps(corpus({path.name: rows("w x y z")})))
    args = ["realign", str(files[0]), str(files[1]), "--out"]
    for path in files[:2]:
        with pytest.raises(SystemExit):
            main([*args, str(path)])
    main([*args, str(files[-1])])
    assert json.loads(files[-1].read_text())["matches"][0]["right"] == "y.json"
