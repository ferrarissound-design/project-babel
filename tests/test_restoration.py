import json
from copy import deepcopy

import pytest

from babel.__main__ import main
from babel.chain.block_moves import families, order_scores
from babel.chain.restoration import placement, refine, restoration, review_edges
from babel.experiments.restore_score import evaluate, placements


def test_all_disordered_permutations_restore_in_the_correct_direction():
    for order, _ in families()["disorder"]:
        scores = [[float(j == chosen) for j in range(6)] for chosen in order]
        ans = restoration(*placement(scores))
        assert ans["original_positions"] == [12+j for j in order]
        assert [order[j-12] for j in ans["read_right_in_order"]] == list(range(6))
        assert ans["gaps"] == [2.]*6


def test_partial_ambiguity_and_no_feedback():
    words = [[float(i == j) for j in range(6)] for i in range(6)]
    words[1] = words[0].copy()
    scores = order_scores(words, [[0.]*6 for _ in range(6)])
    base = {"kind": "disorder", "position": None}
    previous = deepcopy((base, scores))
    r = refine(base, scores, restore=True, check_edges=True)["restoration"]
    assert r["original_positions"] == [None, None, 14, 15, 16, 17]
    assert r["read_right_in_order"] is None and r["gaps"][:2] == [0., 0.]
    assert (base, scores) == previous
    assert refine(base, None, restore=True, check_edges=True) == base
    assert refine(base, scores, restore=False, check_edges=True) == base
    for kind in ("held", "swap", "clean", "wrong"):
        row = {"kind": kind}
        assert refine(row, scores, restore=True, check_edges=True) == row
    ties = restoration(*placement([[0.]*6 for _ in range(6)]))
    assert ties["original_positions"] == [None]*6 and ties["read_right_in_order"] is None
    assert restoration(range(6), [.035]*6)["read_right_in_order"] == list(range(12, 18))


@pytest.mark.parametrize("edge", [1, 4])
def test_both_interval_ends_and_preserved_history(edge):
    old = {"kind": "block", "position": 13, "size": 4, "left_shift": 2, "previous": {"kind": "swap"}}
    scores = [[0.]*6 for _ in range(6)]
    scores[edge][edge] = .020
    scores[2][2] = 1.
    answer = review_edges(old, scores)
    assert answer["previous"] == old and answer["position"] is None and answer["kind"] == "held"
    assert answer["edge_deltas"][0 if edge == 1 else 1] == -.020
    scores[edge][edge] = .019999
    assert review_edges(old, scores)["kind"] == "block"
    assert refine(old, scores, restore=True, check_edges=False) == old


def test_scoring_holds_and_permutation_validation():
    gold = list(range(12, 18))
    examples = [(gold, {"selective": {"original_positions": order}}) for order in
                (gold, gold[::-1], [12, None, None, None, 17, 16], [None]*6)]
    result = placements(examples, "selective")
    assert result == {"n": 4, "full": 2, "exact": 1, "incorrect": 1, "partial": 1, "none": 1,
                      "placed": 15, "right": 7, "partial_placed": 3, "partial_right": 1}
    with pytest.raises(ValueError, match="invalid placement"):
        placements([(gold, {"raw": [12]*6})], "raw")
    with pytest.raises(ValueError, match="input mismatch"):
        evaluate({"input": "a"}, {"input": "b"}, {})


def test_cli_flags_are_independent_and_preserve_matches(tmp_path):
    def store(name, obj):
        f = tmp_path / name
        f.write_text(json.dumps(obj))
        return str(f)

    def doc(rows):
        return {"documents": [{"id": "d", "sentences": list(rows)}]}

    first, tail = store("first", doc("abcdefghijkl")), store("tail", doc("mnopqr"))
    matches = [{"left": "d", "right": "d"}]
    out = tmp_path / "result"
    args = ["cross-language", first, first, "--line-audit", tail, tail, "--prior-links", store("links", {"matches": matches}), "--out", str(out)]
    for options in (["--restore-order"], ["--check-edges"], ["--restore-order", "--check-edges"]):
        with pytest.raises(SystemExit):
            main([*args, *options])
        main([*args, "--context-pairs", store("ref", {"parallel": []}), *options])
        data = json.loads(out.read_text())
        assert data["matches"] == matches and data["diagnostic_only"] and data["version"] == "6.4"
        assert data["restore_order"] == ("--restore-order" in options)
        assert data["check_edges"] == ("--check-edges" in options)
        assert data["diagnostics"][0]["kind"] == "clean"
