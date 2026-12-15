import json
from copy import deepcopy

import pytest

from babel.__main__ import main
from babel.chain.context_audit import reviewed_pair, search_evidence
from babel.chain.swap_search import apply_search, rank_swaps
from babel.experiments.context_score import assess
from babel.experiments.recovery_score import verdict

CLEAN = {"kind": "clean", "position": None}
LIMITS = {"position": 12, "gain": .035, "runner_gap": .015, "mutual_gap": .008, "weaker_gap": -.012,
          "surrounding_rows": 6, "surrounding_margin": .010001}


@pytest.mark.parametrize("i", range(12, 17))
def test_recover_equal_length_swaps_without_feedback(i):
    left = list("abcdefghijklmnopqr")
    right = list("stuvwxyzabcdefghij")
    model = {(x, y): .03 for x, y in zip(left, right, strict=True)}, (set(), set())
    right[i], right[i+1] = right[i+1], right[i]
    before = deepcopy((left, right, model))
    old = reviewed_pair(left, right, model)
    assert old["kind"] == "clean"
    evidence = search_evidence(left, right, model)
    new = apply_search(old, evidence)
    assert new["kind"] == "swap" and new["position"] == i and new["previous"] == old
    assert evidence["gain"] == .06 and evidence["surrounding_margin"] == .03
    assert (left, right, model) == before and not new["search"]["reasons"]
    right[17] = right[16]
    assert search_evidence(left, right, model) == {}
    assert apply_search(old, {})["search"]["reasons"] == ["unusable_tail"]


def test_competitor_in_either_direction_and_ties():
    matrix = [[0.] * 6 for _ in range(6)]
    matrix[0][1] = matrix[1][0] = .05
    assert rank_swaps(matrix)["mutual_gap"] == .05
    matrix[5][1] = matrix[1][5] = .06
    assert rank_swaps(matrix)["mutual_gap"] == -.01
    matrix[3][4] = matrix[4][3] = .05
    assert rank_swaps(matrix)["runner_gap"] == 0


def test_thresholds_and_preservation():
    assert apply_search(CLEAN, LIMITS)["kind"] == "swap"
    for name, value in (("gain", .034999), ("runner_gap", .014999), ("mutual_gap", .007999), ("weaker_gap", -.012001),
                        ("surrounding_rows", 5), ("surrounding_margin", .010), ("surrounding_margin", None)):
        assert apply_search(CLEAN, {**LIMITS, name: value})["kind"] == "clean"
    for kind in ("held", "swap", "wrong", "join", "split", "missing"):
        previous = {"kind": kind}
        assert apply_search(previous, LIMITS) == previous


def test_cli_opt_in(tmp_path):
    def store(name, obj):
        f = tmp_path / name
        f.write_text(json.dumps(obj))
        return str(f)

    def doc(rows):
        return {"documents": [{"id": "d", "sentences": list(rows)}]}

    first = store("first", doc("abcdefghijkl"))
    tail = store("tail", doc("mnopqr"))
    context = store("ref", {"parallel": []})
    prior = [{"left": "d", "right": "d"}]
    out = tmp_path / "result"
    args = ["cross-language", first, first, "--line-audit", tail, tail,
            "--prior-links", store("links", {"matches": prior}), "--out", str(out)]
    with pytest.raises(SystemExit):
        main([*args, "--recover-swaps"])
    for options, version in [([], "6.0"), (["--review-swaps"], "6.1"), (["--recover-swaps"], "6.2")]:
        main([*args, "--context-pairs", context, *options])
        data = json.loads(out.read_text())
        assert data["matches"] == prior and data["version"] == version and data["diagnostic_only"]
        row = data["diagnostics"][0]
        assert row["kind"] == "clean" and ("search" in row) == (version == "6.2")


def test_control_scoring_and_safety_limits():
    example = [(["rotate", None, False], {"v61": ["clean", None], "v62": ["swap", 13]})]
    result = assess(example, "v62", "v61")
    assert result["local"] == 1 and result["wrong"] == result["correct"] == 0
    reports = {p: {c: {m: {"n": 200, "correct": 104 if m == "v62" else 100, "added": 4, "new_correct": 4,
                            "local": 2, "lost": 0, "held": 20} for m in ("v61", "v62")}
                   for c in ("swap", "clean", "wrong", "random", "rotate", "near")} for p in ("pt-mg", "sq-sl")}
    assert verdict(reports)["passed"]
    reports["pt-mg"]["rotate"]["v62"]["local"] += 3
    reports["pt-mg"]["swap"]["v62"]["added"] += 1
    checks = verdict(reports)["checks"]
    assert not checks["rotate"] and not checks["precision"]
