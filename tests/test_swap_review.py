import json
from copy import deepcopy

import pytest

from babel.__main__ import main
from babel.chain.context_audit import reconsider, swap_evidence
from babel.experiments.conflict_score import verdict
from babel.experiments.context_score import compare


def test_swap_excluded_and_surroundings_are_sensitive_to_order():
    rows = list("abcdefghijklmnopqr")
    right = list("uvwxyzabcdefghijkt")
    weights = {(x, y): 1.0 for x, y in zip(rows, right, strict=True)}
    model = weights, (set(), set())
    initial = swap_evidence(rows, right, model, 12)
    assert initial == {"lexical_delta": -2., "surrounding_rows": 16, "surrounding_margin": 1.}
    right[12:14] = reversed(right[12:14])
    assert swap_evidence(rows, right, model, 12) == {**initial, "lexical_delta": 2.}
    right[:12] = right[1:12] + right[:1]
    assert swap_evidence(rows, right, model, 12)["surrounding_margin"] < 0


def test_no_copied_reference_or_duplicate_support():
    rows = list("abcdefghijklmnopqr")
    model = {(x, x): 1. for x in rows}, ({(x,) for x in rows[:10]}, {("m",)})
    rows[10] = rows[11]
    assert swap_evidence(rows, rows, model, 12) == {"lexical_delta": None, "surrounding_rows": 4, "surrounding_margin": None}


def test_review_never_certifies_or_moves_an_edit():
    old = {"kind": "swap", "position": 14, "previous": {"kind": "held"}}
    snapshot = deepcopy(old)
    evidence = {"lexical_delta": -.02, "surrounding_margin": .005, "surrounding_rows": 12}
    item = reconsider(old, evidence)
    assert item["kind"] == "held" and item["position"] is None
    assert item["previous"] == old == snapshot
    assert item["review"]["reasons"] == ["lexical_conflict", "insufficient_surrounding_support"]
    assert reconsider(old, evidence, check_local=False)["review"]["reasons"] == ["insufficient_surrounding_support"]
    assert reconsider(old, evidence, check_surroundings=False)["review"]["reasons"] == ["lexical_conflict"]
    ok = reconsider(old, {**evidence, "lexical_delta": -.019999, "surrounding_margin": .005001})
    assert ok["kind"] == "swap" and ok["position"] == 14 and not ok["review"]["reasons"]
    for kind in ("clean", "wrong", "missing", "held"):
        row = {"kind": kind}
        assert reconsider(row, evidence) == row


def test_cli_rechecks_length_only_swap_and_preserves_prior(tmp_path):
    def put(name, obj):
        path = tmp_path / name
        path.write_text(json.dumps(obj))
        return str(path)

    def doc(seq):
        return {"documents": [{"id": "d", "sentences": seq}]}

    first = put("first", doc(list("abcdefghijkl")))
    tail = [c * size for c, size in zip("mnopqr", (5, 50, 8, 9, 10, 11), strict=True)]
    a, b = put("a", doc(tail)), put("b", doc([tail[1], tail[0], *tail[2:]]))
    links = [{"left": "d", "right": "d"}]
    out = tmp_path / "result"
    args = ["cross-language", first, first, "--line-audit", a, b, "--prior-links", put("links", {"matches": links}), "--out", str(out)]
    with pytest.raises(SystemExit):
        main([*args, "--review-swaps"])
    args.extend(["--context-pairs", put("pairs", {"parallel": []})])
    main(args)
    prior = json.loads(out.read_text())["diagnostics"][0]
    assert prior["kind"] == "swap"
    main([*args, "--review-swaps"])
    result = json.loads(out.read_text())
    assert result["matches"] == links and result["version"] == "6.1"
    row = result["diagnostics"][0]
    assert row["kind"] == "held" and row["previous"]["position"] == prior["position"]
    assert row["review"]["reasons"] == ["insufficient_surrounding_support"]


def test_blinding_and_preregistered_limits():
    with pytest.raises(ValueError, match="input mismatch"):
        compare("dev", {"input": "a"}, {"input": "b"}, {}, ("v60", "v61"))
    reports = {p: {c: {m: {"correct": 100, "local": 10 if m == "v60" else 7, "held": 0, "n": 100}
                       for m in ("v60", "v61")} for c in ("clean", "wrong", "random", "swap")} for p in ("vi-uk", "hr-ht")}
    assert verdict(reports)["passed"]
    reports["vi-uk"]["swap"]["v61"]["held"] = 5
    assert not verdict(reports)["checks"]["coverage"]
    reports["hr-ht"]["swap"]["v61"]["correct"] = 94
    assert not verdict(reports)["checks"]["each"]
    reports["vi-uk"]["random"]["v61"]["local"] = 8
    assert not verdict(reports)["checks"]["random"]
