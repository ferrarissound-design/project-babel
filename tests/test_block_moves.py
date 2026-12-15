import json
from copy import deepcopy

import pytest

from babel.__main__ import main
from babel.chain.block_moves import decide, describe, evidence, families, guarded, prefix_control, shuffles
from babel.chain.context_audit import recovered_pair
from babel.experiments.block_data import BASE, BLOCKS, DISORDER, MOVES
from babel.experiments.block_predict import encode
from babel.experiments.block_score import evaluate, target


def sample(order):
    left = list("abcdefghijklmnopqr")
    right = list("stuvwxyzabcdefghij")
    model = {(x, y): .25 for x, y in zip(left, right, strict=True)}, (set(), set())
    return left, right[:12] + [right[12+j] for j in order], model


def test_partition_and_direction():
    assert [len(families()[k]) for k in ("simple", "block", "disorder")] == [6, 30, 684]
    assert len(BLOCKS) == 29 and len(DISORDER) == 684
    assert all(describe(p) == ("disorder", None) for p in DISORDER)
    for order, (start, size, shift) in MOVES.items():
        assert describe(order) == (("simple", start) if size == 2 else ("block", (start, size, shift)))


def test_every_block_and_complex_abstention_from_reconstruction():
    for order in [*BLOCKS, (2, 3, 4, 5, 0, 1), DISORDER[50]]:
        args = sample(order)
        old = recovered_pair(*args)
        before = deepcopy((args, old))
        primary = decide(old, evidence(*args, old))
        item = guarded(*args, old, primary)
        if order in MOVES:
            assert encode(item) == ["block", list(MOVES[order])]
        else:
            assert encode(item) == ["disorder", None]
            assert "left_shift" not in item
        assert item["previous"] == old and item["order_check"]["control"]["at_least"] == 0
        assert (args, old) == before


def test_no_edits_for_simple_orders_or_insufficient_sources():
    for order, _ in families()["simple"]:
        args = sample(order)
        old = recovered_pair(*args)
        assert encode(decide(old, evidence(*args, old))) == encode(old)
    x, y, model = sample(BLOCKS[0])
    old = {"kind": "held", "reason": "missing_or_reused", "position": None}
    assert evidence(x, y, model, old) is None
    old = {"kind": "clean", "reason": "no_clear_edit", "position": None}
    assert evidence(x, y[:-1], model, old) is None
    assert evidence(x, y, (model[0], ({("r",)}, set())), old) is None
    assert decide(old, None) == old
    assert decide(old, evidence(x, y, ({}, (set(), set())), old))["kind"] == "clean"


def test_prefix_ties_reject_without_replacing_previous():
    x, y, model = sample(BLOCKS[0])
    old = recovered_pair(x, y, model)
    primary = decide(old, evidence(x, y, model, old))
    weak = {}, (set(), set())
    assert len(shuffles(12)) == 255 and prefix_control(x, y, weak)["at_least"] == 255
    result = guarded(x, y, weak, old, primary)
    assert result["order_check"]["reasons"] == ["prefix_permutation"]
    assert encode(result) == encode(old) and primary["order_check"]["reasons"] == []
    assert target("rotate", None) == ["block", [12, 6, 2]]
    with pytest.raises(ValueError, match="input mismatch"):
        evaluate({"input": "a"}, {"input": "b"}, {})


def test_cli_requires_context_and_preserves_links(tmp_path):
    def store(name, obj):
        f = tmp_path / name
        f.write_text(json.dumps(obj))
        return str(f)

    def doc(rows):
        return {"documents": [{"id": "d", "sentences": rows}]}

    x, y, _ = sample(BASE)
    paths = [store(str(i), doc(rows)) for i, rows in enumerate([x[:12], y[:12], x[12:], y[12:]])]
    prior = [{"left": "d", "right": "d"}]
    out = tmp_path / "result"
    args = ["cross-language", *paths[:2], "--line-audit", *paths[2:], "--prior-links", store("links", {"matches": prior}),
            "--out", str(out), "--block-moves"]
    with pytest.raises(SystemExit):
        main(args)
    main([*args, "--context-pairs", store("pairs", {"parallel": []})])
    data = json.loads(out.read_text())
    assert data["matches"] == prior and data["diagnostic_only"] and data["version"] == "6.3"
    assert data["diagnostics"][0]["kind"] == "clean"
