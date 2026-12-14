import ast
import json
from pathlib import Path

import pytest

from babel.__main__ import main
from babel.chain import run
from babel.chain.evidence import plural_markers, structure
from babel.chain.numbers import equations
from babel.experiments.chain_controls import examples, ledger, update


def test_independent_chain_and_rollback():
    before, after = update()
    assert before["dictionary"]["moki"] == "boat"
    by_word = {n["word"]: n for n in before["nodes"]}
    child, parent = by_word["moki"], by_word["ena"]
    assert child["depends"] == [parent["id"]]
    assert not set(parent["used"]).intersection(x["doc"] for x in child["support"])
    assert not set(before["inputs"]["train"]) & set(child["used"])
    for n in after["nodes"]:
        if n["word"] in {"ena", "moki", "ne", "nes"}:
            assert n["state"] == "withdrawn" and n["history"][-1]["revision"] == 2
    assert after["dictionary"] == {"aru": "travel"}
    assert after["numbers"]["ne"]["status"] == "conflict"
    assert after["numbers"]["nes"]["value"] is None
    assert run(*examples(), previous=after)["dictionary"] == before["dictionary"]


def test_duplicate_and_group_do_not_vote():
    dst, src = examples()
    for p in (src, dst):
        p["documents"].append({**p["documents"][-1], "id": "copy"})
        p["documents"].append({"id": "z", "source_id": "d01", "sentences": ["different"]})
    r = run(dst, src)
    assert len(r["inputs"]["excluded"]) == 2
    assert r["dictionary"] == run(*examples())["dictionary"]


def test_no_check_no_claim_and_no_self_support():
    dst, src = examples()
    for d in dst["documents"]:
        d["phase"] = "train"
    result = run(dst, src)
    assert not result["dictionary"]
    assert not run(dst, src, run(*examples()))["dictionary"]


def test_numeric_contradiction_blocks_pair():
    dst, src = examples()
    src["values"] = {"river": 60}
    dst["known"].append({"form": "ena", "meaning": "#70"})
    r = run(dst, src)
    assert "ena" not in r["dictionary"] and "moki" not in r["dictionary"]
    assert any(n["reason"] == "contradiction" for n in r["nodes"])


def test_unknown_operator_and_no_circular_arithmetic():
    p = ledger(5)
    assert run(p)["structure"]["base"] == 5
    p["equations"][0]["op"] = "different"
    assert equations(p)["bundle"]["value"] is None
    p["equations"] = [{"doc": "1", "args": ["x", "d1"], "result": "y", "op": "+"},
                      {"doc": "2", "args": ["y", "d1"], "result": "x", "op": "+"}]
    assert equations(p)["x"]["status"] == "cycle"


def test_damaged_unsegmented_and_variants():
    public = {"documents": [{"id": str(i), "sentences": ["abcabc[MASK]abcabc" + str(i)]} for i in range(6)]}
    r = run(public)
    assert r["inputs"]["segmented"] and not r["dictionary"]
    docs = {"a": [["a", "rain", "b"], ["c", "rain", "d"]], "b": [["a", "raim", "b"], ["c", "raim", "d"]]}
    assert structure(docs, False)["variants"][0]["forms"] == ["raim", "rain"]
    assert not structure(docs, True)["variants"]
    docs["b"].pop()
    assert not structure(docs, False)["variants"]


def test_plural_marker_needs_explicit_negative_controls():
    p = {"documents": [], "parallel": [], "has_word_boundaries": True}
    for i in range(10):
        p["documents"].append({"id": str(i), "sentences": [f"word{i}" + ("zz" if i % 2 else "aa")]})
        p["parallel"].append({"doc": str(i), "sent": 0, "translation": {"args": [{"pl": bool(i % 2)}]}})
    train, check = set("012345"), set("6789")
    assert plural_markers(p, train, check)[0]["affix"] == "S:zz"
    p["parallel"][8]["translation"]["args"][0].clear()
    assert not plural_markers(p, train, check)


def test_cli_and_isolation(tmp_path):
    out = tmp_path / "knowledge.json"
    args = ["chain", "examples/v5/target.json", "--reference", "examples/v5/source.json", "--out", str(out)]
    main(args)
    assert json.loads(out.read_text())["revision"] == 1
    with pytest.raises(SystemExit):
        main([*args, "--previous", str(out)])
    for path in Path("babel/chain").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith(("babel.generator", "babel.experiments", "babel.evaluate"))
