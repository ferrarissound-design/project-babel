import json

import pytest

from babel.__main__ import main
from babel.chain import run
from babel.chain.witness import aligned, annotate
from babel.experiments.chain_controls import examples
from babel.experiments.witness_score import spellings


def pairs():
    return {"documents": [
        {"id": f"p{i}", "phase": "train" if i < 2 else "check",
         "sentences": [["same", w, str(i)] for w in ("moki", "sora", "pita")],
         "witness": [["same", "x" + w, str(i)] for w in ("moki", "sora", "pita")]}
        for i in range(4)
    ]}


def test_witness_does_not_vote_or_change_derivations():
    dst, src = examples()
    prior = run(dst, src)
    result = run(dst, src, witnesses=pairs())
    assert result["spelling"]["proposals"] == {"moki": "xmoki"}
    assert result["version"] == "5.2"
    assert {k: v for k, v in result.items() if k not in ("version", "spelling")} == {k: v for k, v in prior.items() if k != "version"}
    note = result["spelling"]["notes"][0]
    assert note["edit"] == ["", "x"] and len(note["peers"]) == 2
    assert {s["doc"] for s in note["support"]} == {"p2", "p3"}
    assert {s["doc"] for s in note["training"]} == {"p0", "p1"}


def test_counterexample_and_original_reading_block_proposal():
    dst, src = examples()
    data = pairs()
    prior = run(dst, src, witnesses=data)
    data["documents"].append({"id": "contrary", "phase": "check", "sentences": [["a", "moki", "b"]], "witness": [["a", "moki", "b"]]})
    state = run(dst, src, prior, witnesses=data)
    assert not state["spelling"]["proposals"]
    note = state["spelling"]["notes"][0]
    assert note["reason"] == "conflict" and note["against"][0]["doc"] == "contrary"
    assert prior["nodes"] == state["nodes"]


@pytest.mark.parametrize("kind", ["copy", "source", "overlap", "isolated"])
def test_no_reused_or_isolated_support(kind):
    dst, _ = examples()
    data = pairs()
    docs = data["documents"]
    if kind == "copy":
        docs[3] = {**docs[2], "id": "p3"}
    if kind == "source":
        docs[3]["source_id"] = "p2"
    if kind == "overlap":
        docs[3]["source_id"] = dst["documents"][0]["id"]
    if kind == "isolated":
        for doc in docs:
            doc["witness"][-1] = doc["sentences"][-1]
    result = annotate(dst, data)
    assert not result["proposals"]
    assert result["notes"][0]["reason"] == ("isolated" if kind == "isolated" else "sparse")


def test_no_position_only_votes_or_gaps():
    assert not list(aligned([["a", "b", "c"]], [["x", "bb", "z"]]))
    assert not list(aligned([["a", "b", "c"]], [["a", "b"]]))
    assert not any(x == "[MASK]" for x, *_ in aligned([["a", "[MASK]", "c"]], [["a", "bb", "c"]]))


def test_cli_rejects_unusable_witnesses_and_overwrite(tmp_path):
    path = tmp_path / "sample.json"
    path.write_text(json.dumps(pairs()))
    args = ["chain", "examples/v5/target.json", "--witnesses", str(path), "--out"]
    with pytest.raises(SystemExit):
        main([*args, str(path)])
    main([*args, str(tmp_path / "out.json")])
    assert json.loads((tmp_path / "out.json").read_text())["spelling"]["proposals"]
    dst, _ = examples()
    with pytest.raises(ValueError, match="opaque"):
        annotate({**dst, "opaque": True}, pairs())
    data = pairs()
    data["documents"][0]["witness"].pop()
    with pytest.raises(ValueError, match="counts"):
        annotate(dst, data)


def test_position_scoring_excludes_unequal_lengths_and_counts_regressions():
    source = {"a": {1: ["a", "b", "c", "d"], 2: ["a"]}}
    gold = {"a": {1: ["x", "b", "z", "d"], 2: ["a", "a"]}}
    report = spellings(source, gold, {"a": "x", "b": "y", "c": "y"})
    assert report["changed"] == 3 and report["all_changes"] == 4
    assert report["improved"] == report["damaged"] == report["still_wrong"] == 1
    assert report["agreement"] == .5 and report["recall"] == .5
