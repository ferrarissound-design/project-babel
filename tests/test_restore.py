import json

import pytest

from babel.__main__ import main
from babel.experiments.restore_eval import evaluate
from babel.restore import documents, render, restore


def corpus(*lines):
    return {"has_word_boundaries": True, "documents": [{"id": str(i), "sentences": rows} for i, rows in enumerate(lines)]}


def test_new_evidence_retracts_without_erasing_sources():
    data = corpus(["a [MASK] c", "a z c"], ["a b c"] * 5, ["a b c"])
    first = restore(data)
    assert first["gaps"][0]["selected"] == "b"
    assert restore(data, 3)["gaps"][0]["reason"] == "sparse"
    data["documents"].append({"id": "later", "sentences": ["a d c"]})
    result = restore(data)
    assert result["summary"] == {"gaps": 1, "proposed": 0, "withheld": 1, "revoked": 1}
    gap = result["gaps"][0]
    assert [step["selected"] for step in gap["history"]] == [None, "b", None]
    assert gap["candidates"]["b"] == [{"doc": k, "sent": 0, "position": 1} for k in ("1", "2")]
    assert gap["reason"] == "conflict"
    assert restore({**data, "parallel": [{"translation": "b"}]}) == result


def test_document_is_atomic_and_no_feedback():
    data = corpus(["a [MASK] c"], ["a b c"], ["a b c", "a d c"], ["a [MASK] c"])
    assert restore(data)["summary"]["revoked"] == 0
    data["documents"].pop(2)
    assert [g["reason"] for g in restore(data)["gaps"]] == ["sparse", "sparse"]


def test_boundaries_and_lists():
    data = corpus([["[MASK]", "a", "[MASK]", "[MASK]", "c", "[MASK]"], ["a", "[MASK]", "c"]])
    del data["has_word_boundaries"]
    assert [g["reason"] for g in restore(data)["gaps"]] == ["incomplete"] * 4 + ["unseen"]


def test_invalid():
    data = corpus(["a b c"])
    with pytest.raises(ValueError):
        restore(data, 1)
    with pytest.raises(ValueError):
        restore({**data, "documents": data["documents"] * 2})
    with pytest.raises(ValueError):
        restore({**data, "has_word_boundaries": False})


def test_holdout():
    data = corpus(["a b c", "a b c"], ["a b c"], ["a d c"])
    result = evaluate(list(documents(data)))
    assert result["total"] == 4
    assert result["two"] == 1
    assert result["two_correct"] == 0
    assert result["conflict"] == 3


def test_cli(tmp_path):
    source, out = tmp_path / "input.json", tmp_path / "out/report.json"
    source.write_text(json.dumps(corpus(["<a> [MASK] c"], ["<a> b c"], ["<a> b c"])))
    main(["restore", str(source), "--out", str(out)])
    result = json.loads(out.read_text())
    assert result["summary"]["proposed"] == 1
    assert render(result) == out.with_suffix(".md").read_text()
    assert "<a>" not in render(result)
    with pytest.raises(SystemExit):
        main(["restore", str(source), "--out", str(source)])


def test_history_order_changes_but_final_decision_does_not():
    data = corpus(["a [MASK] c"], ["a b c"], ["a b c"], ["a d c"])
    before = restore(data)["gaps"][0]
    data["documents"].reverse()
    after = restore(data)["gaps"][0]
    assert before["reason"] == after["reason"] == "conflict"
    assert before["selected"] is after["selected"] is None
    assert before["history"] != after["history"]


@pytest.mark.parametrize("bad", [None, {"documents": [None]}, {"documents": [{"sentences": "a b c"}]}])
def test_bad_document(bad):
    with pytest.raises(ValueError):
        restore(bad)


def test_checked_in_example():
    from pathlib import Path

    folder = Path(__file__).resolve().parents[1] / "examples/v4"
    result = restore(json.loads((folder / "corpus.json").read_text(encoding="utf-8")))
    assert result == json.loads((folder / "report.json").read_text(encoding="utf-8"))
    assert render(result) == (folder / "report.md").read_text(encoding="utf-8")
