import json
from pathlib import Path

import pytest

from babel.__main__ import main
from babel.context import category_hints
from babel.experiments.restore_eval import evaluate
from babel.restore import documents, restore

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/v4"


def sample():
    return json.loads((EXAMPLE / "context.json").read_text(encoding="utf-8"))


def test_extended_cli(tmp_path):
    path = tmp_path / "result.json"
    main(["restore", str(EXAMPLE / "context.json"), "--extended", "--relations", "--out", str(path)])
    result = json.loads(path.read_text())
    assert result == json.loads((EXAMPLE / "context-report.json").read_text(encoding="utf-8"))
    assert path.with_suffix(".md").read_bytes() == (EXAMPLE / "context-report.md").read_bytes()
    assert result["summary"]["proposed"] == 0
    assert result["summary"]["extra"] == 1
    extra = result["gaps"][0]["extra"]
    assert extra["word"] == "miri"
    assert extra["sources"]["left"] == [{"doc": "A", "sent": 0, "position": 2}]
    assert extra["sources"]["right"] == [{"doc": "B", "sent": 0, "position": 1}]


def test_exclude_target_and_count_distinct_sources():
    data = sample()
    data["documents"][0]["sentences"].append("re su wrong")
    assert restore(data, extended=True)["summary"]["extra"] == 1
    assert restore(data, 3, extended=True)["summary"]["extra"] == 0
    data["documents"][1]["sentences"].extend(data["documents"].pop()["sentences"])
    assert restore(data, extended=True)["summary"]["extra"] == 0


@pytest.mark.parametrize("new", [["re su other"], ["other ka tu"], ["su other ka"], ["su miri ka", "su other ka"]])
def test_any_contradiction_blocks_extra(new):
    data = sample()
    data["documents"].append({"id": "more", "sentences": new})
    assert restore(data, extended=True)["summary"]["extra"] == 0


def test_do_not_count_twice():
    data = sample()
    for doc in data["documents"][1:]:
        doc["sentences"].append("su miri ka")
    result = restore(data, extended=True)
    assert result["summary"]["proposed"] == 1
    assert result["summary"]["extra"] == 0


def test_evaluation_excludes_article():
    data = sample()
    data["documents"][0]["sentences"] = ["re su miri ka tu"]
    result = evaluate(list(documents(data)), extended=True)
    assert result["extra"] == result["extra_correct"] == 1


def test_categories_do_not_feed_back():
    data = sample()
    result = restore(data, extended=True, relations=True)
    assert result["relations"]["hints"][0]["category"] == "穀物"
    data["categories"]["palu"] = "金属"
    conflict = restore(data, extended=True, relations=True)
    assert conflict["relations"]["hints"][0]["category"] is None
    assert conflict["gaps"] == result["gaps"]
    del data["categories"]
    unlabelled = restore(data, relations=True)
    assert unlabelled["relations"]["edges"] == result["relations"]["edges"]
    assert not unlabelled["relations"]["hints"]
    assert restore(data)["summary"]["proposed"] == 0


def test_no_recursive_labels():
    edges = [{"a": a, "b": b} for a, b in [("a", "x"), ("b", "x"), ("a", "y"), ("x", "y")]]
    guesses = category_hints(edges, {"a": "N", "b": "N"})
    assert {g["word"]: g["category"] for g in guesses} == {"x": "N", "y": None}


def test_repeated_frame_and_single_document_are_insufficient():
    data = sample()
    data["documents"][1]["sentences"].extend(data["documents"].pop()["sentences"])
    assert not restore(data, relations=True)["relations"]["edges"]
    data["documents"].append({"id": "extra", "sentences": ["mi nemi se", "mi miri se"]})
    data["documents"][1]["sentences"] = ["mi nemi se", "mi miri se"]
    assert not restore(data, relations=True)["relations"]["edges"]


def test_target_article_does_not_supply_its_own_evidence():
    data = sample()
    data["documents"][0]["sentences"] = ["re su miri ka tu"]
    data["documents"].pop()
    counts = evaluate(list(documents(data)), extended=True)
    assert counts["extra"] == 0


@pytest.mark.parametrize("sentence", ["re su [MASK] ka", "su [MASK] ka tu", "[MASK] su [MASK] ka tu", "re su [MASK] ka [MASK]"])
def test_missing_outer_neighbour(sentence):
    data = sample()
    data["documents"][0]["sentences"] = [sentence]
    assert restore(data, extended=True)["summary"]["extra"] == 0


def test_invalid_categories():
    with pytest.raises(ValueError, match="categories"):
        restore({**sample(), "categories": {"x": []}}, relations=True)


def test_extra_evaluation_preserves_baseline():
    folder = EXAMPLE.parents[1] / "results/restore_v4"
    original = json.loads((folder / "dev.json").read_text(encoding="utf-8"))
    extended = json.loads((folder / "extended.json").read_text(encoding="utf-8"))
    for section in ("total", "shuffled"):
        for field, value in original[section].items():
            assert extended[section][field] == value
    for code, row in original["languages"].items():
        current = extended["languages"][code]
        assert row["target_sha256"] == current["target_sha256"]
        for section in ("counts", "shuffled"):
            assert row[section].items() <= current[section].items()
