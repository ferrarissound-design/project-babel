import json
from math import comb
from pathlib import Path

import pytest

from babel.__main__ import main
from babel.transfer import _overlap_tail, transfer

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/v4"


def sample():
    return [json.loads((EXAMPLE / f"transfer-{side}.json").read_text(encoding="utf-8")) for side in ("source", "target")]


def test_report(tmp_path):
    out = tmp_path / "nested/report.json"
    main(["transfer", str(EXAMPLE / "transfer-source.json"), str(EXAMPLE / "transfer-target.json"), "--out", str(out)])
    for ext in (".json", ".md"):
        assert out.with_suffix(ext).read_bytes() == (EXAMPLE / ("transfer-report" + ext)).read_bytes()


def test_existing_labels_are_preserved_and_not_used_for_matching():
    a, b = sample()
    result = transfer(a, b)
    assert result["summary"]["proposed"] == 2
    assert result["order"]["same"] == 2 and result["order"]["pairs"] == 3
    matches = {m["target"]: m for m in result["matches"]}
    assert matches["mo"]["category"] is None and matches["mo"]["status"] == "conflict"
    assert b["categories"] == {"mo": "金属"}
    b["categories"] = {"iro": "人名"}
    changed = {m["target"]: m for m in transfer(a, b)["matches"]}
    assert matches.keys() == changed.keys()
    assert changed["iro"]["status"] == "confirmed" and changed["iro"]["category"] is None
    assert changed["mo"]["category"] == "穀物"


def test_input_order_unused_and_parallel_ignored():
    a, b = sample()
    before = transfer(a, b)
    b["documents"].reverse()
    a["parallel"] = [{"translation": "unknown"}]
    assert before == transfer(a, b)


def test_one_vote_per_article_and_ambiguous_order_excluded():
    a, b = sample()
    b["documents"][0]["sentences"] += ["iro"] * 20
    result = transfer(a, b)
    assert result["order"]["pairs"] == 2
    assert next(m for m in result["matches"] if m["target"] == "iro")["target_docs"] == 5


@pytest.mark.parametrize("side,word", [(0, "neme"), (1, "iro")])
def test_ties_on_either_side_withhold(side, word):
    corpora = sample()
    for d in corpora[side]["documents"]:
        if word in d["sentences"][0].split():
            d["sentences"].append("duplicate")
    result = transfer(*corpora)
    assert all(m["target"] != "iro" for m in result["matches"])


def test_missing_and_unpaired():
    a, b = sample()
    a["documents"].append({"id": "other", "sentences": ["sava neme"]})
    for d in b["documents"][:5]:
        d["sentences"].append("[MASK] […]")
    result = transfer(a, b)
    assert result["summary"]["source_only"] == 1
    assert result["summary"]["target_types"] == 3
    assert result["summary"]["matches"] == 3


def test_id_validation():
    a, b = sample()
    del a["documents"][0]["id"]
    with pytest.raises(ValueError):
        transfer(a, b)
    a["documents"] = [{"id": "unknown", "sentences": ["abc"]}]
    with pytest.raises(ValueError):
        transfer(a, b)


def test_statistics_and_sparse_inputs():
    assert _overlap_tail(12, 5, 5, 5) == pytest.approx(1 / comb(12, 5))
    assert _overlap_tail(10, 3, 4, 2) == pytest.approx((3 * 21 + 7) / 210)
    a, b = sample()
    a["documents"] = a["documents"][:4]
    result = transfer(a, b)
    assert not result["matches"] and result["order"]["fraction"] is None


def test_never_overwrite_reference(tmp_path):
    a, b = sample()
    src, dst = tmp_path / "src.json", tmp_path / "dst.json"
    src.write_text(json.dumps(a))
    dst.write_text(json.dumps(b))
    with pytest.raises(SystemExit):
        main(["transfer", str(src), str(dst), "--out", str(src)])
    assert json.loads(src.read_text()) == a


def test_partial_overlap_and_correction():
    a, b = sample()
    for corpus in (a, b):
        corpus["documents"].extend({"id": f"extra{i}", "sentences": [f"other{i}"]} for i in range(3))
    b["documents"][4]["sentences"] = ["z4"]
    result = transfer(a, b)
    match = next(m for m in result["matches"] if m["target"] == "iro")
    assert match["shared"] == ["d1", "d2", "d3", "d4"]
    assert match["adjusted_p"] == pytest.approx(9 * 5 / comb(15, 4))
    b["documents"][3]["sentences"] = ["z3"]
    assert all(m["target"] != "iro" for m in transfer(a, b)["matches"])


def test_identical_spelling_does_not_override_document_evidence():
    a, b = sample()
    for doc in b["documents"]:
        doc["sentences"] = [s.replace("iro", "sava").replace("ken", "neme") for s in doc["sentences"]]
    candidates = {m["target"]: m["category"] for m in transfer(a, b)["matches"]}
    assert candidates["neme"] == "地名"
    assert candidates["sava"] == "人名"
