import json
from pathlib import Path

import pytest

from babel.__main__ import main
from babel.review import review

FOLDER = Path(__file__).resolve().parents[1] / "examples/v4"


def sample():
    return json.loads((FOLDER / "review.json").read_text(encoding="utf-8"))


def decisions(result):
    return {r["word"]: r for r in result["decisions"]}


def test_revision_and_duplicate_votes():
    result = review(sample(), 2)
    row = decisions(result)["pela"]
    assert row["initial"] == "人名"
    assert [event["after"] for event in row["history"]] == ["人名", None, "地名"]
    assert row["votes"] == {"地名": 3}
    assert row["category"] == row["checked"] == "地名"
    assert result["summary"]["revised"] == 1
    assert row["initial_evidence"]["category"] == "人名"
    assert row["refit_evidence"]["category"] == "地名"
    assert decisions(result)["miro"]["category"] is None


def test_future_documents_do_not_rewrite_past():
    full = review(sample(), 2)
    for n in range(2, 5):
        data = sample()
        data["documents"] = data["documents"][:n]
        prefix = review(data, 2)
        assert prefix["rules"] == full["rules"][:len(prefix["rules"])]
        for word, row in decisions(prefix).items():
            final = decisions(full)[word]
            assert row["history"] == final["history"][:len(row["history"])]
            assert row["initial"] == final["initial"]
    assert all(ref["doc"] in {"A", "B"} for rule in full["rules"] for refs in rule["anchors"].values() for ref in refs)


def test_strict_no_new_evidence():
    data = sample()
    data["documents"] = data["documents"][:2]
    assert review(data, 2)["summary"]["final"] == 1
    strict = review(data, 2, checked_only=True)
    assert strict["summary"]["final"] == 0
    assert strict["summary"]["withdrawn"] == 1


def test_conflicting_document_casts_one_vote_per_category():
    data = sample()
    data["documents"] = data["documents"][:3]
    data["documents"][2]["sentences"] += ["pela tu", "pela ta"]
    row = decisions(review(data, 2, checked_only=True))["pela"]
    assert row["votes"] == {"人名": 1, "地名": 1}
    assert row["category"] is None


def test_do_not_learn_from_later_labels_or_gaps():
    data = sample()
    data["documents"].append({"id": "F", "sentences": ["[MASK] tu", "[…] tu", "new nemi slot", "new saru slot", "new other slot"]})
    result = review(data, 2)
    assert not {"[…]", "[MASK]", "other"} & decisions(result).keys()
    assert review({**data, "parallel": [{"translation": "unused"}]}, 2) == result


@pytest.mark.parametrize("after", [True, 1, 6])
def test_invalid_boundary(after):
    with pytest.raises(ValueError):
        review(sample(), after)


def test_cli(tmp_path):
    out = tmp_path / "report.json"
    args = ["review", str(FOLDER / "review.json"), "--after", "2", "--out", str(out)]
    main(args)
    for ext in (".json", ".md"):
        assert out.with_suffix(ext).read_bytes() == (FOLDER / ("review-report" + ext)).read_bytes()
    main([*args, "--checked-only"])
    assert json.loads(out.read_text())["checked_only"]
