import json
from pathlib import Path

import pytest

from babel.__main__ import main
from babel.discover import classify, cycles, discover
from babel.restore import documents

EXAMPLES = Path(__file__).resolve().parents[1] / "examples/v4"


def sample():
    return json.loads((EXAMPLES / "discover.json").read_text(encoding="utf-8"))


def test_cli(tmp_path):
    out = tmp_path / "sub/report.json"
    main(["discover", str(EXAMPLES / "discover.json"), "--out", str(out)])
    for ext in (".json", ".md"):
        assert out.with_suffix(ext).read_bytes() == (EXAMPLES / ("discover-report" + ext)).read_bytes()


def test_anchor_occurs_only_in_addends():
    data = sample()
    result = discover(data)
    assert result["numerals"]["inferred"] == {"tri": 3, "fo": 4, "fi": 5, "six": 6}
    assert result["summary"] == {"numerals": 4, "cycles": 1, "categories": 2}
    assert result["cycles"][0]["values"] == [2, 3, 1]
    assert {h["word"]: h["category"] for h in result["hints"]} == {"pela": "人名", "suro": "地名"}
    assert discover({**data, "parallel": [{"translation": "ignored"}]}) == result


@pytest.mark.parametrize("known", [None, [{}], [{"form": "un", "meaning": "#1"}, {"form": "un", "meaning": "#4"}]])
def test_invalid_anchors(known):
    with pytest.raises(ValueError):
        discover({**sample(), "known": known})


def test_no_evidence():
    result = discover({"documents": []})
    assert not any(result["summary"].values())
    assert not result["numerals"]["inferred"]


def test_cycle_rotation_and_conflict():
    docs = list(documents(sample()))[6:8]
    assert cycles(docs[:1], {}) == []
    assert cycles(docs, {})[0]["period"] == 3
    docs.append(("opposite", [["te", w] for w in ["tri", "do", "un"] * 2]))
    assert cycles(docs, {})[0]["period"] is None


@pytest.mark.parametrize("token", ["[MASK]", "[…]"])
def test_cycle_missing(token):
    docs = list(documents(sample()))[6:8]
    docs[1][1][0][1] = token
    assert not cycles(docs, {})


def test_conflicting_categories():
    data = sample()
    data["categories"]["nemi"] = "地名"
    hints = classify(list(documents(data)), data["categories"])
    assert hints[0]["category"] is None and hints[0]["reason"] == "conflict"


def test_one_context_is_insufficient():
    data = sample()
    for doc in data["documents"][-2:]:
        doc["sentences"] = doc["sentences"][:4] * 3
    hints = classify(list(documents(data)), data["categories"])
    assert len(hints) == 2
    assert all(h["category"] is None and h["reason"] == "single_context" for h in hints)
    assert classify(list(documents(data)), {}) == []


def test_boundary_contexts_and_rival_label():
    labels = {"p": "person", "q": "person", "a": "place", "b": "place"}
    docs = [("A", [["p", "met"], ["met", "q"], ["x", "met"], ["met", "x"]]),
            ("B", [["q", "met"], ["met", "p"], ["x", "met"], ["met", "x"]])]
    guess = next(h for h in classify(docs, labels) if h["word"] == "x")
    assert guess["category"] == "person" and guess["method"] == "additional"
    docs[0][1].extend([["at", "a"], ["at", "x"]])
    docs[1][1].extend([["at", "b"], ["at", "x"]])
    rival = next(h for h in classify(docs, labels) if h["word"] == "x")
    assert rival["category"] is None and rival["reason"] == "conflict"


def test_broken_order_with_same_histogram():
    docs = list(documents(sample()))[6:8]
    for _, rows in docs:
        rows[0], rows[1] = rows[1], rows[0]
    assert cycles(docs, {}) == []


def test_no_reinforcement_from_guesses():
    data = sample()
    data["categories"].clear()
    result = discover(data)
    assert not result["hints"]
    assert len(result["numerals"]["ledger_candidates"]) == 6
    assert result["cycles"][0]["period"] == 3
