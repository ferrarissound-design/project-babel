import json

import pytest

from babel.__main__ import main
from babel.chain.cross_language import retrieve
from babel.chain.recurrence import encode, extend, supplement, unit


def sample(alphabet, scale=1):
    lines = [c * (scale * (10 + i % 3)) for i, c in enumerate(alphabet * 2)]
    return {"documents": [{"id": "doc", "sentences": lines}]}


def test_disjoint_symbols_and_one_sided_renaming():
    source = sample("abcdef")
    target = sample("かきくけこさ", 2)
    assert not retrieve(source, target)["matches"]
    result = extend(source, target)
    item, = result["matches"]
    assert item["repeat"] > .99 and item["length"] == 1.
    assert result["baseline_count"] == 0 and len(item["repeated_pairs"]) == 3
    assert all(j == i + 6 for i, j in item["repeated_pairs"])
    assert extend(source, sample("uvwxyz", 2)) == result
    assert not result["held_left"] and not result["held_right"]


def test_no_recurrence_or_no_length_evidence():
    source = sample("abcdef")
    nonrepeating = {"documents": [{"id": "d", "sentences": [c * (10 + i % 3) for i, c in enumerate("abcdefghijkl")]}]}
    assert not extend(source, nonrepeating)["matches"]
    assert not unit([1.3] * 12)
    assert not encode(nonrepeating)["d"][1]
    with pytest.raises(ValueError, match="sentences"):
        extend(source, {"documents": [{"id": "d", "lengths": [3] * 12}]})


def test_duplicates_and_reserved_documents_do_not_get_assigned():
    base = {"held_left": {"x": "insufficient"}, "held_right": ["a", "b"]}
    scores = {("x", "a"): (.9, .9), ("x", "b"): (.9, .9)}
    assert not supplement(base, scores)
    assert not supplement(base, {("x", "taken"): (1, 1), ("reserved", "b"): (1, 1)})
    assert not supplement(base, {("x", "a"): (.95, 0)})
    assert len(supplement(base, {("x", "a"): (.95, 0)}, False)) == 1


def test_no_baseline_votes_or_mutation():
    source = {"documents": [{"id": "z", "sentences": ["a" * i for i in range(1, 13)]}]}
    prior = retrieve(source, source)
    state = extend(source, source)
    assert state["baseline_count"] == 1
    assert prior["matches"] == state["matches"]


def test_cli(tmp_path):
    a, b, out = [tmp_path / filename for filename in ("a.json", "b.json", "out.json")]
    a.write_text(json.dumps(sample("abcdef")))
    b.write_text(json.dumps(sample("そしてあいう", 2)))
    params = ["cross-language", str(a), str(b), "--out", str(out)]
    main(params)
    assert json.loads(out.read_text())["version"] == "5.4"
    main([*params, "--recurrence"])
    assert json.loads(out.read_text())["matches"][0]["repeat"] > .99
