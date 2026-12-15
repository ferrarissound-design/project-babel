import json

import pytest

from babel.__main__ import main
from babel.chain.context_audit import context_audit, inspect_pair, learn, lexical, references


def example():
    # Equal lengths throughout. Only earlier occurrences disambiguate the two rows.
    left = ["alpha", "bravo", "delta", "eagle", "flora", "giant", "happy", "igloo", "jolly", "koala", "light", "music"]
    right = ["andon", "berry", "cabin", "daisy", "earth", "field", "grape", "honey", "ideal", "jelly", "kiosk", "lemon"]
    return (left + [w + " pane" for w in left[:6]],
            right + [right[i] + " zulu" for i in (0, 2, 1, 3, 4, 5)])


def test_equal_lengths_and_no_feedback():
    a, b = example()
    model = learn([])
    result = inspect_pair(a, b, model)
    assert result["kind"] == "swap" and result["position"] == 13
    assert result["previous"]["kind"] == "clean"
    assert result["context"]["lexical_gain"] == 0
    assert inspect_pair(a, b, model) == result and model == ({}, (set(), set()))
    assert inspect_pair(a, b[:12]+b[:6], model)["reason"] == "missing_or_reused"
    assert "context" not in inspect_pair(a, b[:-1], model)


def test_order_and_independent_reference_counts():
    weights = {("red", "x"): 1., ("blue", "y"): .5}
    assert lexical(["red", "blue"], ["y", "x"], weights, True) == 1.
    assert lexical(["red", "blue"], ["y", "x"], weights, False) == 1.5
    pairs = [["moon", "lune"], ["moon", "lune"], ["star", "etoile"]]
    assert len(references(pairs)) == 2
    assert learn(pairs * 50)[0] == {}
    assert len(references(pairs + [["moon", "sol"]])) == 1
    with pytest.raises(ValueError, match="two strings"):
        learn([["a"]])


def test_reference_lexicon_and_renaming():
    rows = [[word+" "+suffix, target+" "+suffix] for word, target in
            [("apple", "pomme"), ("pear", "poire"), ("grape", "raisin"), ("fruit", "baie")] for suffix in "abcd"]
    weights, seen = learn(rows)
    assert weights["apple", "pomme"] > .5 and len(seen[0]) == 16
    assert learn(rows + rows) == learn(rows)
    assert learn([[a, b.replace("pomme", "abcde")] for a, b in rows])[0]["apple", "abcde"] == weights["apple", "pomme"]


def test_cli_and_preserved_links(tmp_path):
    left, right = example()
    def doc(seq):
        return {"documents": [{"id": "d", "sentences": seq}]}
    links = [{"left": "d", "right": "d"}]
    files = []
    for i, data in enumerate([doc(left[:12]), doc(right[:12]), doc(left[12:]), doc(right[12:]), {"matches": links}, {"parallel": []}]):
        f = tmp_path / f"{i}.json"
        f.write_text(json.dumps(data))
        files.append(str(f))
    dest = tmp_path / "diagnosis.json"
    args = ["cross-language", *files[:2], "--line-audit", *files[2:4], "--prior-links", files[4], "--out", str(dest)]
    main(args)
    assert json.loads(dest.read_text())["version"] == "5.9"
    for options in (["--context-pairs", files[5]], ["--local-context"]):
        main([*args, *options])
        result = json.loads(dest.read_text())
        assert result["diagnostic_only"] and result["matches"] == links
        assert result["diagnostics"][0]["position"] == 13
    with pytest.raises(SystemExit):
        main([*args, "--context-pairs", str(dest)])
    with pytest.raises(SystemExit):
        main([*args, "--ignore-order"])
    with pytest.raises(ValueError, match="string sentences"):
        bad = {"documents": [{"id": "d", "lengths": [10]*6}]}
        context_audit((doc(left[:12]), doc(right[:12])), (bad, bad), links, [])
