import json

import pytest

from babel.__main__ import main
from babel.chain.short_review import ShortReview, continuations, fit, search
from babel.experiments.short_predict import swap


def docs(*items):
    return {"documents": [{"id": k, "sentences": [c * n for n in counts]} for k, c, counts in items]}


def test_short_winner_needs_four_fresh_lines_and_a_clear_margin():
    x = (0., .8, -.25, .5)
    prefix = {("a", "b"): (.95, .91)}
    assert search(prefix, ({"a": x}, {"b": x}), True)["a"]["shared"] == 4
    assert not search(prefix, ({"a": x}, {"b": x[:3]}), True)
    assert not search(prefix, ({"a": x}, {"b": tuple(reversed(x))}), True)
    prefix["a", "c"] = prefix["a", "b"]
    assert not search(prefix, ({"a": x}, {"b": x, "c": x}), True)
    assert fit(x, ()) == (0, None, None)


def test_replay_duplicates_and_unknown_ids():
    base = docs(("a", "x", range(1, 13)), ("b", "y", range(1, 13)))
    assert not continuations(base, base)
    assert not continuations(base, docs(("a", "Y", range(5, 9))))
    assert not continuations(base, docs(("a", "z", range(1, 7)), ("b", "Z", range(6, 0, -1))))
    with pytest.raises(ValueError, match="unknown"):
        continuations(base, docs(("c", "z", range(4))))
    with pytest.raises(ValueError, match="12 initial"):
        continuations(docs(("a", "x", [1])), docs())


def test_never_add_unclaimed_and_no_changes_without_old_counterevidence():
    base = docs(("a", "x", range(1, 13)), ("b", "y", range(12, 0, -1)))
    follow = docs(("a", "z", [7, 9, 1, 3]), ("b", "w", [9, 2, 10, 4]))
    engine = ShortReview((base, base))
    prior = [{"left": "a", "right": "b"}]
    state = engine.run((follow, follow), prior, repeats=False)
    assert state["matches"] == [{"left": "a", "right": "a"}]
    assert state["held_left"] == ["b"] and state["history"][0]["decision"] == "replaced"
    partial = docs(("a", "z", [7, 9, 1, 3]))
    assert engine.run((follow, partial), prior, repeats=False)["matches"] == prior
    assert engine.run((follow, follow), [])["matches"] == []
    with pytest.raises(ValueError, match="one-to-one"):
        engine.run((follow, follow), prior * 2)


def test_swaps_are_bijective_and_reproducible():
    import random
    items = [{"left": str(i), "right": i} for i in range(40)]
    features = {str(i): ((1., 0.), ()) for i in range(40)}
    rows = swap(items, features, random.Random(1))
    assert rows == swap(items, features, random.Random(1))
    assert len({r["right"] for r in rows}) == 40
    assert sum(x != y for x, y in zip(items, rows, strict=True)) == 6


def test_cli_short_review(tmp_path):
    files = []
    for c in "abcd":
        path = tmp_path / (c + ".json")
        path.write_text(json.dumps(docs(("a", c, range(1, 13) if c in "ab" else range(1, 7)))))
        files.append(str(path))
    out = tmp_path / "out.json"
    args = ["cross-language", *files[:2], "--short-recheck", *files[2:], "--out", str(out)]
    main(args)
    assert json.loads(out.read_text())["version"] == "5.7"
    with pytest.raises(SystemExit):
        main([*args, "--recheck", *files[2:]])
    with pytest.raises(SystemExit):
        main([*args[:-1], files[-1]])
