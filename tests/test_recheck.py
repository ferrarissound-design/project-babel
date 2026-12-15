import json

import pytest

from babel.__main__ import main
from babel.chain.recheck import fresh, reconcile, review
from babel.experiments.recheck_score import transitions


def docs(*rows):
    return {"documents": [{"id": k, "sentences": [c * (n + 1) for n in range(12)]} for k, c in rows]}


def test_swaps_displacements_and_protected_owner():
    prior = {"a": "1", "b": "2"}
    scores = {("a", "1"): (.1, .2), ("b", "2"): (.1, .2)}
    winners = {"a": {"right": "2"}, "b": {"right": "1"}}
    rows = reconcile(prior, scores, winners, True, True)
    assert [h["after"] for h in rows] == ["2", "1"]
    assert all(h["decision"] == "replaced" and "displaced_by" not in h for h in rows)
    assert [h["after"] for h in reconcile(prior, scores, winners, False, True)] == ["1", "2"]
    del winners["b"]
    rows = reconcile(prior, scores, winners, True, True)
    assert rows[1]["after"] is None and rows[1]["displaced_by"] == "a"
    scores["b", "2"] = (.2, .41)
    assert reconcile(prior, scores, winners, True, True)[0]["decision"] == "blocked"
    del scores["b", "2"]
    assert reconcile(prior, scores, winners, True, True)[0]["decision"] == "blocked"


def test_replay_duplicates_missing_and_invalid():
    old = docs(("a", "a"), ("b", "b"))
    new = docs(("a", "c"), ("b", "C"))
    assert not fresh(old, new)["documents"]
    new["documents"][0]["sentences"].reverse()
    assert not fresh(old, new)["documents"]
    assert not fresh(old, docs(("a", "B")))["documents"]
    matches = [{"left": "a", "right": "b"}]
    for extra in [(new, old), (old, old), (docs(), docs())]:
        result = review((old, old), extra, matches)
        assert result["matches"] == matches and result["held_left"] == ["b"]
        assert result["history"][0]["decision"] == "missing_or_reused"
    with pytest.raises(ValueError, match="one-to-one"):
        review((old, old), (new, new), matches * 2)
    with pytest.raises(ValueError, match="unknown"):
        fresh(old, docs(("c", "y")))


def test_recheck_cli_and_overwrite(tmp_path):
    paths = [tmp_path / f"{c}.json" for c in "abcd"]
    for p, c in zip(paths, "abcd", strict=True):
        p.write_text(json.dumps(docs(("d", c))))
    args = ["cross-language", *map(str, paths[:2]), "--recheck", *map(str, paths[2:]), "--out"]
    out = tmp_path / "audit.json"
    main([*args, str(out)])
    result = json.loads(out.read_text())
    assert result["history"][0]["decision"] == "supported"
    assert result["matches"] == [{"left": "d", "right": "d"}]
    with pytest.raises(SystemExit):
        main([*args, str(paths[-1])])


def test_retraction_is_not_necessarily_correction():
    def rows(targets):
        return [{"left": k, "right": v} for k, v in zip("abcd", targets)]
    stats = transitions(rows("1325"), rows("423"), dict(zip("abcd", "1234")))
    assert stats["lost"] == 1 and stats["corrected"] == 2
    assert stats["retracted"] == 3 and stats["to_held"] == 1
    assert stats["correction_rate"] == .666667 and stats["wrong_to_wrong"] == 0
