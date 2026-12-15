import copy
import json

import pytest

from babel.__main__ import main
from babel.chain.withdrawal import abstain, inspect_link
from babel.experiments.withdraw_score import delta


def retained(a="a", b="x"):
    return {"left": a, "before": b, "after": b, "decision": "unverified",
            "old": {"repeat": .1, "error": .45}}


def test_require_multiple_discrepancies_and_protect_repeats():
    row = retained()
    def check(values):
        return inspect_link(row, ({"a": [0.] * 6}, {"x": values}), True)["reason"]
    assert check([1.] * 3) == "too_short"
    assert check([0.] * 5 + [2.]) == "fragile"
    assert check([.31, .31, .31, 2.]) == "fragile"
    assert check([.6, .8, .9, .1]) == "contradicted"
    row["old"]["repeat"] = .3
    assert check([1.] * 6) == "repeat_support"


def test_atomic_abstention_cannot_reassign_or_displace_a_candidate():
    state = {"history": [retained(), dict(retained("b", "y"), decision="blocked", candidate={"right": "x"})],
             "matches": [{"left": "a", "right": "x"}, {"left": "b", "right": "y"}],
             "held_left": list("cdef"), "held_right": list("ziop"), "batch_ready": True}
    before = copy.deepcopy(state)
    tails = ({"a": [0.] * 4, "b": [0.] * 4}, {"x": [.8] * 4, "y": [.9] * 4})
    assert abstain(state, tails, 1)["matches"] == state["matches"]
    output = abstain(state, tails, 2)
    assert state == before
    assert output["history"][0]["decision"] == "withdrawn_without_replacement"
    assert output["history"][0]["previous_decision"] == "unverified"
    assert output["matches"] == [state["matches"][1]]
    assert "x" in output["held_right"] and "a" in output["held_left"]
    assert output["history"][1] == state["history"][1]


def test_withdrawal_metrics_include_missing_partners_and_losses():
    rows = [{"left": "a", "right": "x"}, {"left": "b", "right": "y"}]
    stats = delta(rows, [], {"a": "x"})
    assert stats["retracted"] == stats["lost"] == stats["absent_removed"] == 1
    with pytest.raises(ValueError, match="new assignments"):
        delta(rows[:1], rows, {"a": "x"})


def test_withdrawal_cli_and_invalid_ledgers(tmp_path):
    paths = []
    for c in "abcd":
        path = tmp_path / (c + ".json")
        path.write_text(json.dumps({"documents": [{"id": "d", "sentences": [c * n for n in range(1, 13)]}]}))
        paths.append(str(path))
    out, saved = tmp_path / "out.json", tmp_path / "saved.json"
    args = ["cross-language", *paths[:2], "--out", str(out)]
    check = ["--withdraw", *paths[2:]]
    main([*args, *check])
    assert json.loads(out.read_text())["version"] == "5.8"
    saved.write_text('{"matches":[]}')
    main([*args, *check, "--prior-links", str(saved)])
    assert json.loads(out.read_text())["matches"] == []
    with pytest.raises(SystemExit):
        main([*args, "--prior-links", str(saved)])
    with pytest.raises(SystemExit):
        main([*args, *check, "--prior-links", str(out)])
    for invalid in [1, {"matches": [1]}, {"matches": [{"left": "d", "right": "missing"}]}]:
        saved.write_text(json.dumps(invalid))
        with pytest.raises(SystemExit):
            main([*args, *check, "--prior-links", str(saved)])
