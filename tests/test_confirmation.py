import json

import pytest

from babel.__main__ import main
from babel.chain.confirmation import confirm, reconcile, separate
from babel.chain.context_audit import learn
from babel.chain.restoration import restoration
from babel.experiments.confirm_predict import shuffled

ORDER = (2, 1, 4, 0, 5, 3)


def test_both_sides_of_ambiguous_references_are_excluded_before_shuffle():
    a = [["ABCDEz", "a"], ["abcdex", "b"]]
    b = [["ABCDE!", "c"], ["x", "a"], ["y", "B!"], ["z", "d"], ["w", "e"]]
    assert separate(a, b) == b[-2:]
    assert sorted(shuffled(separate(a, b), 123)) == [["w", "d"], ["z", "e"]]
    assert learn(separate(a, a))[0] == {}
    with pytest.raises(ValueError):
        separate(a, [["missing"]])


def test_thresholds_and_conflict_never_silently_replace_a_row():
    gaps = [.034, .034, .070, .035, .035, .034]
    before = restoration(ORDER, gaps)
    other = (2, 1, 0, 4, 5, 3)
    result, trace = reconcile(before, (ORDER, gaps), (other, [.011, .010, .070, .070, .1, .009]))
    assert trace["added"] == [12] and trace["withdrawn"] == [15]
    assert result["original_positions"] == [14, None, 16, None, 17, None]
    assert result["read_right_in_order"] is None
    assert before == restoration(ORDER, gaps)
    assert reconcile(None, (ORDER, gaps), (other, [.1]*6))[0] is None
    for a, b in [(.007999, .1), (.03, .014999), (.01, .034999)]:
        assert reconcile(None, (ORDER, [a]*6), (ORDER, [b]*6))[0] is None


def test_rescue_and_guards():
    left = list("abcdefghijklmnopqr")
    right = left[:12] + [left[12+j] for j in ORDER]
    model = ({(i, i): 1. for i in left}, (set(), set()))
    scores = [[.004 if j == chosen else 0. for j in range(6)] for chosen in ORDER]
    base = {"kind": "held", "order_check": {"prefix_margin": .1}}
    result = confirm(left, right, model, model, base, scores)
    assert result["previous"] == base and result["confirmation"]["control"]["at_least"] == 0
    assert result["restoration"]["read_right_in_order"] == [15, 13, 12, 17, 14, 16]
    assert confirm(left, right, model, model, base, None) == base
    empty = learn([])
    reused = (model[0], ({("r",)}, set()))
    for a, b, reason in [(empty, model, "prefix_permutation"), (model, empty, "weak_second_prefix"),
                         (model, reused, "unusable_tail")]:
        held = confirm(left, right, a, b, base, scores)
        assert held["kind"] == "held" and held["confirmation"]["status"] == reason


def test_cli_opt_in(tmp_path, monkeypatch):
    def reject_rescue(*args):
        pytest.fail("the CLI must never reopen an undetected case")

    monkeypatch.setattr("babel.chain.confirmation.confirm", reject_rescue)

    def store(name, data):
        path = tmp_path / name
        path.write_text(json.dumps(data))
        return str(path)

    first = store("first", {"documents": [{"id": "d", "sentences": list("abcdefghijkl")}]})
    tail = store("tail", {"documents": [{"id": "d", "sentences": list("mnopqr")}]})
    links = [{"left": "d", "right": "d"}]
    ref = store("ref", {"source": "A", "parallel": [["a", "x"]]})
    out = tmp_path / "result"
    args = ["cross-language", first, first, "--line-audit", tail, tail, "--prior-links", store("links", {"matches": links}),
            "--out", str(out), "--confirm-pairs", ref]
    with pytest.raises(SystemExit):
        main(args)
    with pytest.raises(SystemExit):
        main([*args, "--context-pairs", ref])
    main([*args, "--context-pairs", store("b", {"source": "B", "parallel": [["a", "y"]]})])
    data = json.loads(out.read_text())
    assert data["matches"] == links and data["diagnostic_only"] and data["version"] == "6.5"
    assert data["confirmation_scope"] == "existing"
    assert data["second_lines"] == 0 and data["restore_order"]
