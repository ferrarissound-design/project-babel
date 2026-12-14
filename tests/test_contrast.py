import json
from itertools import combinations, product

import pytest

from babel.__main__ import main
from babel.chain import run
from babel.chain.contrast import audit, tail
from babel.experiments.chain_controls import examples


def test_exact_tail_for_multiple_blocks():
    groups = [set("abc"), set("defgh")]
    left, right = set("abdef"), set("adgh")
    draws = [combinations(sorted(g), len(g & right)) for g in groups]
    counts = [len(left & set(a + b)) for a, b in product(*draws)]
    obs, expected, p = tail(groups, left, right)
    assert obs == 2
    assert expected == pytest.approx(sum(counts) / len(counts))
    assert p == pytest.approx(sum(x >= obs for x in counts) / len(counts))
    assert tail([], set(), set()) == (0, 0, 1)


def candidate(word, strength=1., against=()):
    return dict(id=word, word=word, meaning="same", depth=0, depends=[], strength=strength,
                support=[{"doc": d} for d in "abc"], state="held", reason="ambiguous",
                against=[{"doc": d, "reason": "source_only"} for d in against])


def test_margin_keeps_ties_and_counterexamples_on_hold():
    docs = set("abcdefghijklmnop")
    for score, against, result in [(1., "", "held"), (.7, "", "tentative"), (.4, "de", "held")]:
        pair = [candidate("a", against=against), candidate("b", score)]
        audit(pair, docs, {})
        assert [n["state"] for n in pair] == [result, "held"]
        assert pair[0]["contrast"]["prior_reason"] == "ambiguous"


def test_nonsignificant_rival_does_not_inflate_margin():
    pair = [candidate("a", .90), candidate("b", 1., "de")]
    audit(pair, set("abcdefghij"), {})
    assert pair[1]["reason"] == "chance"
    assert pair[0]["contrast"]["margin"] == .075
    assert pair[0]["state"] == "held"


def test_block_confound_and_dependency_withdrawal():
    target, source = examples()
    for data in (target, source):
        for i in range(10):
            key = f"extra{i}"
            data["documents"].append({"id": key, "phase": "check", "sentences": [[key]]})
    before = run(target, source, contrast=True)
    assert before["dictionary"]["moki"] == "boat"
    assert before["contrast"]["signal"]
    # One block per document leaves no distinguishable alignment.
    for doc in target["documents"]:
        doc["block"] = doc["id"]
    assert run(target, source)["dictionary"] == before["dictionary"]
    after = run(target, source, before, contrast=True)
    assert not after["contrast"]["signal"] and not after["dictionary"]
    for n in after["nodes"]:
        if n["kind"] == "lexical":
            assert n["contrast"]["p"] == 1
            assert n["state"] == "withdrawn"
            assert n["history"][-1]["revision"] == 2
    target["documents"][0]["block"] = []
    with pytest.raises(ValueError, match="block"):
        run(target, source, contrast=True)


def test_filtered_parent_drops_child_even_with_other_signal():
    root, other, child = [candidate(w) for w in "xyz"]
    for n in (root, other, child):
        n.update(meaning=n["word"], state="verified", reason="replicated", used=list("abc"))
    root.update(support=[{"doc": d} for d in "12"], used=list("12"))
    child.update(depth=1, depends=["x"])
    audit([root, other, child], set("12abcdefghijklmnop"), {"1": "tiny", "2": "tiny"})
    assert root["reason"] == "chance" and other["state"] == "verified"
    assert child["contrast"]["p"] < .025 and child["reason"] == "lost_basis"
    assert child["contrast"]["blocks"] == 1 and child["state"] == "held"


def test_cli_opt_in(tmp_path):
    out = tmp_path / "state.json"
    main(["chain", "examples/v5/target.json", "--reference", "examples/v5/source.json",
          "--contrast", "--out", str(out)])
    db = json.loads(out.read_text())
    assert db["version"] == "5.1" and not db["contrast"]["signal"]
    assert run(*examples())["version"] == "5.0"
