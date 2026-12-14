import json
from collections import Counter
from itertools import combinations, permutations
from math import factorial

import pytest

from babel.__main__ import main
from babel.chain.cross_language import inversion_tails, profiles, retrieve


def bundle(**docs):
    return {"documents": [{"id": key, "lengths": list(v)} for key, v in docs.items()]}


A = [3, 6, 15, 8, 13, 9, 4, 2, 17, 5, 16, 10]


def test_exact_inversion_null():
    n = 6
    counts = Counter(sum(i > j for i, j in combinations(p, 2)) for p in permutations(range(n)))
    tails = inversion_tails({n})[n]
    for i, bound in enumerate(tails):
        assert bound == pytest.approx(sum(counts[k] for k in range(i+1)) / factorial(n))


def test_disjoint_alphabets_and_inverted_ids():
    left = {"documents": [{"id": "a", "sentences": ["あ" * k + "!" for k in A]}]}
    right = {"documents": [{"id": "a", "sentences": ["a" * k for k in A[::-1]]},
                           {"id": "b", "sentences": ["z" * (2*k) + " 123" for k in A]}]}
    assert profiles(left)["a"] == tuple(A)
    match, = retrieve(left, right)["matches"]
    assert (match["left"], match["right"]) == ("a", "b")
    assert match["trials"] == 2 and match["bound"] == pytest.approx(2 / factorial(len(A)))
    assert match["agree"] == match["comparisons"] == 66


def test_gap_and_ambiguous_offset():
    short = bundle(y=A)
    longer = bundle(x=A[:4]+[41]+A[4:])
    match, = retrieve(short, longer)["matches"]
    assert match["skip_right"] == 4 and match["trials"] == len(A)+1
    assert retrieve(longer, short)["matches"][0]["skip_left"] == 4
    ambiguous = bundle(x=A[:5]+A[4:])
    tied, = retrieve(short, ambiguous)["matches"]
    assert tied["best_offsets"] == 2 and tied["skip_right"] is None


def test_no_forced_assignment_or_evidence_from_ties():
    single = bundle(x=A)
    copies = bundle(a=A, b=A)
    assert not retrieve(single, copies)["matches"]
    assert not retrieve(copies, single)["matches"]
    assert not retrieve(single, bundle(y=[5]*len(A)))["matches"]
    assert not retrieve(single, bundle(y=A[2:]))["matches"]
    short = bundle(a=A[:6], b=[], c=[5]*201)
    assert set(retrieve(short, short)["held_left"].values()) == {"length"}


def test_reject_malformed_or_repeated_inputs():
    doc = bundle(x=A)["documents"][0]
    for bad in ([doc, doc], [{"id": "a", "lengths": [True]}], [{**doc, "sentences": ["x"]}], [{"id": "a", "sentences": [17]}]):
        with pytest.raises(ValueError):
            profiles({"documents": bad})


def test_cli(tmp_path):
    a, b, out = [tmp_path / name for name in ("a.json", "b.json", "out.json")]
    a.write_text(json.dumps(bundle(x=A)))
    b.write_text(json.dumps(bundle(y=A)))
    cmd = ["cross-language", str(a), str(b), "--out"]
    with pytest.raises(SystemExit):
        main([*cmd, str(b)])
    main([*cmd, str(out)])
    assert json.loads(out.read_text())["matches"][0]["right"] == "y"
