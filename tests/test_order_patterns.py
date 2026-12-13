import json
import random

import pytest

from babel.decode import order_patterns as op
from babel.decode.engine import Decoder, decode
from babel.decode.report import render


def records(order, side, n=50):
    rows = []
    for i in range(n):
        words, positions = [], {}
        for letter in order:
            pair = [f"{letter}{i}", letter.lower()]
            if side == "before":
                pair.reverse()
            positions[letter] = len(words) + int(side == "before")
            words.extend(pair)
        rows.append(dict(doc=f"d{i // 10}", sent=i % 10, tokens=words, complete_source=True, triple=None,
                         best_guess=[positions[r] for r in "SVO"], roles={}, status="undetermined",
                         reason="low", reason_code="below_threshold"))
    return rows


@pytest.mark.parametrize("order", op.ORDERS)
@pytest.mark.parametrize("side", ["before", "after"])
def test_six_orders_both_marker_directions(order, side):
    rows = records(order, side)
    result = op.predict(rows)
    assert result["order"] == order and result["votes"][order] == 50
    assert result["pattern"]["side"] == side
    assert len(result["predictions"]) == 50
    assert result["predictions"][0]["training_sentences"] == 40
    pattern = json.loads(json.dumps(result["pattern"]))
    words = rows[0]["tokens"]
    prediction, = op.transfer(pattern, [(("new", 0), words)])
    assert list(prediction["triple"].values()) == rows[0]["best_guess"]
    assert not op.transfer(pattern, [(("new", 1), words + ["s"])])
    assert not op.transfer(pattern, [(("new", 2), ["[…]" if x == "V0" else x for x in words])])


def test_weak_evidence_and_ambiguous_verb_abstain():
    rows = records("SVO", "after")
    assert op.predict(rows[:39])["order"] is None
    assert op.predict(rows[:25] + records("OSV", "after")[25:])["pattern"] is None
    assert not op.predict([dict(r, doc="only") for r in rows])["predictions"]
    assert not op.transfer(op.predict(rows)["pattern"], [(("d", 0), "A s B v C v D o".split())])
    rows[0]["triple"] = dict(zip(op.ROLES, rows[0]["best_guess"], strict=True))
    assert len(op.predict(rows)["predictions"]) == 49


def test_report_and_untranslated_controls(monkeypatch):
    rows = records("VOS", "before")
    monkeypatch.setattr(Decoder, "grounded", lambda self: rows)
    public = {"documents": [{"id": "new", "sentences": ["v read o book s child"]}]}
    cfg = {"discover_order": True}
    result = decode(public, cfg)
    assert result["summary"]["claimed"] == 0
    assert result["summary"]["order_untranslated"] == 1
    md = render(result, max_sentences=1)
    assert "VOS 50票" in md and "述語 `read`@1（直前 `v`）" in md
    assert not decode(public, cfg, hypotheses=False)["order_patterns"]["untranslated"]
    assert "order_patterns" not in decode(public)


@pytest.mark.parametrize("order", op.ORDERS)
@pytest.mark.parametrize("side", ["before", "after"])
def test_decode_discovers_order_from_public_examples(order, side):
    rng = random.Random(19)
    public = {"documents": [], "parallel": []}
    for i in range(100):
        doc = str(i // 10)
        if i % 10 == 0:
            public["documents"].append(dict(id=doc, sentences=[]))
        s, o = rng.sample(range(18), 2)
        v = rng.randrange(10)
        forms = {"S": f"k{s}", "O": f"k{o}", "V": f"w{v}"}
        markers = {"S": "α", "V": "β", "O": "γ"}
        words = []
        for role in order:
            pair = [forms[role], markers[role]]
            words.extend(pair[::-1] if side == "before" else pair)
        public["documents"][-1]["sentences"].append(" ".join(words))
        args = [dict(role="subject", head=f"N{s}"), dict(role="object", head=f"N{o}")]
        public["parallel"].append(dict(doc=doc, sent=i % 10, translation=dict(pred=f"P{v}", args=args)))
    result = decode(public, dict(restarts=(1,), passes=5, use_anchors=False, discover_order=True))
    profile = result["order_patterns"]["pattern"]
    assert profile["order"] == order and profile["side"] == side
    assert profile["markers"] == ["α", "γ"]
