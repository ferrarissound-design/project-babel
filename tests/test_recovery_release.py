"""Check every newly proposed swap, the published matrices and negative controls."""
import json

import pytest

from babel.chain.swap_search import apply_search
from babel.experiments.chain_data import ROOT, digest
from babel.experiments.conflict_data import EDITIONS as PREVIOUS
from babel.experiments.recovery_data import BOOKS, CASES, EDITIONS, FINAL, METHODS, OUTPUT, SEED, read
from babel.experiments.recovery_publish import accidental_swaps
from babel.experiments.recovery_score import verdict
from babel.experiments.witness_data import DEV, FIT, NAMES


def dashboard():
    return json.loads((ROOT / "docs/data/recovery.json").read_text())


def test_blind_split_and_thresholds():
    a, b = [set(BOOKS[k]) for k in FINAL]
    assert (len(a), len(b)) == (25, 31) and a.isdisjoint(b)
    assert (a | b).isdisjoint(NAMES[k] for k in FIT + DEV)
    assert {s for pair in EDITIONS.values() for s in pair}.isdisjoint(s for pair in PREVIOUS.values() for s in pair)
    summary = verdict({k: read(k, "report") for k in FINAL})
    assert summary == dashboard()["summary"] == json.loads((OUTPUT / "summary.json").read_text())


def test_accidental_exchange_never_changes_control_label():
    x, y = list("abcdefghijklmnopqr"), list("abcdefghijklmnopqr")
    shuffled = y[:12][::-1] + [y[13], y[12]] + y[14:]
    key = [["clean", None, False], ["random", None, False]]
    assert accidental_swaps([(x, y), (x, shuffled)], key) == [{"index": 1, "position": 12}]
    assert key[1] == ["random", None, False]
    assert accidental_swaps([(x, y), (x, y)], key) == []


@pytest.mark.parametrize("phase", SEED)
def test_full_search_release(phase):
    locked, report = read(phase, "predictions"), read(phase, "report")
    data = dashboard()["studies"][phase]
    assert report == data["metrics"] and digest(locked) == report["predictions"]
    items = {e["index"]: e for group in data["examples"].values() for e in group}
    assert set(items) == {i for i, r in enumerate(locked["v61"]) if r[0] == "clean"}
    for i, old in enumerate(locked["v61"]):
        for m in METHODS[1:]:
            row = locked[m][i]
            if i not in items:
                assert row == old
                continue
            e = items[i]
            trace = locked["v62"][i][2]
            assert trace.items() <= e.items()
            if "position" in trace:
                assert len(e["matrix"]) == 6 and all(len(r) == 6 for r in e["matrix"])
                j = trace["position"]-12
                a, b = e["matrix"][j:j+2]
                assert abs(a[j+1]+b[j]-a[j]-b[j+1]-1000*trace["gain"]) <= 2.001
            decision = apply_search({"kind": "clean", "position": None}, trace, mutual=m != "gain", surroundings=m == "v62")
            assert row[:2] == [decision["kind"], decision["position"]]
            if m == "v62":
                assert decision["search"] == trace and e["adopted"] == (row[0] == "swap")
    for c in (*CASES, "near"):
        group = [e for e in data["examples"]["swap"] if e["near"]] if c == "near" else data["examples"][c]
        base = report[c]["v61"]
        for m in METHODS:
            r = report[c][m]
            additions = [e for e in group if locked[m][e["index"]][0] == "swap"]
            assert r["searched"] == len(group) and r["added"] == len(additions) == r["local"] - base["local"]
            assert r["held"] == base["held"]
            if c in ("swap", "near"):
                assert r["new_correct"] == sum(e["position"] == e["actual"] for e in additions)
                assert not r["lost"]
            if c not in ("random", "rotate"):
                assert r["n"] == r["held"] + r["correct"] + r["wrong"]
                assert r["correct"] == base["correct"] + r["new_correct"] - r["lost"]
