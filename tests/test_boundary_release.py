import json

import pytest

from babel.__main__ import main
from babel.experiments.boundary_data import CASES, CONTROLS, FINAL, OUTPUT, SEED, SHIFTS, read
from babel.experiments.boundary_score import METHODS, accepted, metrics, verdict
from babel.experiments.chain_data import ROOT, digest


def dashboard():
    return json.loads((ROOT / "docs/data/boundary.json").read_text())


def test_summary_and_separate_gates():
    reports = {p: read(p, "report") for p in FINAL}
    assert verdict(reports) == dashboard()["summary"] == json.loads((OUTPUT / "summary.json").read_text())
    reports["es-sv"]["clean"]["both"]["answered"] += 4
    assert not verdict(reports)["checks"]["clean"]
    reports["es-sv"]["wrong"]["moves"]["answered"] += 1
    assert not verdict(reports)["restricted"]["passed"]


@pytest.mark.parametrize("phase", SEED)
def test_locked_release_and_directions(phase):
    locked, report = read(phase, "predictions"), read(phase, "report")
    view = dashboard()["studies"][phase]
    assert report == view["metrics"] and report["predictions"] == digest(locked)
    assert locked["lines"] == view["lines"]
    n = report["early"]["both"]["n"]
    assert len(locked["rows"]) == n*len(CASES)
    shown = {e["index"]: e for e in view["examples"]}
    assert len(shown) == len(view["examples"])
    for i, row in enumerate(locked["rows"]):
        assert set(row) <= {"base", "order", "check"}
        if i not in shown:
            assert "check" not in row
            continue
        e = shown[i]
        assert e["base"] == row["base"][0] and e["check"] == row.get("check")
        if e["gold"]:
            j, cut = e["gold"]
            assert (cut > e["counts"][j-12]) == (e["case"] == "early")
        if "check" in row:
            check = row["check"]
            j = check["position"]-12
            assert check["observed"] == e["counts"][j]
            assert 3 <= check["cut"] <= sum(e["counts"][j:j+2])-3
            assert check["order_margin"] >= .025 and check["length_gain"] >= .45
            assert check["supported"] == ((check["second_gain"] or 0) >= .005)
    for case in SHIFTS:
        events = [(e["gold"], locked["rows"][i]) for i, e in shown.items() if e["case"] == case]
        assert len(events) == n
        assert report[case] == {m: metrics(events, case, m) for m in METHODS}
    for case in CONTROLS:
        for m in METHODS:
            got = sum(accepted(locked["rows"][i], m) for i, e in shown.items() if e["case"] == case)
            assert report[case][m]["answered"] == got


def test_cli_requires_independent_reference_and_keeps_defaults(tmp_path):
    def store(name, value):
        path = tmp_path / name
        path.write_text(json.dumps(value))
        return str(path)

    def doc(s):
        return {"documents": [{"id": "d", "sentences": list(s)}]}

    first, tail = store("first", doc("abcdefghijkl")), store("tail", doc("mnopqr"))
    links = [{"left": "d", "right": "d"}]
    out = tmp_path / "result"
    args = ["cross-language", first, first, "--line-audit", tail, tail, "--prior-links",
            store("links", {"matches": links}), "--context-pairs", store("a", {"parallel": []}), "--out", str(out)]
    with pytest.raises(SystemExit):
        main([*args, "--check-boundaries", "all"])
    args += ["--confirm-pairs", store("b", {"parallel": []})]
    main(args)
    old = json.loads(out.read_text())
    assert old["version"] == "6.5" and "boundary_scope" not in old
    for scope in ("all", "moves"):
        main([*args, "--check-boundaries", scope])
        result = json.loads(out.read_text())
        assert result["version"] == "6.6" and result["boundary_scope"] == scope
        assert result["diagnostics"] == old["diagnostics"] and result["matches"] == links
