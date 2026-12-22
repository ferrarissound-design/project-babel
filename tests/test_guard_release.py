import json
from copy import deepcopy

import pytest

from babel.__main__ import main
from babel.chain.guard_cut import WIDTH
from babel.chain.moved_words import MARGIN
from babel.experiments.alternative_score import totals
from babel.experiments.boundary_data import CASES, CONTROLS
from babel.experiments.chain_data import ROOT, digest
from babel.experiments.guard_data import FINAL, OUTPUT, SEED, previous, read
from babel.experiments.guard_score import METHODS, verdict, verify
from babel.experiments.moved_publish import check_partitions


def dashboard():
    return json.loads((ROOT/"docs/data/guard.json").read_text())


def test_articles_and_adoption_are_locked():
    groups = json.loads((OUTPUT/"partitions.json").read_text())
    assert set(groups) == set(SEED)
    check_partitions({**groups, **previous()})
    for phase, group in groups.items():
        assert set(group) == {*"ABCDE", "test"}
        assert len(group["test"]) == (400 if phase in FINAL else 90)
    reports = {p: read(p, "report") for p in SEED}
    result = verdict({p: reports[p] for p in FINAL})
    assert result == verdict(reports) == dashboard()["summary"] == json.loads((OUTPUT/"summary.json").read_text())
    assert result["selected"] == "fallback" and all(result["tests"]["fallback"].values())
    assert result["totals"]["pair"]["n"] == 2400
    for c in CONTROLS:
        controls = result["controls"][c]
        assert {r["answered"] for r in controls.values()} == {controls["pair"]["answered"]}
        assert controls["pair"]["n"] == 1200
    reports["en-ru"]["early"]["fallback"]["far"] += 10
    assert verdict(reports)["selected"] == "window"


@pytest.mark.parametrize("phase", SEED)
def test_guard_trace_and_error_counts(phase):
    locked, report = read(phase, "predictions"), read(phase, "report")
    assert digest(locked) == report["predictions"]
    assert len(locked["rows"]) == len(CASES)*report["clean"]["pair"]["n"]
    data = dashboard()
    assert (data["margin"], data["width"]) == (MARGIN, WIDTH)
    study = data["studies"][phase]
    assert study["totals"] == totals({phase: report}, methods=METHODS)
    assert study["controls"] == {c: report[c] for c in CONTROLS}
    for row in locked["rows"]:
        verify(row)
    examples = study["examples"]
    assert len(examples) == len({e["index"] for e in examples}) == study["totals"]["combined"]["changed"]
    for e in examples:
        row = locked["rows"][e["index"]]
        assert row["cuts"]["guard"] == e["guard"]
        assert e["cuts"] == {m: row["cuts"][m]["cut"] for m in METHODS}
        assert set(e["cuts"].values()) == {e["cuts"]["pair"], e["cuts"]["combined"]}
        assert e["aligned"] == (e["position"] == e["gold"][0] and
                                (e["cuts"]["pair"]-e["observed"])*(e["gold"][1]-e["observed"]) > 0)
        real = e["guard"]["real"]
        if real["status"] != "overlap":
            new = e["cuts"]["combined"]
            assert real["count"] == min(WIDTH, new if new > e["cuts"]["pair"] else e["size"]-new)
    old = study["totals"]["pair"]
    for mode, stats in study["totals"].items():
        changes = [e for e in examples if e["cuts"][mode] != e["cuts"]["pair"]]
        assert stats["changed"] == len(changes)
        assert stats["won"] == sum(e["aligned"] and e["cuts"][mode] == e["gold"][1] for e in changes)
        assert stats["lost"] == sum(e["aligned"] and e["cuts"]["pair"] == e["gold"][1] for e in changes)
        distances = [(abs(e["cuts"]["pair"]-e["gold"][1]), abs(e["cuts"][mode]-e["gold"][1])) for e in changes if e["aligned"]]
        large = report["large"][mode]
        assert large == {"added": sum(a < 5 <= b for a, b in distances), "prevented": sum(b < 5 <= a for a, b in distances)}
        assert stats["far"]-old["far"] == large["added"]-large["prevented"]
        assert stats["exact"]-old["exact"] == stats["won"]-stats["lost"]
    corrupt = deepcopy(locked["rows"][examples[0]["index"]])
    corrupt["cuts"]["fallback"]["cut"] = -1
    with pytest.raises(ValueError, match="changed guard"):
        verify(corrupt)


def test_guard_cli_requires_five_distinct_sources_and_preserves_existing_links(tmp_path):
    def store(name, value):
        path = tmp_path/name
        path.write_text(json.dumps(value))
        return str(path)

    def doc(s):
        return {"documents": [{"id": "d", "sentences": list(s)}]}

    first, tail = store("first", doc("abcdefghijkl")), store("tail", doc("mnopqr"))
    links = [{"left": "d", "right": "d"}]
    out = tmp_path/"out"
    a, b, c, d, e = [store(k, {"source": k, "parallel": [[k, k]]}) for k in "abcde"]
    args = ["cross-language", first, first, "--line-audit", tail, tail, "--prior-links", store("links", {"matches": links}),
            "--context-pairs", a, "--confirm-pairs", b, "--out", str(out)]
    with pytest.raises(SystemExit):
        main([*args, "--guard-cuts", c, d, e])
    args.extend(["--check-boundaries", "all", "--guard-cuts", c, d])
    for bad in [a, store("label", {"source": "c", "parallel": [["e", "e"]]}),
                store("copy", {"source": "e", "parallel": [["a", "e"]]}), store("empty", {})]:
        with pytest.raises(SystemExit):
            main([*args, bad])
    with pytest.raises(SystemExit):
        main([*args, e, "--pair-cuts"])
    assert not out.exists()
    main([*args, e])
    state = json.loads(out.read_text())
    assert state["version"] == "7.5" and state["refine_cuts"] == "guard"
    assert state["guard_lines"] == dict.fromkeys("ABCDE", 1)
    assert state["diagnostic_only"] and state["matches"] == links
