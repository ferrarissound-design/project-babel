"""Invariants for the published research snapshots. No inference or tuning."""
import json
from pathlib import Path

import pytest

from babel.experiments.chain_data import digest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("case", ["dev", "final", "artificial", "none", "unspaced", "wrong"])
def test_published_predictions_are_locked_and_acyclic(case):
    phase = "dev" if case == "dev" else "final"
    name = "latin" if case in ("dev", "final") else case
    prediction = json.loads((ROOT / f"docs/data/chain-{case}.json").read_text())
    report = json.loads((ROOT / f"results/v5/{phase}.json").read_text())
    assert digest(prediction) == report["results"][name]["v5"]["hash"]
    nodes = {n["id"]: n for n in prediction["nodes"]}
    for node in nodes.values():
        seen = set()
        pending = list(node["depends"])
        while pending:
            key = pending.pop()
            assert key != node["id"]
            if key not in seen:
                pending.extend(nodes[key]["depends"])
                seen.add(key)
        if node["kind"] == "lexical":
            prior = {k for key in seen for k in nodes[key]["used"]}
            assert not prior.intersection(p["doc"] for p in node["support"])
            assert not set(node["training"]).intersection(node["used"])


def test_published_denominators():
    data = json.loads((ROOT / "docs/data/chain-metrics.json").read_text())
    for phase, tasks in data.items():
        assert tasks == json.loads((ROOT / f"results/v5/{phase}.json").read_text())["results"]
        for case in tasks.values():
            for method in ("v44", "root", "v5"):
                for metric in ("meaning", "numbers", "grammar"):
                    if metric in case[method]:
                        row = case[method][metric]
                        assert row["right"] + row["wrong"] + row["held"] == row["n"]
