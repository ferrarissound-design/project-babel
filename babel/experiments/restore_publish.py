"""Join gold and predictions for inspection only after the locked reports match."""
import json

from babel.experiments.block_score import target
from babel.experiments.chain_data import ROOT
from babel.experiments.restore_data import CACHE, OUTPUT, SEED, load, read
from babel.experiments.restore_score import evaluate, verdict


def audit(phase):
    locked, report = read(phase, "predictions"), read(phase, "report")
    key = json.loads((CACHE / phase / "key.json").read_text())
    if evaluate(locked, key, load(phase)) != report:
        raise ValueError("study inputs, predictions or scores changed")
    disorder, edges, controls = [], [], []
    for i, ((case, pos, _), row) in enumerate(zip(key["gold"], locked["rows"], strict=True)):
        if case == "disorder":
            disorder.append({"index": i, "gold": pos, "base": row["v63"][0], "result": row.get("selective")})
        elif "selective" in row:
            controls.append({"index": i, "case": case, "result": row["selective"]})
        if "deltas" in row:
            expected = target(case, None if case == "disorder" else pos)
            edges.append({"index": i, "case": case, "interval": row["v63"][1], "deltas": row["deltas"],
                          "held": row["edges"][0] == "held", "correct": None if case == "random" else row["v63"] == expected})
    edges.sort(key=lambda e: (not e["held"], e["index"]))
    return {"metrics": report, "examples": disorder, "edges": edges, "controls": controls,
            "reference": locked["reference_lines"], "associations": locked["associations"]}


def main():
    studies = {p: audit(p) for p in SEED}
    summary = verdict({p: v["metrics"] for p, v in studies.items()})
    print(summary)
    (OUTPUT / "summary.json").write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n")
    data = {"summary": summary, "studies": studies}
    (ROOT / "docs/data/restore.json").write_text(json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
