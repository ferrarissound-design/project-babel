"""Publish lengths in word forms and cut positions, never chapter text."""
import json

from babel.chain.context_audit import forms
from babel.experiments.boundary_data import CACHE, OUTPUT, SEED, SHIFTS, load, read
from babel.experiments.boundary_score import evaluate, verdict
from babel.experiments.chain_data import ROOT


def audit(phase):
    locked, report, inputs = read(phase, "predictions"), read(phase, "report"), load(phase)
    key = json.loads((CACHE / phase / "key.json").read_text())
    if evaluate(locked, key, inputs) != report:
        raise ValueError("release mismatch")
    examples = []
    for i, ((case, pos, _), row) in enumerate(zip(key["gold"], locked["rows"], strict=True)):
        if case in SHIFTS or "check" in row:
            counts = [len(forms(line)) for line in inputs["pairs"][i][1][12:]]
            examples.append({"index": i, "case": case, "gold": pos if case in SHIFTS else None,
                             "counts": counts, "base": row["base"][0], "check": row.get("check")})
    return {"metrics": report, "examples": examples, "lines": locked["lines"]}


def main():
    studies = {p: audit(p) for p in SEED}
    summary = verdict({p: v["metrics"] for p, v in studies.items()})
    print(summary)
    (OUTPUT / "summary.json").write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n")
    data = {"summary": summary, "studies": studies}
    (ROOT / "docs/data/boundary.json").write_text(json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
