"""Verify all six candidate sets and publish aggregate counts plus blinded offsets."""
import json

from babel.chain.alternative_cut import THRESHOLDS
from babel.chain.context_audit import forms
from babel.experiments.alternative_data import CACHE, OUTPUT, SEED, load, read
from babel.experiments.alternative_score import evaluate, totals, verdict
from babel.experiments.boundary_data import CONTROLS, SHIFTS
from babel.experiments.chain_data import ROOT
from babel.experiments.lexical_publish import verify_plain


def audit(phase):
    inputs, locked, report = load(phase), read(phase, "predictions"), read(phase, "report")
    key = json.loads((CACHE / phase / "key.json").read_text())
    return build_study(inputs, locked, key, report, evaluate, totals, "choices")


def build_study(inputs, locked, key, report, evaluate, totals, field):
    verify_plain({**inputs, "secondary": inputs["secondary"] + inputs["third"]})
    if evaluate(locked, key, inputs) != report:
        raise ValueError("release mismatch")
    examples = []
    for i, ((case, gold, _), row) in enumerate(zip(key["gold"], locked["rows"], strict=True)):
        if case not in SHIFTS and "cuts" not in row:
            continue
        e = {"index": i, "case": case, "gold": gold if case in SHIFTS else None,
             "counts": [len(forms(s)) for s in inputs["pairs"][i][1][12:]]}
        if "cuts" in row:
            cuts = row["cuts"]
            e[field] = row[field]
            e.update(position=row["check"]["position"],
                     witness=cuts["witness"], shuffled=cuts["shuffled"])
        examples.append(e)
    return {"lines": locked["lines"], "examples": examples, "totals": totals({"study": report}),
            "controls": {case: report[case] for case in CONTROLS}}


def main():
    studies = {p: audit(p) for p in SEED}
    summary = verdict({p: read(p, "report") for p in SEED})
    print(summary["tests"], summary["selected"])
    (OUTPUT / "summary.json").write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n")
    data = {"summary": summary, "studies": studies, "thresholds": THRESHOLDS}
    (ROOT / "docs/data/alternative.json").write_text(json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
