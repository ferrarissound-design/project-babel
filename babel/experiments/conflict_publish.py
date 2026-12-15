"""Expose every reviewed swap, including retained false alarms and lost correct answers."""
import json

from babel.experiments.chain_data import ROOT, digest
from babel.experiments.conflict_data import CACHE, METHODS, OUTPUT, SEED, load, read
from babel.experiments.conflict_score import verdict
from babel.experiments.context_data import CASES
from babel.experiments.context_score import compare


def audit(phase):
    locked, report = read(phase, "predictions"), read(phase, "report")
    key = json.loads((CACHE / phase / "key.json").read_text())
    if compare(phase, locked, key, load(phase), METHODS) != report or digest(locked) != report["predictions"]:
        raise ValueError("locked decisions or report changed")
    examples = {case: [] for case in CASES}
    for i, (case, pos, near) in enumerate(key["gold"]):
        kind, predicted = locked["v60"][i]
        if kind == "swap":
            examples[case].append({"index": i, "position": predicted, "actual": pos, "near": near, **locked["v61"][i][2]})
    return {"metrics": report, "examples": examples, "reference": locked["reference_lines"], "associations": locked["associations"]}


def main():
    studies = {p: audit(p) for p in SEED}
    summary = verdict({p: study["metrics"] for p, study in studies.items()})
    print(summary)
    (OUTPUT / "summary.json").write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n")
    data = {"summary": summary, "studies": studies}
    (ROOT / "docs/data/conflict.json").write_text(json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
