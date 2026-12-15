"""Post-score audit. Publish numeric contrasts without source sentences."""
import json

from babel.chain.cross_language import line_length
from babel.experiments.chain_data import ROOT, digest
from babel.experiments.context_data import CACHE, CASES, METHODS, OUTPUT, SEED, load, read
from babel.experiments.context_score import verdict


def audit(phase):
    locked, report = read(phase, "predictions"), read(phase, "report")
    key = json.loads((CACHE / phase / "key.json").read_text())
    data = load(phase)
    if (report["predictions"] != digest(locked) or report["key"] != digest(key)
            or key["input"] != locked["input"] or digest(data) != key["input"]):
        raise ValueError("study inputs or decisions changed")
    examples = {k: [] for k in CASES}
    for i, ((x, y), (case, pos, near)) in enumerate(zip(data["pairs"], key["gold"], strict=True)):
        old, new = locked["v59"][i], locked["v60"][i]
        if case != "swap" and old == new[:2] and new[0] != "swap":
            continue
        example = {"index": i, "position": pos, "near": near, "answers": [locked[m][i][:2] for m in METHODS],
                   "lengths": [list(map(line_length, side[12:])) for side in (x, y)]}
        if len(new) == 3:
            example["contrast"] = new[2]
        examples[case].append(example)
    examples["swap"].sort(key=lambda e: (not e["near"], e["answers"][0] == e["answers"][-1]))
    return {"metrics": report, "examples": examples, "reference": locked["reference_lines"], "associations": locked["associations"]}


def main():
    data = {phase: audit(phase) for phase in SEED}
    summary = verdict({p: study["metrics"] for p, study in data.items()})
    print(summary)
    (OUTPUT / "summary.json").write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n")
    data["summary"] = summary
    (ROOT / "docs/data/context.json").write_text(json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
