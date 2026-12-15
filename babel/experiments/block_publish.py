"""Recheck scores and publish exact positions plus coarse disorder verdicts separately."""
import json

from babel.experiments.block_data import CACHE, CASES, METHODS, OUTPUT, SEED, load, read
from babel.experiments.block_score import evaluate, target, verdict
from babel.experiments.chain_data import ROOT


def audit(phase):
    locked, report = read(phase, "predictions"), read(phase, "report")
    key = json.loads((CACHE / phase / "key.json").read_text())
    if evaluate(locked, key, load(phase)) != report:
        raise ValueError("study inputs, predictions or scores changed")
    groups = {case: [] for case in CASES}
    for i, (case, pos, _) in enumerate(key["gold"]):
        rows = [locked[m][i][:2] for m in METHODS]
        if case not in ("block", "rotate", "disorder") and all(row == rows[0] for row in rows):
            continue
        final = locked["guarded"][i]
        trace = final[2] if len(final) == 3 else None
        groups[case].append({"index": i, "gold": target(case, pos), "answers": rows, "trace": trace})
    for rows in groups.values():
        rows.sort(key=lambda r: (r["answers"][-1] != r["gold"], r["answers"][0][0] != "swap", r["index"]))
    return {"metrics": report, "examples": groups, "reference": locked["reference_lines"], "associations": locked["associations"]}


def main():
    studies = {p: audit(p) for p in SEED}
    reports = {p: study["metrics"] for p, study in studies.items()}
    summary = {m: verdict(reports, m) for m in ("v63", "guarded")}
    print(summary)
    (OUTPUT / "summary.json").write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n")
    data = {"summary": summary, "studies": studies}
    (ROOT / "docs/data/blocks.json").write_text(json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
