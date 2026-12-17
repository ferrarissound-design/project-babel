"""Publish only counts, offset histories and verified metrics for the browser."""
import json

from babel.chain.context_audit import forms
from babel.experiments.boundary_data import SHIFTS
from babel.experiments.chain_data import ROOT, digest
from babel.experiments.cut_ablation import MASKS
from babel.experiments.cut_data import CACHE, FINAL, OUTPUT, SEED, load, read
from babel.experiments.cut_score import METHODS, evaluate, offset, verdict


def audit(phase):
    locked, report, inputs = read(phase, "predictions"), read(phase, "report"), load(phase)
    key = json.loads((CACHE / phase / "key.json").read_text())
    return build_study(locked, key, inputs, report, METHODS)


def build_study(locked, key, inputs, report, methods, *, baseline="v66", track_far=False):
    if evaluate(locked, key, inputs, methods=methods, baseline=baseline, track_far=track_far) != report:
        raise ValueError("release mismatch")
    examples = []
    for i, ((case, pos, _), row) in enumerate(zip(key["gold"], locked["rows"], strict=True)):
        if case not in SHIFTS:
            continue
        item = {"index": i, "case": case, "gold": pos,
                "counts": [len(forms(line)) for line in inputs["pairs"][i][1][12:]]}
        if "cuts" in row:
            item["position"] = row["check"]["position"]
            item["cuts"] = {m: offset(row, m) for m in methods}
            item["veto"] = {m: r["candidate"] for m, r in row["cuts"].items() if r["cut"] != r["candidate"]}
        examples.append(item)
    return {"metrics": report, "examples": examples, "lines": locked["lines"]}


def removal(phase, examples):
    frozen, masked = read(phase, "predictions"), read(phase, "ablation")
    if masked["predictions"] != digest(frozen) or masked["input"] != frozen["input"]:
        raise ValueError("ablation mismatch")
    result = {}
    for name in MASKS:
        for cut, row in zip(masked[name], frozen["rows"], strict=True):
            if (cut is None) != ("cuts" not in row):
                raise ValueError("changed coverage")
        result[name] = sum(e.get("position") == e["gold"][0] and masked[name][e["index"]] == e["gold"][1]
                           for e in examples)
    return result


def main():
    studies = {p: audit(p) for p in SEED}
    summary = verdict({p: v["metrics"] for p, v in studies.items()})
    for p in FINAL:
        studies[p]["removal"] = removal(p, studies[p]["examples"])
        print(p, studies[p]["removal"])
    print(summary)
    (OUTPUT / "summary.json").write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n")
    data = {"summary": summary, "studies": studies}
    (ROOT / "docs/data/cut.json").write_text(json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
