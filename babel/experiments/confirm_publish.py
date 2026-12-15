"""Join the placement history to gold only after verifying the scored releases."""
import json

from babel.experiments.chain_data import ROOT
from babel.experiments.confirm_data import CACHE, OUTPUT, SEED, load, read
from babel.experiments.confirm_score import evaluate, outcome, positions, verdict


def audit(phase):
    locked, report = read(phase, "predictions"), read(phase, "report")
    key = json.loads((CACHE / phase / "key.json").read_text())
    if evaluate(locked, key, load(phase)) != report:
        raise ValueError("study inputs, predictions or scores changed")
    examples, controls = [], []
    for i, ((case, pos, _), row) in enumerate(zip(key["gold"], locked["rows"], strict=True)):
        before, after = [positions(row, m) for m in ("v64", "v65")]
        if case == "disorder":
            examples.append({"index": i, "gold": pos, "base": row["base"][0], "before": before, "after": after,
                             "from": outcome(before, pos), "to": outcome(after, pos), "review": row.get("review"),
                             "gaps": row.get("v65", {}).get("gaps")})
        elif any(v is not None for v in before + after):
            controls.append({"index": i, "case": case, "before": before, "after": after})
    return {"metrics": report, "models": locked["models"], "overlap": locked["overlap"],
            "examples": examples, "controls": controls}


def main():
    studies = {p: audit(p) for p in SEED}
    summary = verdict({p: v["metrics"] for p, v in studies.items()})
    print(summary)
    (OUTPUT / "summary.json").write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n")
    data = {"summary": summary, "studies": studies}
    (ROOT / "docs/data/confirm.json").write_text(json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
