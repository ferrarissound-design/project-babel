"""Export post-score evidence and agreement checks without raw text."""
import json

from babel.chain.recurrence import encode
from babel.experiments.chain_data import ROOT, digest
from babel.experiments.repeat_data import CACHE, CASES, OUTPUT


def audit(phase):
    predictions = json.loads((OUTPUT / f"{phase}-predictions.json").read_text())
    report = json.loads((OUTPUT / f"{phase}-report.json").read_text())
    if digest(predictions) != report["predictions"]:
        raise ValueError("prediction mismatch")
    samples = {}
    for case in CASES:
        inputs = json.loads((CACHE / phase / f"{case}.json").read_text())
        key = json.loads((CACHE / phase / f"{case}-key.json").read_text())
        if digest(inputs) != predictions[case]["input"] or digest(key) != report[case]["key"]:
            raise ValueError("inputs changed")
        gold = key["gold"]
        state = predictions[case]["state"]
        extra = state["matches"][state["baseline_count"]:]
        wrong = [r for r in extra if gold.get(r["left"]) != r["right"]]
        correct = [r for r in extra if gold.get(r["left"]) == r["right"]]
        if len(wrong) != report[case]["v55"]["added_wrong"] or len(correct) != report[case]["v55"]["added_correct"]:
            raise ValueError("score mismatch")
        samples[case] = []
        if not extra:
            continue
        left, right = map(encode, inputs)
        for item in wrong + correct[:4]:
            a, b = item["left"], item["right"]
            sample = {"link": item, "correct": gold.get(a) == b, "size": len(left[a][0]),
                      "left": [round(v, 5) for v in left[a][1]], "right": [round(v, 5) for v in right[b][1]]}
            samples[case].append(sample)
    return {"metrics": report, "examples": samples}


def main():
    data = {phase: audit(phase) for phase in ("dev", "final")}
    (ROOT / "docs/data/recurrence.json").write_text(json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
