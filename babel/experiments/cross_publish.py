"""Post-score audit. Preserve mistakes and distinguish explanations from predictions."""
import json
from collections import Counter

from babel.experiments.chain_data import ROOT, digest
from babel.experiments.cross_data import BOOKS, CACHE, CASES, EDITIONS, OUTPUT, collect


def audit(phase):
    locked = json.loads((OUTPUT / f"{phase}-predictions.json").read_text())
    report = json.loads((OUTPUT / f"{phase}-report.json").read_text())
    if digest(locked) != report["predictions"]:
        raise ValueError("prediction mismatch")
    result = {"metrics": report, "cases": {}}
    for case in CASES:
        inputs = json.loads((CACHE / phase / f"{case}.json").read_text())
        key = json.loads((CACHE / phase / f"{case}-key.json").read_text())
        if digest(inputs) != locked[case]["input"] or digest(key) != report[case]["key"]:
            raise ValueError("stored input or key changed")
        left, right = [{d["id"]: d["lengths"] for d in side["documents"]} for side in inputs]
        gold = key["gold"]
        state = locked[case]["v54"]
        matches = state["matches"]
        wrong = [m for m in matches if gold.get(m["left"]) != m["right"]]
        correct = [m for m in matches if gold.get(m["left"]) == m["right"]]
        if len(wrong) != report[case]["v54"]["wrong"] or len(correct) != report[case]["v54"]["correct"]:
            raise ValueError("published metrics inconsistent")
        examples = []
        for match in wrong + correct[:3]:
            a, b = match["left"], match["right"]
            example = {"match": match, "left": left[a], "right": right[b], "correct": gold.get(a) == b}
            if not example["correct"] and a in gold:
                example["expected"] = right[gold[a]]
                example["expected_id"] = gold[a]
            examples.append(example)
        bins = {}
        for lo, hi in [(0, 7), (8, 14), (15, 24), (25, 200)]:
            eligible = {a for a in gold if lo <= len(left[a]) <= hi}
            bins[f"{lo}-{hi}"] = [sum(m["left"] in eligible for m in correct), len(eligible)]
        result["cases"][case] = {"held": Counter(state["held_left"].values()), "lengths": bins, "examples": examples}
    return result


def diagnose(data):
    # Recover the chapter label only for errors in the final unmodified profiles.
    lookups = [collect(info, BOOKS, "final") for info in EDITIONS]
    errors = []
    for case in ("paired", "partial"):
        for example in data["cases"][case]["examples"]:
            if example["correct"]:
                continue
            names = [[k for k, v in book.items() if v == example[side]] for side, book in zip(("left", "right"), lookups, strict=True)]
            errors.append({"case": case, "left": names[0], "right": names[1]})
    return errors


def main():
    data = {phase: audit(phase) for phase in ("dev", "final")}
    errors = diagnose(data["final"])
    (OUTPUT / "posthoc.json").write_text(json.dumps(errors, indent=2) + "\n")
    (ROOT / "docs/data/cross-language.json").write_text(json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
