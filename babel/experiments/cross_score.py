"""Score only after the complete prediction file exists."""
import json

from babel.experiments.chain_data import digest
from babel.experiments.cross_data import CACHE, CASES, OUTPUT, cli, save
from babel.experiments.realign_score import measures


def score(phase):
    locked = json.loads((OUTPUT / f"{phase}-predictions.json").read_text())
    report = {"predictions": digest(locked)}
    for case in CASES:
        data = json.loads((CACHE / phase / f"{case}.json").read_text())
        key = json.loads((CACHE / phase / f"{case}-key.json").read_text())
        if digest(data) != key["input"] or key["input"] != locked[case]["input"]:
            raise ValueError("changed input")
        expected = key["gold"]
        left, right = [{d["id"] for d in item["documents"]} for item in data]
        row = {"left": len(left), "right": len(right), "truth": len(expected), "key": digest(key)}
        for method in ("count", "sorted", "v54"):
            result = locked[case][method]
            if method == "v54":
                result = {r["left"]: r["right"] for r in result["matches"]}
            if not set(result) <= left or not set(result.values()) <= right or len(set(result.values())) != len(result):
                raise ValueError("invalid assignment")
            row[method] = {**measures(set(result.items()), set(expected.items())),
                           "held_left": len(left) - len(result), "held_right": len(right) - len(result),
                           "unpaired_left_claims": len(result.keys() - expected.keys()),
                           "unpaired_right_claims": len(set(result.values()) - set(expected.values()))}
        report[case] = row
        print(case, row["v54"])
    controls = [report[case] for case in CASES if case.startswith("shuffle")]
    report["false_positive_rate"] = sum(c["v54"]["wrong"] for c in controls) / sum(c["left"] for c in controls)
    report["passed"] = (all((report[k]["v54"]["precision"] or 0) >= .95 and report[k]["v54"]["recall"] >= cutoff
                            for k, cutoff in [("paired", .45), ("missing", .25), ("partial", .4)])
                        and all(report["paired"]["v54"]["f1"] > report["paired"][m]["f1"] for m in ("count", "sorted"))
                        and report["false_positive_rate"] < .01)
    print("passed", report["passed"])
    save(phase, "report", report)


if __name__ == "__main__":
    cli(score)
