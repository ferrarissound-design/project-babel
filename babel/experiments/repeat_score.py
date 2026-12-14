"""Audit the frozen short-document predictions and the incremental decisions."""
import json

from babel.experiments.chain_data import digest
from babel.experiments.realign_score import measures
from babel.experiments.repeat_data import CACHE, CASES, OUTPUT, cli, save


def evaluate(rows, gold, left, right):
    pairs = {(m["left"], m["right"]) for m in rows}
    ids = {a for a, _ in pairs}, {b for _, b in pairs}
    if not (len(rows) == len(ids[0]) == len(ids[1]) and ids[0] <= left and ids[1] <= right):
        raise ValueError("invalid or repeated document")
    return {**measures(pairs, set(gold.items())),
            "held_left": len(left) - len(rows), "held_right": len(right) - len(rows),
            "unpaired_left_claims": len(ids[0] - gold.keys()), "unpaired_right_claims": len(ids[1] - set(gold.values()))}


def score(phase):
    locked = json.loads((OUTPUT / f"{phase}-predictions.json").read_text())
    report = {"predictions": digest(locked)}
    for case in CASES:
        data = json.loads((CACHE / phase / f"{case}.json").read_text())
        key = json.loads((CACHE / phase / f"{case}-key.json").read_text())
        if digest(data) != key["input"] or locked[case]["input"] != key["input"]:
            raise ValueError("changed input")
        left, right = [{d["id"] for d in side["documents"]} for side in data]
        state = locked[case]["state"]
        prior = state["matches"][:state["baseline_count"]]
        row = {"left": len(left), "right": len(right), "truth": len(key["gold"]), "key": digest(key)}
        for method, matches in [("v54", prior), ("length", prior + locked[case]["length_only_additions"]), ("v55", state["matches"])]:
            values = evaluate(matches, key["gold"], left, right)
            if method != "v54":
                correct = values["correct"] - row["v54"]["correct"]
                wrong = values["wrong"] - row["v54"]["wrong"]
                values.update(added_correct=correct, added_wrong=wrong,
                              added_precision=round(correct / (correct + wrong), 6) if correct + wrong else None)
            row[method] = values
        report[case] = row
        print(case, row["v55"])
    controls = [report[k] for k in CASES if k.startswith("shuffle")]
    report["false_positive_rate"] = {m: sum(r[m]["wrong"] for r in controls) / sum(r["left"] for r in controls)
                                     for m in ("v54", "length", "v55")}
    study = report["extract"]
    report["passed"] = (all((report[k]["v55"]["precision"] or 0) >= .95 for k in ("extract", "partial"))
                        and (study["v55"]["added_precision"] or 0) >= .9
                        and study["v55"]["added_correct"] >= .1 * study["truth"]
                        and study["v55"]["f1"] > study["length"]["f1"]
                        and report["false_positive_rate"]["v55"] < .01)
    print(report["false_positive_rate"], report["passed"])
    save(phase, "report", report)


if __name__ == "__main__":
    cli(score)
