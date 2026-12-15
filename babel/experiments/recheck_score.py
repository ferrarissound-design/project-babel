"""Evaluate changes of identity, including lost correct pairs and abstentions."""
import json

from babel.experiments.chain_data import digest
from babel.experiments.recheck_data import CACHE, CASES, OUTPUT, cli, load, save
from babel.experiments.repeat_score import evaluate


def transitions(before, after, gold):
    old, new = [{m["left"]: m["right"] for m in rows} for rows in (before, after)]
    if new.keys() - old.keys():
        raise ValueError("new claims during recheck")
    changed = {a for a in old if new.get(a) != old[a]}
    wrong = {a for a in old if gold[a] != old[a]}
    repaired = {a for a in changed if gold[a] == new.get(a)}
    withdrawn = changed & wrong
    return {"changed": len(changed), "lost": len(changed - wrong),
            "corrected": len(repaired), "wrong_to_wrong": len((withdrawn - repaired) & new.keys()),
            "retracted": len(withdrawn), "to_held": len(changed - new.keys()),
            "retraction_rate": round(len(withdrawn) / len(wrong), 6) if wrong else None,
            "correction_rate": round(len(repaired) / len(wrong), 6) if wrong else None}


def score(phase):
    locked = json.loads((OUTPUT / f"{phase}-predictions.json").read_text())
    key = json.loads((CACHE / phase / "key.json").read_text())
    inputs = load(phase)
    if digest(inputs) != key["input"] or locked["input"] != key["input"]:
        raise ValueError("changed input")
    ids = [{d["id"] for d in inputs["first-" + s]["documents"]} for s in "LR"]
    gold = key["gold"]
    if ids != [set(gold), set(gold.values())] or len(ids[0]) != len(ids[1]):
        raise ValueError("incomplete gold")
    report = {"predictions": digest(locked), "key": digest(key), "truth": len(gold)}
    for case in CASES:
        entry = locked[case]
        prior = entry["prior"]
        row = report[case] = {"prior": evaluate(prior, gold, *ids)}
        for method in ("length", "v56"):
            after = entry[method]["matches"]
            row[method] = {**evaluate(after, gold, *ids), **transitions(prior, after, gold)}
        print(case, row["prior"]["wrong"], [(row[m]["corrected"], row[m]["lost"], row[m]["to_held"],
                                             row[m]["wrong_to_wrong"]) for m in ("length", "v56")])
    controls = [report[k] for k in CASES if k.startswith("shuffle")]
    n = sum(r["prior"]["correct"] + r["prior"]["wrong"] for r in controls)
    report["control_count"] = n
    report["control_change_rate"] = {m: sum(r[m]["changed"] for r in controls) / n if n else None
                                     for m in ("length", "v56")}
    main, stress = [report[k]["v56"] for k in ("natural", "stress")]
    report["passed"] = bool(main["corrected"] and not main["lost"]
                            and main["wrong"] < report["natural"]["prior"]["wrong"]
                            and (stress["correction_rate"] or 0) >= .5 and not stress["lost"]
                            and stress["corrected"] >= report["stress"]["length"]["corrected"]
                            and n and report["control_change_rate"]["v56"] < .01
                            and not any(r["v56"]["lost"] for r in controls)
                            and not any(report[k]["v56"]["changed"] for k in ("missing", "replay")))
    print(report["truth"], report["passed"])
    save(phase, "report", report)


if __name__ == "__main__":
    cli(score)
