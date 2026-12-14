"""Describe remaining failures after scoring, without proposing or rescoring links."""
import json

from babel.chain.recurrence import encode, similarity
from babel.experiments.chain_data import digest
from babel.experiments.repeat_data import BOOKS, CACHE, EDITIONS, OUTPUT, collect


def main():
    locked = json.loads((OUTPUT / "final-predictions.json").read_text())
    report = json.loads((OUTPUT / "final-report.json").read_text())
    if digest(locked) != report["predictions"]:
        raise ValueError("predictions changed")
    audit = {}
    for case in ("extract", "natural"):
        inputs = json.loads((CACHE / "final" / f"{case}.json").read_text())
        key = json.loads((CACHE / "final" / f"{case}-key.json").read_text())
        if digest(inputs) != locked[case]["input"] or digest(key) != report[case]["key"]:
            raise ValueError("inputs changed")
        gold = key["gold"]
        state = locked[case]["state"]
        matches = {row["left"]: row["right"] for row in state["matches"]}
        if case == "natural":
            lengths = [{d["id"]: len(d["sentences"]) for d in side["documents"]} for side in inputs]
            separate = {a for a, b in gold.items() if min(lengths[0][a], lengths[1][b]) < 12}
            original = {r["left"]: r["right"] for r in state["matches"][:state["baseline_count"]]}
            audit["outside_extract"] = {"total": len(separate), "v54_correct": sum(original.get(i) == gold[i] for i in separate),
                                        "v55_correct": sum(matches.get(i) == gold[i] for i in separate)}
            continue
        left, right = map(encode, inputs)
        labels = []
        for info, side in zip(EDITIONS, inputs, strict=True):
            index = {tuple(sentences[:12]): k for k, sentences in collect(info, BOOKS, "final").items()}
            labels.append({d["id"]: index[tuple(d["sentences"])] for d in side["documents"]})
        errors = []
        for a, b in matches.items():
            if gold[a] == b:
                continue
            errors.append({"left": labels[0][a], "right": labels[1][b],
                           "proposed_repeat": round(similarity(left[a][1], right[b][1]), 6),
                           "expected_repeat": round(similarity(left[a][1], right[gold[a]][1]), 6)})
        audit["errors"] = errors
    (OUTPUT / "posthoc.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    main()
