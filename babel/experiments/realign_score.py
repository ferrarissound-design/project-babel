"""Strict document and exact-span metrics, including a known-document baseline."""
import json

from babel.experiments.chain_data import digest
from babel.experiments.realign_data import CACHE, CASES, OUTPUT, cli, save
from babel.restore import documents


def measures(pred, gold):
    hit = len(pred & gold)
    def rate(a, b):
        return round(a / b, 6) if b else None
    return {"correct": hit, "wrong": len(pred) - hit, "missed": len(gold) - hit, "precision": rate(hit, len(pred)),
            "recall": rate(hit, len(gold)), "f1": rate(2 * hit, len(pred) + len(gold))}


def compare(docs, links, truth, gold):
    breakdown = {}
    for kind in sorted(set(gold.values())):
        items = {e for e, name in gold.items() if name == kind}
        hits = len(links & items)
        breakdown[kind] = {"hits": hits, "total": len(items), "recall": round(hits / len(items), 6)}
    return {"docs": measures(docs, truth), "lines": measures(links, gold.keys()), "by_kind": breakdown}


def score(phase):
    locked = json.loads((OUTPUT / f"{phase}-predictions.json").read_text())
    report = {"predictions": digest(locked)}
    for case in CASES:
        data = json.loads((CACHE / phase / f"{case}.json").read_text())
        key = json.loads((CACHE / phase / f"{case}-key.json").read_text())
        if digest(data) != key["input"] or key["input"] != locked[case]["input"]:
            raise ValueError("inputs changed")
        left, right = (dict(documents(d)) for d in data)
        gold = {(a, v["copy"], tuple(x), tuple(y)): kind for a, v in key["answers"].items() for x, y, kind in v["links"]}
        truth = {(a, v["copy"]) for a, v in key["answers"].items()}
        matches = locked[case]["prediction"]["matches"]
        docs = {(r["left"], r["right"]) for r in matches}
        links = {(r["left"], r["right"], tuple(e["left"]), tuple(e["right"])) for r in matches for e in r["links"]}
        row = {"v53": compare(docs, links, truth, gold), "key": digest(key)}
        for method, pairs in [("position", set(zip(left, right, strict=True))), ("known", truth)]:
            if not pairs:
                continue
            aligned = {(a, b, (i,), (i,)) for a, b in pairs for i in range(min(len(left[a]), len(right[b])))}
            row[method] = compare(pairs, aligned, truth, gold)
        report[case] = row
    result = report["noisy"]["v53"]
    report["passed"] = bool(all((result[k]["precision"] or 0) >= .95 and (result[k]["recall"] or 0) >= .8 for k in ["docs", "lines"])
                            and all((result["by_kind"].get(k, {}).get("recall", 0)) >= .7 for k in ["join", "split", "swap"])
                            and result["lines"]["f1"] > report["noisy"]["known"]["lines"]["f1"]
                            and report["clean"]["v53"]["lines"]["recall"] >= .95
                            and all(report["random"]["v53"][k]["wrong"] == 0 for k in ["docs", "lines"]))
    save(phase, "report", report)
    for case in CASES:
        print(case, report[case]["v53"])
    print("passed", report["passed"])


if __name__ == "__main__":
    cli(score)
