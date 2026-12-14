"""Lock both arms of the contrast study before loading the lexical answer keys."""
import argparse
import json
import random
from collections import defaultdict

from babel.chain import run
from babel.experiments.chain_data import CACHE, ROOT, digest, latin

BOOKS = "Job Prov Eccl Song Isa Jer Lam Ezek Dan Hos Joel Amos Mic Nah Hab Zeph Hag Zech Mal".split()


def inputs(final):
    src, dst = latin(False, books=BOOKS if final else None)
    docs = dst["documents"]
    groups = defaultdict(list)
    for i, doc in enumerate(docs):
        doc["block"] = doc["id"].split(":")[0]
        groups[doc["block"]].append(i)
    yield "paired", src, dst
    def permuted(order):
        return {**dst, "documents": [{**doc, "sentences": docs[order[i]]["sentences"]} for i, doc in enumerate(docs)]}
    yield "shift", src, permuted([i - 1 for i in range(len(docs))])
    for seed in [51, 52, 53]:
        rng = random.Random(seed)
        order = {}
        for indices in groups.values():
            if len(indices) < 2:
                raise ValueError("a block cannot be deranged")
            other = indices.copy()
            while any(i == j for i, j in zip(indices, other, strict=True)):
                rng.shuffle(other)
            order.update(zip(indices, other, strict=True))
        yield f"within_{seed}", src, permuted(order)


def predict(phase):
    folder = CACHE / "contrast" / phase
    folder.mkdir(exist_ok=True, parents=True)
    for name, src, dst in inputs(phase == "final"):
        path = folder / (name + ".json")
        data = {"input": digest([src, dst]), "documents": len(dst["documents"])}
        if path.exists() and phase == "final":
            if json.loads(path.read_text())["input"] != data["input"]:
                raise ValueError("changed final input")
            continue
        for method in ("v50", "v51"):
            result = run(dst, src, contrast=method == "v51")
            data[method] = {"dictionary": result["dictionary"], "hash": digest(result["dictionary"]),
                            "prediction_hash": digest(result), "contrast": result.get("contrast")}
            print(name, method, len(result["dictionary"]), flush=True)
        path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True))


def score(phase):
    locked = {}
    for name, src, dst in inputs(phase == "final"):
        data = json.loads((CACHE / "contrast" / phase / (name + ".json")).read_text())
        if digest([src, dst]) != data["input"] or any(digest(data[m]["dictionary"]) != data[m]["hash"] for m in ("v50", "v51")):
            raise ValueError("input or prediction mismatch")
        locked[name] = data
    # Publish the predictions as well as their hashes, before reading the key.
    output = ROOT / "results/v51" / (phase + ".json")
    output.parent.mkdir(parents=True, exist_ok=True)
    predictions = output.with_name(phase + "-predictions.json")
    raw = json.dumps(locked, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    if predictions.exists() and phase == "final" and predictions.read_text() != raw:
        raise ValueError("changed final predictions")
    predictions.write_text(raw)
    from babel.experiments.chain_score import keys, measures
    gold = keys(False)[0]
    for name, row in locked.items():
        for method in ("v50", "v51"):
            arm = row[method]
            pred = {v: k for k, v in arm.pop("dictionary").items()}
            arm["claims"] = len(pred)
            if name == "paired":
                arm["meaning"], arm["numbers"] = [measures(pred, key) for key in gold]
        if name == "paired":
            for key in ("meaning", "numbers"):
                row[key + "_changes"] = {}
                for items in ("correct_items", "incorrect_items"):
                    before, after = (set(row[m][key][items]) for m in ("v50", "v51"))
                    row[key + "_changes"][items] = {"lost": sorted(before - after), "added": sorted(after - before)}
    text = json.dumps(locked, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    if output.exists() and phase == "final" and output.read_text() != text:
        raise ValueError("changed final report")
    output.write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["dev", "final"])
    args = parser.parse_args()
    predict(args.phase)
    score(args.phase)
