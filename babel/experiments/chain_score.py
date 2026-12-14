"""Scoring boundary for locked v5 development/final predictions."""
import argparse
import json
from collections import Counter, defaultdict

from babel.chain.evidence import position
from babel.experiments.chain_controls import controls
from babel.experiments.chain_data import CACHE, NUMS, RESULTS, ROOT, cipher, datasets, digest
from babel.restore import documents

LATIN = """unus una unum unius uni uno unam
duo duae duas duos duobus
tres tria trium tribus
quatuor quattuor
quinque
sex
septem
octo
novem
decem
viginti
triginta
quadraginta
quinquaginta
sexaginta
septuaginta
centum"""


def measures(pred, key, substring=False):
    right, wrong, held = [], [], []
    for word, choices in sorted(key.items()):
        if word not in pred:
            held.append(word)
        elif any((v in pred[word] if substring else v == pred[word]) for v in choices):
            right.append(word)
        else:
            wrong.append(word)
    n, answered = len(key), len(right) + len(wrong)
    def rate(a, b):
        return round(a / b, 6) if b else None
    return {"n": n, "right": len(right), "wrong": len(wrong), "held": len(held), "precision": rate(len(right), answered),
            "coverage": rate(answered, n), "accuracy": rate(len(right), n), "error": rate(len(wrong), n), "abstain": rate(len(held), n),
            "correct_items": right, "incorrect_items": wrong}


def keys(final):
    latin = {}
    for line in (RESULTS / "latin-key.txt").read_text().splitlines():
        word, _, *forms = line.split()
        latin[word] = {cipher(w) for w in forms}
    numbers = {en: {cipher(w) for w in words.split()} for en, words in zip(NUMS, LATIN.splitlines(), strict=True)}
    name = "outsider-vso-prefix-7-v1" if final else "gpt6-blind-01"
    ext = json.loads((ROOT / "external/answers" / name / "answer.json").read_text())
    lex, nums = defaultdict(set), defaultdict(set)
    for item in ext["lexicon"]:
        lex[item["meaning"]].add(item["form"])
    for item in ext["numerals"]:
        nums[f"#{item['value']}"].add(item["form"])
    return (latin, numbers), (lex, nums, ext["structure"]["verb_position"])


def score(phase):
    final = phase == "final"
    inputs = list(datasets(final))
    locked = {}
    for name, src, dst in inputs:
        row = json.loads((CACHE / phase / (name + ".json")).read_text())
        if row["input"] != digest([src, dst]) or any(row[m]["hash"] != digest(row[m]["prediction"]) for m in ("v44", "v5")):
            raise ValueError(f"{name} prediction/input hash mismatch")
        locked[name] = row
    latin, external = keys(final)
    results = {}
    for name, src, dst in inputs:
        lock = locked[name]
        v5 = lock["v5"]["prediction"]
        methods = {"v44": {m["source"]: m["target"] for m in lock["v44"]["prediction"]["matches"]},
                   "root": {n["meaning"]: n["word"] for n in v5["nodes"] if n["depth"] == 0 and n["kind"] == "lexical"
                            and n["state"] in ("tentative", "verified")},
                   "v5": {v: k for k, v in v5["dictionary"].items()}}
        metrics = {"input": lock["input"], "documents": len(dst["documents"])}
        for method, pred in methods.items():
            r = {"claims": len(pred)}
            if method in lock:
                r.update({k: lock[method][k] for k in ("seconds", "peak_bytes", "hash")})
            if name == "latin":
                r.update(meaning=measures(pred, latin[0]), numbers=measures(pred, latin[1]))
            elif name == "wrong" or name.startswith("random"):
                r.update(false_positives=len(pred))
            else:
                lex, nums, verb = external
                r.update(meaning=measures(pred, lex, True), numbers=measures(pred, nums))
                predicates = {t for w, t in pred.items() if src and src["categories"].get(w) == "pred"}
                votes = Counter(position(i, line) for _, lines in documents(dst) for line in lines for i, token in enumerate(line)
                                if token in predicates)
                winners = [p for p in votes if votes[p] == max(votes.values())]
                r["grammar"] = measures({"verb": winners[0]} if len(winners) == 1 else {}, {"verb": {verb}})
            metrics[method] = r
        if "meaning" in metrics["v5"]:
            metrics["chain_delta"] = {k: {x: metrics["v5"][k][x] - metrics["root"][k][x] for x in ("right", "wrong")}
                                      for k in ("meaning", "numbers")}
        results[name] = metrics
    return {"phase": phase, "results": results, "controls": controls(final)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["dev", "final"])
    args = parser.parse_args()
    path = RESULTS / (args.phase + ".json")
    payload = json.dumps(score(args.phase), indent=2, sort_keys=True) + "\n"
    if args.phase == "final" and path.exists() and path.read_text() != payload:
        raise ValueError("different final report already exists")
    path.write_text(payload)
