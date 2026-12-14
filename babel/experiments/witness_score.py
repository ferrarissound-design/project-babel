"""Score published predictions without refitting or changing the original key."""
import argparse
import json
from collections import Counter

from babel.experiments.chain_data import cipher, digest
from babel.experiments.witness_data import DECODE, DEV, FINAL, OUTPUT, trial, verses
from babel.experiments.witness_predict import save


def spellings(a, b, proposals):
    counts = Counter()
    by_word = {}
    for doc in sorted(a.keys() | b.keys()):
        left, right = a.get(doc, {}), b.get(doc, {})
        for line in sorted(left.keys() | right.keys()):
            x, y = left.get(line, []), right.get(line, [])
            counts["all_tokens"] += len(x)
            counts["all_lines"] += 1
            counts["all_changes"] += sum(w in proposals for w in x)
            if not x or len(x) != len(y):
                continue
            counts["lines"] += 1
            for old, gold in zip(x, y, strict=True):
                counts["tokens"] += 1
                counts["different"] += old != gold
                if old not in proposals:
                    continue
                status = "improved" if proposals[old] == gold else "damaged" if old == gold else "still_wrong"
                counts[status] += 1
                by_word.setdefault(old, Counter())[status] += 1

    n, diff = counts["tokens"], counts["different"]
    changed = sum(counts[k] for k in ("improved", "damaged", "still_wrong"))
    def rate(x, y):
        return round(x / y, 6) if y else None
    return {**{k: counts[k] for k in ("all_tokens", "all_lines", "lines", "tokens", "different", "all_changes", "improved", "damaged", "still_wrong")},
            "excluded_lines": counts["all_lines"] - counts["lines"], "excluded_tokens": counts["all_tokens"] - n,
            "types_proposed": len(proposals), "changed": changed, "precision": rate(counts["improved"], changed),
            "recall": rate(counts["improved"], diff), "agreement": rate(n - diff + counts["improved"] - counts["damaged"], n),
            "by_word": by_word}


def score(phase):
    names = FINAL if phase == "final" else DEV
    prediction = json.loads((OUTPUT / f"{phase}-predictions.json").read_text())
    if prediction["input"] != digest(trial(names)):
        raise ValueError("input mismatch")
    a, b = verses(names), verses(names, True)
    from babel.experiments.chain_score import keys, measures
    gold = keys(False)[0]
    report = {"prediction_hash": digest(prediction), "documents": len(a), "edition_hash": digest(b)}
    for arm, rules in [("raw", {}), ("spelling", prediction["spelling"]["proposals"]), ("control", prediction["control"]["proposals"])]:
        candidate = {meaning: cipher(rules.get(word, word).translate(DECODE)) for word, meaning in prediction["dictionary"].items()}
        report[arm] = {"copy": spellings(a, b, rules), "meaning": measures(candidate, gold[0]), "numbers": measures(candidate, gold[1])}
        if arm != "raw":
            for field in ("meaning", "numbers"):
                for result in ("correct_items", "incorrect_items"):
                    prior, now = (set(report[key][field][result]) for key in ("raw", arm))
                    report[arm][field][result + "_changes"] = {"added": sorted(now - prior), "lost": sorted(prior - now)}
    save(phase, "report", report)
    print(phase, report["prediction_hash"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["dev", "final"])
    score(parser.parse_args().phase)
