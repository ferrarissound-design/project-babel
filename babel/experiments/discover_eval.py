"""Synthetic development diagnostics with concept-separated category anchors."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from babel.discover import classify, discover
from babel.generator.corpus import build_corpus
from babel.generator.languages import FAMILIES
from babel.restore import documents, restore


def fold(concept):
    return int(hashlib.sha256(concept.encode()).hexdigest(), 16) % 3


def evaluate(public, reference):
    result = discover(public)
    observed = defaultdict(set)
    for lines in reference["tokens"].values():
        for line in lines:
            for t in line:
                if not t.get("lacuna") and t["concept"]:
                    observed[t["s"]].add((t["concept"], t["sem"]))
    unique = {w: next(iter(values)) for w, values in observed.items() if len(values) == 1}
    counts = Counter(solved=int(result["numerals"]["status"] == "solved"), numerals=0, exact=0, unverified=0)
    for word, value in result["numerals"]["inferred"].items():
        counts["numerals"] += 1
        if word not in unique:
            counts["unverified"] += 1
        elif unique[word][0] == f"#{value}":
            counts["exact"] += 1
    docs = list(documents(public))
    for group in range(3):
        labels = {w: tag for w, (concept, tag) in unique.items() if tag and fold(concept) != group}
        for method, hints in [("pairs", restore({**public, "categories": labels}, relations=True)["relations"]["hints"]),
                              ("combined", classify(docs, labels))]:
            for hint in hints:
                word, tag = hint["word"], hint["category"]
                if not tag or word not in unique or not unique[word][1]:
                    continue
                assert fold(unique[word][0]) == group
                for name in ([method, method + "_" + tag] if tag in ("name_place", "name_person") else [method]):
                    counts[name] += 1
                    counts[name + "_correct"] += int(tag == unique[word][1])
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--additional", action="store_true", help="Use development seeds 3 to 5")
    args = parser.parse_args()
    report = {}
    for setting, options in [("standard", {}), ("cleaner", {"lacuna": 0, "var_rate": 0})]:
        rows, total = {}, Counter()
        for family in FAMILIES:
            for seed in (range(3, 6) if args.additional else range(3)):
                public, reference = build_corpus(family, seed, "A", parallel_frac=0, **options)
                counts = evaluate(public, reference)
                total.update(counts)
                rows[public["language_id"]] = dict(counts)
        report[setting] = {"total": dict(total), "rows": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
