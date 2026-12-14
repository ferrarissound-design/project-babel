"""Compare fixed-prefix review with a frozen decision and a complete refit."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from babel.discover import classify
from babel.experiments.discover_eval import fold
from babel.generator.corpus import build_corpus
from babel.generator.languages import FAMILIES
from babel.restore import documents
from babel.review import replay


def evaluate(public, reference, after):
    observed = defaultdict(set)
    for lines in reference["tokens"].values():
        for line in lines:
            for token in line:
                if not token.get("lacuna") and token["concept"]:
                    observed[token["s"]].add((token["concept"], token["sem"]))
    unique = {w: next(iter(values)) for w, values in observed.items() if len(values) == 1}
    docs = list(documents(public))
    counts = Counter(eligible=0, lost=0, rescued=0, fixed=0, spoiled=0, added_right=0, added_wrong=0)
    for key in ("initial", "review", "refit", "checked", "provisional"):
        for suffix in ("held", "right", "wrong"):
            counts[key + "_" + suffix] = 0
    for group in range(3):
        labels = {w: tag for w, (concept, tag) in unique.items() if tag and fold(concept) != group}
        result = replay(docs, labels, after)
        rows = {row["word"]: row for row in result["decisions"]}
        strict = replay(docs, labels, after, checked_only=True)
        assert {r["word"]: r["category"] for r in strict["decisions"]} == {w: r["checked"] for w, r in rows.items()}
        refit = {h["word"]: h["category"] for h in classify(docs, labels)}
        for w, (concept, tag) in unique.items():
            if not tag or fold(concept) != group:
                continue
            counts["eligible"] += 1
            initial = rows.get(w, {}).get("initial")
            final = rows.get(w, {}).get("category")
            assert rows.get(w, {}).get("refit") == refit.get(w)
            for key, guess in (("initial", initial), ("review", final), ("refit", refit.get(w)),
                               ("checked", rows.get(w, {}).get("checked")), ("provisional", rows.get(w, {}).get("provisional"))):
                counts[key + ("_held" if guess is None else "_right" if guess == tag else "_wrong")] += 1
            if initial == final:
                continue
            if initial is None:
                counts["added_right" if final == tag else "added_wrong"] += 1
            elif final is None:
                counts["lost" if initial == tag else "rescued"] += 1
            else:
                counts["fixed" if final == tag else "spoiled" if initial == tag else "still_wrong"] += 1
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = {"documents": 130, "after": 65}
    for start in (0, 3, 6, 9):
        total, rows = Counter(), {}
        for family in FAMILIES:
            for seed in range(start, start + 3):
                public, reference = build_corpus(family, seed, "A", parallel_frac=0)
                counts = evaluate(public, reference, report["after"])
                total.update(counts)
                rows[public["language_id"]] = dict(counts)
        report[f"dev_{start}_{start + 2}"] = {"total": dict(total), "rows": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
