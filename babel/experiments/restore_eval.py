"""Leave each article out and predict every interior token from its neighbours."""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from babel.context import Sides
from babel.experiments import role_recovery as rr
from babel.restore import Evidence, documents

CODES = "es fr it pt de sv ja ru cs id gl".split()


def shuffled(docs):
    rng = random.Random(0)
    return [(key, [rng.sample(line, len(line)) for line in lines]) for key, lines in docs]


def evaluate(docs, extended=False):
    counts = Counter(dict.fromkeys(("total", "single", "single_correct", "two", "two_correct", "three", "three_correct", "conflict"), 0))
    evidence = Evidence(docs)
    sides = Sides(docs) if extended else None
    if extended:
        counts.update(extra=0, extra_correct=0)
    for key, lines in docs:
        for words in lines:
            for i in range(1, len(words) - 1):
                counts["total"] += 1
                result = evidence.query(key, words[i - 1], words[i + 1])
                if sides is not None:
                    extra = sides.query(key, words[max(0, i - 2):i], words[i + 1:i + 3], result, 2)
                    if extra:
                        counts["extra"] += 1
                        counts["extra_correct"] += int(extra["word"] == words[i])
                choices = result["candidates"]
                if len(choices) > 1:
                    counts["conflict"] += 1
                if len(choices) != 1:
                    continue
                word, sources = next(iter(choices.items()))
                for method, guess in (("single", word), ("two", result["selected"]),
                                      ("three", result["selected"] if len(sources) >= 3 else None)):
                    if guess is not None:
                        counts[method] += 1
                        counts[method + "_correct"] += int(guess == words[i])
    return dict(counts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--additional", action="store_true", help="Check four other PUD development languages")
    args = parser.parse_args()
    manifest = json.loads(rr.MANIFEST.read_text())
    rows = {}
    total, control = Counter(), Counter()
    for language in (["fi", "hi", "ko", "tr"] if args.additional else CODES):
        code = language + "_pud"
        public, meta, _ = rr.build_input(code, "dev", 0, False, manifest)
        docs = list(documents({"documents": public["documents"], "has_word_boundaries": True}))
        counts = evaluate(docs, args.extended)
        null = evaluate(shuffled(docs), args.extended)
        control.update(null)
        rows[code] = {"articles": len(docs), "target_sha256": meta["target_sha256"], "counts": counts, "shuffled": null}
        total.update(counts)
    report = {"phase": "dev", "seed": 0, "split_sha256": manifest["membership_sha256"], "languages": rows, "total": dict(total)}
    report["shuffled"] = dict(control)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
