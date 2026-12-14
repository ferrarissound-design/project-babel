"""Diagnostic only: hide POS by word type and compare with neighbouring forms."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from babel.context import category_hints
from babel.experiments import real_parallel as rp
from babel.experiments import role_recovery as rr
from babel.experiments.restore_eval import CODES
from babel.restore import restore


def score(edges, tags):
    counts = Counter(pairs=len(edges), same=0, eligible=0, hinted=0, correct=0)
    for edge in edges:
        a, b = edge["a"], edge["b"]
        if a in tags and b in tags:
            counts["eligible"] += 1
            counts["same"] += int(tags[a] == tags[b])
    for fold in range(5):
        known = {word: tag for word, tag in tags.items() if int(rr.digest(word), 16) % 5 != fold}
        for hint in category_hints(edges, known):
            word = hint["word"]
            if word in tags and hint["category"] is not None:
                assert word not in known
                counts["hinted"] += 1
                counts["correct"] += int(hint["category"] == tags[word])
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(rr.MANIFEST.read_text())
    rows, total = {}, Counter()
    for language in CODES:
        code = language + "_pud"
        public, meta, positions = rr.build_input(code, "dev", 0, False, manifest)
        edges = restore({"documents": public["documents"], "has_word_boundaries": True}, relations=True)["relations"]["edges"]
        repo = next(repo for repo, name in rr.TARGETS if name == code)
        path, digest = rp.fetch(repo, code)
        if digest != meta["target_sha256"]:
            raise ValueError("target changed")
        by_sid = {sid: words for sid, words, _ in rp.target_sentences(rp.parse(path))}
        observed = defaultdict(set)
        for doc in public["documents"]:
            for i, line in enumerate(doc["sentences"]):
                sid = positions[doc["id"], i]
                for word, (_, tag, _) in zip(line.split(), by_sid[sid], strict=True):
                    observed[word].add(tag)
        tags = {word: next(iter(values)) for word, values in observed.items() if len(values) == 1}
        counts = score(edges, tags)
        total.update(counts)
        rows[code] = {"counts": dict(counts), "target_sha256": digest}
    result = {"phase": "dev", "split_sha256": manifest["membership_sha256"], "languages": rows, "total": dict(total)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
