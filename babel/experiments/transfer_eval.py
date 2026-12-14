"""POS transfer diagnostic on the PUD article development partition."""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from babel.experiments import real_parallel as rp
from babel.experiments import role_recovery as rr
from babel.experiments.restore_eval import CODES
from babel.restore import documents
from babel.transfer import _index, transfer


def load(code, seed, manifest):
    public, meta, positions = rr.build_input(code, "dev", seed, False, manifest)
    corpus = {"documents": public["documents"], "has_word_boundaries": True}
    return corpus, meta["target_sha256"], positions


def tags(code, corpus, digest, positions):
    repo = next(repo for repo, name in rr.TARGETS if name == code)
    path, actual = rp.fetch(repo, code)
    if digest != actual:
        raise ValueError("target changed")
    by_sid = {sid: words for sid, words, _ in rp.target_sentences(rp.parse(path))}
    observed = defaultdict(set)
    for doc in corpus["documents"]:
        for i, line in enumerate(doc["sentences"]):
            sid = positions[doc["id"], i]
            for word, (_, tag, _) in zip(line.split(), by_sid[sid], strict=True):
                observed[word].add(tag)
    return {w: next(iter(values)) for w, values in observed.items() if len(values) == 1}


def shuffled(corpus, seed):
    docs = corpus["documents"]
    keys = [d["id"] for d in docs]
    rng = random.Random(seed)
    if len(keys) < 2:
        raise ValueError("at least two documents are needed for a derangement")
    perm = keys.copy()
    while any(a == b for a, b in zip(keys, perm, strict=True)):
        rng.shuffle(perm)
    return {**corpus, "documents": [{**d, "id": k} for d, k in zip(docs, perm, strict=True)]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(rr.MANIFEST.read_text())
    src, digest, positions = load("es_pud", 0, manifest)
    src["categories"] = tags("es_pud", src, digest, positions)
    total, rows = Counter(), {}
    by_label = defaultdict(Counter)
    for language in [*CODES, "fi", "hi", "ko", "tr"]:
        if language == "es":
            continue
        code = language + "_pud"
        dst, sha, positions = load(code, 1, manifest)
        result = transfer(src, dst)
        controls = [transfer(src, shuffled(dst, seed))["summary"]["matches"] for seed in range(5)]
        expected = tags(code, dst, sha, positions)
        proposed = {r["target"]: r["category"] for r in result["matches"] if r["category"] is not None}
        evaluated = expected.keys() & proposed.keys()
        for w in sorted(evaluated):
            by_label[proposed[w]]["evaluated"] += 1
            by_label[proposed[w]]["right"] += int(proposed[w] == expected[w])
        shared = sorted({d["id"] for d in src["documents"]} & {d["id"] for d in dst["documents"]})
        eligible = _index(dict(documents(dst)), shared)
        counts = dict(target_types=len(eligible), eligible_tagged=len(eligible.keys() & expected.keys()),
                      matches=len(result["matches"]), proposed=len(proposed), evaluated=len(evaluated),
                      majority=max(Counter(expected[w] for w in evaluated).values(), default=0),
                      right=sum(proposed[w] == expected[w] for w in evaluated), control_matches=sum(controls),
                      order_pairs=result["order"]["pairs"], same_order=result["order"]["same"])
        total.update(counts)
        rows[code] = {"target_sha256": sha, "paired": result["summary"]["paired"], "counts": counts, "controls": controls}
    report = {"phase": "dev", "source": "es_pud", "source_sha256": digest, "split_sha256": manifest["membership_sha256"],
              "by_prediction": dict(sorted(by_label.items())), "languages": rows, "total": dict(total)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
