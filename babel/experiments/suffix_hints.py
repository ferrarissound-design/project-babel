"""Score single-role suffix clues separately from complete triples on frozen predictions."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from babel.decode import suffix_hints
from babel.decode.hints import supported_roles
from babel.experiments import real_parallel as rp
from babel.experiments.case_patterns import locked_records, target_tokens
from babel.experiments.clause_probe import target_view
from babel.experiments.decode_eval import LOCK


def score(clues, tokens, path):
    raw = json.dumps(clues, sort_keys=True).encode()
    if path.exists() and path.read_bytes() != raw:
        raise ValueError(f"Refusing to overwrite changed predictions: {path}")
    path.write_bytes(raw)
    counts = {role: dict(correct=0, total=0) for role in suffix_hints.ROLES}
    for h in clues:
        row = counts[h["role"]]
        row["total"] += 1
        expected = {"subject": "nsubj", "object": "obj"}[h["role"]]
        row["correct"] += tokens[h["doc"], h["sent"]][h["position"]]["deprel"] == expected
    return dict(roles=counts, covered=len({(h["doc"], h["sent"]) for h in clues}),
                predictions_sha256=hashlib.sha256(raw).hexdigest())


def korean_transfer(words, tokens, profile, cache):
    # Preserve the discovery alphabet, allocating unused private symbols to new characters.
    table, seen = {}, set()
    for key, sent in words.items():
        forms = tuple(rp.rl._clean(t["form"]) for t in tokens[key])
        seen.add(forms)
        for form, encoded in zip(forms, sent, strict=True):
            for ch, symbol in zip(form, encoded, strict=True):
                if table.setdefault(ch, symbol) != symbol:
                    raise ValueError("Changed alphabet")
    path, sha = rp.fetch("UD_Korean-GSD", "ko_gsd")
    gold, sentences = {}, {}
    for i, sentence in enumerate(rp.parse(path)):
        view = target_view(sentence)[0]
        forms = tuple(rp.rl._clean(t["form"]) for t in view)
        if len(forms) < 2 or forms in seen:
            continue
        key = "gsd", i
        sentences[key] = ["".join(table.setdefault(ch, chr(0xF0000 + len(table))) for ch in word) for word in forms]
        gold[key] = view
    clues = suffix_hints.transfer(profile, sentences.items())
    return dict(sentences=len(gold), source_sha256=sha, **score(clues, gold, cache / "ko_gsd.json"))


def evaluate(code, tag, cache):
    records, words, ids, meta, digest = locked_records(code, tag)
    result = suffix_hints.predict(records)
    tokens = target_tokens(code, ids, meta)
    scores = score(result["predictions"], tokens, cache / f"{code}.json")
    baseline = json.loads((LOCK / tag / "dev" / f"{code}-0-0.json").read_bytes())
    previous = {(r["doc"], r["sent"], r["best"][i], ("subject", "verb", "object")[i])
                for r in baseline["rows"] if r["source_full"] and not r["selected"] and r["best"]
                for i, _ in supported_roles(r["meta"])}
    additional = [h for h in result["predictions"] if (h["doc"], h["sent"], h["position"], h["role"]) not in previous]
    unique = score(additional, tokens, cache / f"{code}-additional.json")
    summary = dict(code=code, additional=unique, baseline_sha256=digest, profile=bool(result["profile"]),
                   pending=sum(r["complete_source"] and not r["triple"] for r in records), **scores)
    if code == "ko_pud":
        summary["ko_gsd"] = korean_transfer(words, tokens, result["profile"], cache)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="pattern-base")
    parser.add_argument("--cache", type=Path, default=LOCK / "verified-suffix")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    results = [evaluate(code, args.tag, args.cache) for code in ("ko_pud", "ja_pud", "hi_pud", "es_pud", "de_pud", "tr_pud", "fi_pud")]
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
