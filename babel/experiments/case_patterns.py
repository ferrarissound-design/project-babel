"""Postposition study on locked dev predictions and a separate untranslated corpus."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from babel.decode import case_patterns, order_patterns
from babel.experiments import real_parallel as rp
from babel.experiments import role_recovery as rr
from babel.experiments.candidate_audit import direct_triples
from babel.experiments.clause_probe import target_view
from babel.experiments.decode_eval import LOCK

ROLES = case_patterns.ROLES


def lock_score(rows, tokens, destination):
    payload = rr.canonical(rows) + "\n"
    if destination.exists() and destination.read_text(encoding="utf-8") != payload:
        raise ValueError(f"Use another output directory for changed predictions: {destination}")
    destination.write_text(payload, encoding="utf-8")
    correct = 0
    for row in rows:
        key = row["doc"], row["sent"]
        positions = tuple(row["triple"][k] for k in ROLES)
        correct += positions in direct_triples(tokens[key])
    return dict(candidates=len(rows), correct=correct, wrong=len(rows) - correct,
                predictions_sha256=hashlib.sha256(destination.read_bytes()).hexdigest())


def external(words, tokens, pattern, destination, method=case_patterns):
    # Reuse the discovery corpus's spelling substitution for shared tokens. New
    # types get distinct opaque IDs. Matching tests equality only.
    table = {}
    seen = set()
    for key, sent in words.items():
        forms = tuple(rp.rl._clean(t["form"]) for t in tokens[key])
        seen.add(forms)
        for form, symbol in zip(forms, sent, strict=True):
            if table.setdefault(form, symbol) != symbol:
                raise ValueError("Inconsistent substitution")
    path, sha = rp.fetch("UD_Japanese-GSD", "ja_gsd")
    encoded, gold = {}, {}
    for i, sentence in enumerate(rp.parse(path)):
        view = target_view(sentence)[0]
        forms = tuple(rp.rl._clean(t["form"]) for t in view)
        if len(forms) < 2 or forms in seen:
            continue
        key = ("gsd", i)
        encoded[key] = [table.setdefault(f, f"#{len(table)}") for f in forms]
        gold[key] = view
    rows = method.transfer(pattern, encoded.items())
    scores = lock_score(rows, gold, destination)
    return dict(source_sha256=sha, sentences=len(gold), with_triples=sum(bool(direct_triples(t)) for t in gold.values()), **scores)


def locked_records(code, tag):
    raw = (LOCK / tag / "dev" / f"{code}-0-0.json").read_bytes()
    locked = json.loads(raw)
    manifest = json.loads(rr.MANIFEST.read_text())
    public, meta, ids = rr.build_input(code, "dev", 0, False, manifest)
    if locked["public_sha256"] != rr.digest(public) or locked["config"] != {"use_anchors": False}:
        raise ValueError("Expected unshifted development predictions without anchors")
    words = {(d["id"], j): s.split() for d in public["documents"] for j, s in enumerate(d["sentences"])}
    records = []
    for row in locked["rows"]:
        key = row["doc"], row["sent"]
        triple = dict(zip(ROLES, row["selected"], strict=True)) if row["selected"] else None
        records.append(dict(doc=key[0], sent=key[1], tokens=words[key], complete_source=row["source_full"],
                            triple=triple, best_guess=row["best"]))
    return records, words, ids, meta, hashlib.sha256(raw).hexdigest()


def target_tokens(code, ids, meta):
    repo = next(r for r, c in rr.TARGETS if c == code)
    path, sha = rp.fetch(repo, code)
    if sha != meta["target_sha256"]:
        raise ValueError("Changed target")
    parsed = {s["sent_id"]: s for s in rp.parse(path)}
    return {k: target_view(parsed[sid])[0] for k, sid in ids.items()}


def evaluate(code, tag, out, method=case_patterns):
    records, words, ids, meta, digest = locked_records(code, tag)
    result = method.predict(records)
    tokens = target_tokens(code, ids, meta)
    scores = lock_score(result["predictions"], tokens, out / f"{code}.json")
    summary = dict(code=code, baseline_sha256=digest,
                   eligible=sum(r["complete_source"] for r in records),
                   baseline_claimed=sum(bool(r["triple"]) for r in records),
                   baseline_correct=sum(tuple(r["triple"].values()) in direct_triples(tokens[r["doc"], r["sent"]])
                                        for r in records if r["triple"]), **scores)
    if method is order_patterns:
        # Compare the inferred order with the distribution of all direct triples in eligible sentences.
        reference = dict.fromkeys(order_patterns.ORDERS, 0)
        for row in records:
            if row["complete_source"]:
                for triple in direct_triples(tokens[row["doc"], row["sent"]]):
                    order = "".join(r for _, r in sorted(zip(triple, "SVO", strict=True)))
                    reference[order] += 1
        summary.update(reference_triples=reference, order=result["order"], votes=result["votes"], side=(result["pattern"] or {}).get("side"))
    if code == "ja_pud":
        summary["ja_gsd"] = external(words, tokens, result["pattern"], out / "ja_gsd.json", method)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--discover-order", action="store_true")
    parser.add_argument("--tag", default="pattern-base")
    parser.add_argument("--cache", type=Path, default=LOCK / "case-study")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    method = order_patterns if args.discover_order else case_patterns
    codes = ["ja_pud", "ko_pud", "hi_pud"]
    if args.discover_order:
        codes.extend(["es_pud", "de_pud"])
        args.cache = args.cache / "order"
        args.cache.mkdir(exist_ok=True)
    results = [evaluate(code, args.tag, args.cache, method) for code in codes]
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
