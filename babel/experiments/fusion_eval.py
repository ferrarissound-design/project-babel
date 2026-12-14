"""Replay two locked development runs and score the fused triples after saving their positions."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from babel.decode import calibration, fusion
from babel.experiments import role_recovery as rr
from babel.experiments.candidate_audit import direct_triples
from babel.experiments.case_patterns import target_tokens
from babel.experiments.decode_eval import LOCK

DESIGN = ("es_pud", "fr_pud", "it_pud", "pt_pud", "de_pud", "sv_pud", "ja_pud", "ru_pud")
CHECK = ("cs_pud", "id_pud")


def restore(lock, words, model):
    records = []
    for r in lock["rows"]:
        key = r["doc"], r["sent"]
        if not r["source_full"]:
            continue
        p = calibration.predict(model, r["meta"]) if r["best"] else 0.0
        if (p >= model["threshold"]) != bool(r["selected"]):
            raise ValueError("Calibration differs from locked decisions")
        records.append(dict(doc=key[0], sent=key[1], tokens=words[key], complete_source=True, best_guess=r["best"],
                            triple=None, calibrated_confidence=round(p, 4)))
    return records


def score(rows, tokens):
    correct = wrong = 0
    for r in rows:
        if r["selected"]:
            if tuple(r["selected"]) in direct_triples(tokens[r["doc"], r["sent"]]):
                correct += 1
            else:
                wrong += 1
    return dict(correct=correct, wrong=wrong, abstain=len(rows) - correct - wrong)


def evaluate(code, tags, cache, mismatch=False):
    manifest = json.loads(rr.MANIFEST.read_text())
    pub, meta, ids = rr.build_input(code, "dev", 0, mismatch, manifest)
    words = {(d["id"], j): s.split() for d in pub["documents"] for j, s in enumerate(d["sentences"])}
    model = calibration.load()
    locks, hashes = [], []
    for tag, cfg in zip(tags, ({}, {"feature_smoothing": 100.0}), strict=True):
        raw = (LOCK / tag / "dev" / f"{code}-0-{int(mismatch)}.json").read_bytes()
        lock = json.loads(raw)
        if (lock["phase"] != "dev" or lock["config"] != cfg or lock["public_sha256"] != rr.digest(pub)
                or lock["split_sha256"] != manifest["membership_sha256"]):
            raise ValueError("Incompatible input or settings")
        hashes.append(hashlib.sha256(raw).hexdigest())
        locks.append(lock)
    rows = fusion.combine(*(restore(lock, words, model) for lock in locks), threshold=model["threshold"])
    payload = rr.canonical(rows).encode()
    path = cache / (code + ("-shifted" if mismatch else "") + ".json")
    if path.exists() and path.read_bytes() != payload:
        raise ValueError("Choose a new prediction cache")
    path.write_bytes(payload)
    tokens = target_tokens(code, ids, meta)
    baseline = [r for r in locks[0]["rows"] if r["source_full"]]
    regular = [dict(r, selected=r["best"] if r["best"] and calibration.predict(model, r["meta"]) >= .5 else None)
               for r in locks[1]["rows"] if r["source_full"]]
    agreement = [dict(r, selected=r["selected"] if r["reason"] == "agreement" else None) for r in rows]
    # At higher explicit thresholds only agreement is eligible. The ranking
    # depends on stored scores and positions, not the grading annotations.
    thresholds = {}
    for threshold in (.5, .55, .6, .65, .7, .75, .8):
        restricted = [dict(r, selected=r["selected"] if sum(r["scores"]) / 2 >= threshold else None) for r in agreement]
        thresholds[str(threshold)] = score(restricted, tokens)
    group = "design" if code in DESIGN else "check" if code in CHECK else "additional"
    return dict(code=code, group=group, mismatch=mismatch, inputs=hashes,
                decisions_sha256=hashlib.sha256(payload).hexdigest(), baseline=score(baseline, tokens),
                smooth=score(regular, tokens), agreement=score(agreement, tokens), v3=score(rows, tokens),
                explicit_thresholds=thresholds, reasons=fusion.summarize(rows)["reasons"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=LOCK / "v3")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tags", nargs=2, default=["smoothed", "regular"])
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    results = [evaluate(code, args.tags, args.cache) for code in DESIGN + CHECK]
    results.extend(evaluate("gl_pud", args.tags, args.cache, shift) for shift in (False, True))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
