"""Check individual clues from locked development predictions against target UD syntax."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from babel.decode.hints import supported_roles
from babel.experiments import real_parallel as rp
from babel.experiments import role_recovery as rr
from babel.experiments.clause_probe import target_view
from babel.experiments.decode_eval import LOCK


def score(rows, tokens):
    stats = {r: {"correct": 0, "total": 0} for r in ("subject", "verb", "object")}
    pending = covered = 0
    for row in rows:
        if not row["source_full"] or row["selected"] is not None:
            continue
        pending += 1
        clues = supported_roles(row["meta"]) if row["best"] else []
        covered += bool(clues)
        for i, _ in clues:
            token = tokens[(row["doc"], row["sent"])][row["best"][i]]
            ok = token["upos"] == "VERB" if i == 1 else token["deprel"] == ("nsubj" if i == 0 else "obj")
            role = ("subject", "verb", "object")[i]
            stats[role]["total"] += 1
            stats[role]["correct"] += int(ok)
    return dict(pending=pending, covered=covered, roles=stats)


def evaluate(code, tag):
    raw = (LOCK / tag / "dev" / f"{code}-0-0.json").read_bytes()
    lock = json.loads(raw)
    manifest = json.loads(rr.MANIFEST.read_text())
    public, meta, ids = rr.build_input(code, "dev", 0, False, manifest)
    if lock["public_sha256"] != rr.digest(public) or lock["split_sha256"] != manifest["membership_sha256"]:
        raise ValueError("Input mismatch")
    repo = next(r for r, c in rr.TARGETS if c == code)
    path, sha = rp.fetch(repo, code)
    if sha != meta["target_sha256"]:
        raise ValueError("Target changed")
    parsed = {s["sent_id"]: s for s in rp.parse(path)}
    tokens = {key: target_view(parsed[sid])[0] for key, sid in ids.items()}
    return dict(code=code, predictions_sha256=hashlib.sha256(raw).hexdigest(), public_sha256=lock["public_sha256"],
                **score(lock["rows"], tokens))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codes", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results = [evaluate(c, args.tag) for c in args.codes.split(",")]
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
