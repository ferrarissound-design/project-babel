"""Compare two locked development runs sentence by sentence, without exporting text."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from babel.experiments import decode_eval as de
from babel.experiments import role_recovery as rr


def outcomes(rows, curve, metrics):
    """grade() emits one curve label per eligible row with a best guess, including abstentions."""
    eligible = [r for r in rows if r["source_full"]]
    states = {}
    labels = iter(curve)
    for row in eligible:
        key = row["doc"], int(row["sent"])
        if key in states:
            raise ValueError(f"Duplicate sentence {key}")
        if row["selected"] is not None and row["selected"] != row["best"]:
            raise ValueError("Claim differs from the graded best guess")
        state = "abstain"
        if row["best"]:
            label = next(labels, None)
            if label is None or label[0] != row["confidence"]:
                raise ValueError("Missing or misaligned label")
            if row["selected"] is not None:
                state = "correct" if label[1] else "wrong"
        states[key] = state
    counts = Counter(states.values())
    if next(labels, None) is not None or any(counts[k] != metrics[k] for k in ("correct", "wrong", "abstain")):
        raise ValueError("Labels disagree with the shared scorer")
    return states


def review_counts(original, stronger, after):
    """Group review-only predictions by the number of supported roles in the second fit."""
    pending = {(r["doc"], int(r["sent"])) for r in original
               if r["source_full"] and r["best"] and r["selected"] is None}
    counts = {str(i): {"correct": 0, "wrong": 0} for i in range(4)}
    order = []
    for row in stronger:
        key = row["doc"], int(row["sent"])
        if key in pending and row["selected"] is not None:
            meta = row["meta"] or {}
            support = sum(meta.get(f"{r}_anchor", 0) >= 0.5 for r in "svo")
            counts[str(support)][after[key]] += 1
            order.append(after[key])
    size = sum(sum(counts[k].values()) for k in ("2", "3"))
    return counts, order[:size].count("correct")


def compare(code, tags, seed=0, mismatch=False):
    manifest = json.loads(rr.MANIFEST.read_text())
    public, meta, _ = rr.build_input(code, "dev", seed, mismatch, manifest)
    expected = dict(code=code, phase="dev", seed=seed, mismatch=mismatch,
                    public_sha256=rr.digest(public), split_sha256=manifest["membership_sha256"])
    runs, states, predictions = [], [], []
    for tag in tags:
        path = de.LOCK / tag / "dev" / f"{code}-{seed}-{int(mismatch)}.json"
        raw = path.read_bytes()
        lock = json.loads(raw)
        if any(lock[k] != v for k, v in expected.items()):
            raise ValueError(f"Input mismatch for {path}")
        metrics, curve = de.grade(code, seed, mismatch, path, meta, "dev")
        state = outcomes(lock["rows"], curve, metrics)
        predictions.append(lock["rows"])
        states.append(state)
        runs.append(dict(tag=tag, config=lock["config"], predictions_sha256=hashlib.sha256(raw).hexdigest(),
                         counts=Counter(state.values())))
    before, after = states
    if before.keys() != after.keys():
        raise ValueError("Eligible sentence sets differ")
    transitions = Counter(f"{v}->{after[k]}" for k, v in before.items())
    counts, baseline = review_counts(*predictions, after)
    return dict(**expected, runs=runs, transitions=transitions, review_by_role_count=counts,
                original_order_correct_at_priority_count=baseline)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs=2)
    parser.add_argument("--codes", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mismatch", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results = [compare(c, args.tags, args.seed, args.mismatch) for c in args.codes.split(",")]
    args.out.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
