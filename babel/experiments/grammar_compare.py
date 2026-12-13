"""Compare fixed grammar settings on paired development inputs using locked best triples."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from babel.decode import calibration
from babel.experiments import role_recovery as rr
from babel.experiments.decode_eval import LOCK, grade


def rescore(curve, model, threshold, eligible):
    # The threshold only affects reporting. Score from the full feature vector before rounding.
    answers = [ok for _, ok, features in curve if features and calibration.predict(model, features) >= threshold]
    return dict(correct=sum(answers), wrong=len(answers) - sum(answers), abstain=eligible - len(answers))


def compare(code, tags):
    manifest = json.loads(rr.MANIFEST.read_text())
    public, meta, _ = rr.build_input(code, "dev", 0, False, manifest)
    expected = rr.digest(public)
    model = calibration.load()
    runs = []
    for tag, config, threshold in zip(tags, ({}, {"feature_smoothing": 100.0}), (model["threshold"], 0.5), strict=True):
        path = LOCK / tag / "dev" / f"{code}-0-0.json"
        raw = path.read_bytes()
        lock = json.loads(raw)
        if lock["public_sha256"] != expected or lock["split_sha256"] != manifest["membership_sha256"] or lock["config"] != config:
            raise ValueError(f"Wrong input or configuration: {path}")
        metrics, curve = grade(code, 0, False, path, meta, "dev")
        baseline = rescore(curve, model, model["threshold"], metrics["eligible"])
        if any(metrics[k] != v for k, v in baseline.items()):
            raise ValueError(f"Recomputed claims differ from locked scoring: {path}")
        runs.append(dict(config=config, threshold=threshold, predictions_sha256=hashlib.sha256(raw).hexdigest(),
                         at_default_threshold=baseline, metrics=rescore(curve, model, threshold, metrics["eligible"])))
    return dict(code=code, public_sha256=expected, runs=runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs=2)
    parser.add_argument("--codes", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results = [compare(c, args.tags) for c in args.codes.split(",")]
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
