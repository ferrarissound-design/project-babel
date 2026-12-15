"""Produce the public audit from locked predictions and post-score labels."""
import json

from babel.experiments.chain_data import ROOT
from babel.experiments.damage import CASES, OUTPUT, SOURCES, materialize, verify


def publish(phase):
    metrics = verify(phase)
    pairs = json.loads((OUTPUT / f"{phase}-lengths.json").read_text())
    public, key = materialize(pairs, phase)
    locked = json.loads((OUTPUT / f"{phase}-predictions.json").read_text())
    samples = {kind: [] for kind in CASES}
    for (x, y), (kind, pos), decision in zip(public, key, locked["v59"], strict=True):
        samples[kind].append([pos, *decision, x[12:], y[12:]])
    return {"metrics": metrics, "samples": samples}


if __name__ == "__main__":
    data = {stage: publish(stage) for stage in SOURCES}
    (ROOT / "docs/data/damage.json").write_text(json.dumps(data, separators=(",", ":"), sort_keys=True) + "\n")
