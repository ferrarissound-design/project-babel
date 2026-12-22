"""Verify observed-position decisions and publish aggregate counts plus blinded offsets."""
import json

from babel.chain.preserve_cut import THRESHOLDS
from babel.experiments.alternative_publish import build_study
from babel.experiments.chain_data import ROOT
from babel.experiments.preserve_data import CACHE, OUTPUT, SEED, load, read
from babel.experiments.preserve_score import evaluate, totals, verdict


def audit(phase):
    inputs, locked, report = load(phase), read(phase, "predictions"), read(phase, "report")
    key = json.loads((CACHE / phase / "key.json").read_text())
    study = build_study(inputs, locked, key, report, evaluate, totals, "decisions")
    for e in study["examples"]:
        if "decisions" in e:
            e["joint"] = locked["rows"][e["index"]]["cuts"]["joint"]["cut"]
    return study


def main():
    studies = {p: audit(p) for p in SEED}
    summary = verdict({p: read(p, "report") for p in SEED})
    print(summary["tests"], summary["selected"])
    (OUTPUT / "summary.json").write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n")
    data = {"summary": summary, "studies": studies, "thresholds": THRESHOLDS}
    (ROOT / "docs/data/preserve.json").write_text(json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
