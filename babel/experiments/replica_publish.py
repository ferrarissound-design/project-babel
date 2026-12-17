"""Expose the old position, competing position and reasons for each decision."""
import json

from babel.experiments.chain_data import ROOT
from babel.experiments.cut_publish import build_study
from babel.experiments.lexical_publish import verify_plain
from babel.experiments.replica_data import CACHE, OUTPUT, SEED, load, read
from babel.experiments.replica_score import METHODS, verdict


def audit(phase):
    locked, inputs, report = read(phase, "predictions"), load(phase), read(phase, "report")
    verify_plain(inputs)
    key = json.loads((CACHE / phase / "key.json").read_text())
    study = build_study(locked, key, inputs, report, METHODS, baseline="pair", track_far=True)
    for e in study["examples"]:
        if "cuts" in e:
            cuts = locked["rows"][e["index"]]["cuts"]
            e["reasons"] = {m: r["reasons"] for m, r in cuts.items() if "reasons" in r}
            e["trace"] = {k: cuts["two"][k] for k in ("distance", "edge_delta", "lexical_delta")}
            e["trace"]["shuffled"] = cuts["shuffled"]["edge_delta"]
    return study


def main():
    studies = {p: audit(p) for p in SEED}
    summary = verdict({p: v["metrics"] for p, v in studies.items()})
    print(summary)
    (OUTPUT / "summary.json").write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n")
    data = {"summary": summary, "studies": studies}
    (ROOT / "docs/data/replica.json").write_text(json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
