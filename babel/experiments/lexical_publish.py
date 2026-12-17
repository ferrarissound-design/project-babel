"""Join the verified predictions with target offsets and expose count evidence."""
import json

from babel.experiments.chain_data import ROOT
from babel.experiments.cut_publish import build_study
from babel.experiments.lexical_data import CACHE, OUTPUT, SEED, load, plain, read
from babel.experiments.lexical_score import METHODS, verdict


def verify_plain(inputs):
    for group in ("parallel", "secondary", "pairs"):
        for pair in inputs[group]:
            for side in pair:
                for line in side if group == "pairs" else [side]:
                    if plain(line) != line:
                        raise ValueError("unexpected typography")


def audit(phase):
    locked, inputs, report = read(phase, "predictions"), load(phase), read(phase, "report")
    verify_plain(inputs)
    key = json.loads((CACHE / phase / "key.json").read_text())
    study = build_study(locked, key, inputs, report, METHODS)
    for e in study["examples"]:
        if "cuts" in e:
            cuts = locked["rows"][e["index"]]["cuts"]
            e["priorPenalty"] = cuts["pair"]["prior_evidence"]["pair_penalty"]
            e["evidence"] = {m: r["evidence"] for m, r in cuts.items() if "evidence" in r}
    return study


def main():
    studies = {p: audit(p) for p in SEED}
    summary = verdict({p: v["metrics"] for p, v in studies.items()})
    print(summary)
    (OUTPUT / "summary.json").write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n")
    data = {"summary": summary, "studies": studies}
    (ROOT / "docs/data/lexical.json").write_text(json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
