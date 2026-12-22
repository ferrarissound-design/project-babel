"""Verify article separation and expose decisions without article text or source paths."""
import json

from babel.chain.moved_words import MARGIN
from babel.experiments.boundary_data import CONTROLS, SHIFTS
from babel.experiments.chain_data import ROOT
from babel.experiments.lexical_publish import verify_plain
from babel.experiments.moved_data import CACHE, OUTPUT, SEED, load, read
from babel.experiments.moved_score import evaluate, totals, verdict


def check_partitions(groups):
    seen = set()
    for group in groups.values():
        for ids in group.values():
            if seen.intersection(ids) or len(set(ids)) != len(ids):
                raise ValueError("article used twice")
            seen.update(ids)


def audit(phase, report, key):
    inputs, locked = load(phase), read(phase, "predictions")
    verify_plain({**inputs, "secondary": inputs["secondary"] + inputs["third"] + inputs["fourth"]})
    if evaluate(locked, key, inputs) != report:
        raise ValueError("release mismatch")
    examples = []
    for i, ((case, gold, _), row) in enumerate(zip(key["gold"], locked["rows"], strict=True)):
        if "decisions" not in row or case not in (*SHIFTS, "clean"):
            continue
        choices = row["decisions"]
        if case != "clean" and len(set(choices.values())) == 1:
            continue
        cuts, check = row["cuts"], row["check"]
        examples.append({"index": i, "position": check["position"], "observed": check["observed"],
                         "gold": gold, "decisions": choices, "real": cuts["real"], "rotated": cuts["rotated"],
                         "edge": cuts["position"].get("delta")})
    return {"examples": examples, "lines": locked["lines"], "associations": locked["associations"],
            "totals": totals({phase: report}), "changes": report["changes"],
            "controls": {c: report[c] for c in CONTROLS}}


def main():
    reports = {p: read(p, "report") for p in SEED}
    keys = {p: json.loads((CACHE/p/"key.json").read_text()) for p in SEED}
    groups = {p: k["articles"] for p, k in keys.items()}
    check_partitions(groups)
    studies = {p: audit(p, reports[p], keys[p]) for p in SEED}
    summary = verdict(reports)
    for filename, value in (("summary", summary), ("partitions", groups)):
        (OUTPUT / f"{filename}.json").write_text(json.dumps(value, sort_keys=True, indent=2)+"\n")
    data = {"summary": summary, "studies": studies, "margin": MARGIN}
    (ROOT / "docs/data/moved.json").write_text(json.dumps(data, sort_keys=True, separators=(",", ":"))+"\n")
    print(summary["tests"], summary["selected"])


if __name__ == "__main__":
    main()
