"""Release v7.4 splits and paired successes and failures without article text."""
import json

from babel.chain.context_audit import forms
from babel.chain.local_cut import MARGIN, score
from babel.experiments.alternative_score import totals
from babel.experiments.boundary_data import CONTROLS, SHIFTS
from babel.experiments.boundary_score import correct
from babel.experiments.chain_data import ROOT
from babel.experiments.lexical_publish import verify_plain
from babel.experiments.local_data import CACHE, OUTPUT, SEED, load, previous, read
from babel.experiments.local_score import METHODS, evaluate_locked, verdict
from babel.experiments.moved_publish import check_partitions


def audit(phase, report, key):
    locked, inputs = read(phase, "predictions"), load(phase)
    verify_plain({**inputs, "secondary": inputs["secondary"] + inputs["third"] + inputs["fourth"]})
    if evaluate_locked(locked, key, inputs) != report or len(key["articles"]["test"]) != report["clean"]["pair"]["n"]:
        raise ValueError("release mismatch")
    examples = []
    for index, ((case, gold, _), row) in enumerate(zip(key["gold"], locked["rows"], strict=True)):
        if case not in SHIFTS or "cuts" not in row:
            continue
        cuts, check = row["cuts"], row["check"]
        positions = {m: cuts[m]["cut"] for m in METHODS}
        if len(set(positions.values())) == 1:
            continue
        i = check["position"]
        size = sum(len(forms(line)) for line in inputs["pairs"][index][1][i:i+2])
        options = [{**o, "scores": {m: score(o, m) for m in METHODS[1:]}} for o in cuts["options"]]
        examples.append({"index": index, "position": i, "observed": check["observed"], "size": size,
                         "aligned": correct(case, gold, check), "gold": gold, "cuts": positions, "options": options})
    return {"totals": totals({phase: report}, methods=METHODS), "controls": {c: report[c] for c in CONTROLS},
            "examples": examples, "lines": locked["lines"], "associations": locked["associations"]}


def main():
    keys = {p: json.loads((CACHE/p/"key.json").read_text()) for p in SEED}
    groups = {p: k["articles"] for p, k in keys.items()}
    check_partitions({**groups, **{"previous-"+p: g for p, g in previous().items()}})
    reports = {p: read(p, "report") for p in SEED}
    studies = {p: audit(p, reports[p], keys[p]) for p in SEED}
    summary = verdict(reports)
    for name, value in (("summary", summary), ("partitions", groups)):
        (OUTPUT/f"{name}.json").write_text(json.dumps(value, sort_keys=True, indent=2)+"\n")
    data = {"studies": studies, "summary": summary, "margin": MARGIN}
    (ROOT/"docs/data/local.json").write_text(json.dumps(data, sort_keys=True, separators=(",", ":"))+"\n")
    print(summary["tests"], summary["selected"])


if __name__ == "__main__":
    main()
