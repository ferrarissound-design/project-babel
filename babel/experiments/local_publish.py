"""Release v7.4 splits and paired successes and failures without article text."""
import json

from babel.chain.context_audit import forms
from babel.chain.local_cut import MARGIN, score
from babel.experiments import local_data, local_score
from babel.experiments.alternative_score import totals
from babel.experiments.boundary_data import CONTROLS, SHIFTS
from babel.experiments.boundary_score import correct
from babel.experiments.chain_data import ROOT
from babel.experiments.lexical_publish import verify_plain
from babel.experiments.local_score import METHODS
from babel.experiments.moved_publish import check_partitions


def local_trace(cuts):
    return {"options": [{**o, "scores": {m: score(o, m) for m in METHODS[1:]}} for o in cuts["options"]]}


def audit(phase, report, key, *, data=local_data, scoring=local_score, trace=local_trace):
    locked, inputs = data.read(phase, "predictions"), data.load(phase)
    other = inputs["secondary"] + inputs["third"] + inputs["fourth"] + inputs.get("fifth", [])
    verify_plain({**inputs, "secondary": other})
    if scoring.evaluate_locked(locked, key, inputs) != report or len(key["articles"]["test"]) != report["clean"]["pair"]["n"]:
        raise ValueError("release mismatch")
    examples = []
    for index, ((case, gold, _), row) in enumerate(zip(key["gold"], locked["rows"], strict=True)):
        if case not in SHIFTS or "cuts" not in row:
            continue
        cuts, check = row["cuts"], row["check"]
        positions = {m: cuts[m]["cut"] for m in scoring.METHODS}
        if len(set(positions.values())) == 1:
            continue
        i = check["position"]
        size = sum(len(forms(line)) for line in inputs["pairs"][index][1][i:i+2])
        examples.append({"index": index, "position": i, "observed": check["observed"], "size": size,
                         "aligned": correct(case, gold, check), "gold": gold, "cuts": positions, **trace(cuts)})
    return {"totals": totals({phase: report}, methods=scoring.METHODS), "controls": {c: report[c] for c in CONTROLS},
            "examples": examples, "lines": locked["lines"], "associations": locked["associations"]}


def publish(data, scoring, trace, filename, **metadata):
    keys = {p: json.loads((data.CACHE/p/"key.json").read_text()) for p in data.SEED}
    groups = {p: k["articles"] for p, k in keys.items()}
    check_partitions({**groups, **{"previous-"+p: g for p, g in data.previous().items()}})
    reports = {p: data.read(p, "report") for p in data.SEED}
    studies = {p: audit(p, reports[p], keys[p], data=data, scoring=scoring, trace=trace) for p in data.SEED}
    summary = scoring.verdict(reports)
    for name, value in (("summary", summary), ("partitions", groups)):
        (data.OUTPUT/f"{name}.json").write_text(json.dumps(value, sort_keys=True, indent=2)+"\n")
    result = {"studies": studies, "summary": summary, **metadata}
    (ROOT/"docs/data"/filename).write_text(json.dumps(result, sort_keys=True, separators=(",", ":"))+"\n")
    print(summary["tests"], summary["selected"])


def main():
    publish(local_data, local_score, local_trace, "local.json", margin=MARGIN)


if __name__ == "__main__":
    main()
