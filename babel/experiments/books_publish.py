"""Recheck predictions and publish work-level rates and exceptions without book text."""
import json

from babel.chain.preserve_cut import THRESHOLDS
from babel.experiments.alternative_publish import build_study
from babel.experiments.books_data import CACHE, OUTPUT, SEED, load, read
from babel.experiments.books_score import evaluate, verdict
from babel.experiments.chain_data import ROOT
from babel.experiments.preserve_score import totals


def audit(phase, report):
    key = json.loads((CACHE / phase / "key.json").read_text())
    locked = read(phase, "predictions")
    study = build_study(load(phase), locked, key, report, evaluate, totals, "decisions")
    cases = []
    for row in study.pop("examples"):
        if "decisions" not in row:
            continue
        if row["case"] != "clean" and not (row["gold"] and None in row["decisions"].values()):
            continue
        i = row["index"]
        position = row["position"]
        cuts = locked["rows"][i]["cuts"]
        entry = {"index": i, "position": position, "observed": row["counts"][position-12],
                 "gold": row["gold"], "decisions": row["decisions"], "joint": cuts["joint"]["cut"]}
        for k in ("witness", "shuffled"):
            entry[k] = {m: r.get("delta", r["status"]) for m, r in row[k].items()}
        if "works" in key:
            entry["work"] = key["works"][key["indices"][i]]
        cases.append(entry)
    study.update(cases=cases, works=report.get("works", {}))
    return study


def main():
    reports = {p: read(p, "report") for p in SEED}
    studies = {p: audit(p, report) for p, report in reports.items()}
    summary = verdict(reports)
    data = {"summary": summary, "studies": studies, "thresholds": THRESHOLDS}
    (OUTPUT / "summary.json").write_text(json.dumps(summary, sort_keys=True, indent=2)+"\n")
    (ROOT / "docs/data/books.json").write_text(json.dumps(data, sort_keys=True, separators=(",", ":"))+"\n")
    print(summary["tests"], summary["selected"])


if __name__ == "__main__":
    main()
