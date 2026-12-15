"""Join frozen withdrawal histories with answers only after scoring."""
import json

from babel.experiments import short_data
from babel.experiments.chain_data import ROOT, digest
from babel.experiments.withdraw_data import CACHE, CASES, OUTPUT, SEED, load, read
from babel.experiments.withdraw_score import verdict


def audit(phase):
    locked, report = read(phase, "predictions"), read(phase, "report")
    key = json.loads((CACHE / phase / "key.json").read_text())
    if (digest(locked) != report["predictions"] or digest(key) != report["key"]
            or key["input"] != locked["input"] or digest(load(phase)) != key["input"]):
        raise ValueError("audit mismatch")
    if phase == "ja-es":
        old = short_data.read(phase, "predictions")
        if old["input"] != locked["input"] or old["natural"]["v57"]["matches"] != locked["full"]["v57"]:
            raise ValueError("changed retrospective")
    cases = {}
    for case in CASES if phase != "ja-es" else ("full",):
        entry = locked[case]
        right = set(entry["ids"][1])
        original = {m["left"]: m["right"] for m in entry["v57"]}
        retained = {m["left"] for m in entry["v58"]}
        mean = {m["left"] for m in entry["mean"]}
        inspected = {r["left"]: r for r in entry["audits"]}
        removed = {a for a, r in inspected.items() if r["after"] is None}
        if removed != original.keys() - retained or len(removed) != report[case]["v58"]["changed"]:
            raise ValueError("invalid withdrawals")
        samples, comparison = [], []
        for a, b in sorted(original.items()):
            gold = key["gold"][a] if key["gold"][a] in right else None
            row = inspected.get(a)
            if row and (row["before"] != b or row["after"] not in (b, None)):
                raise ValueError("history mismatch")
            sample = {"left": a, "before": b, "gold": gold, "withdrawn": a in removed, "mean": a not in mean}
            if row:
                sample.update(audit=row["audit"], repeat=row["old"]["repeat"])
            if a in removed or b != gold:
                samples.append(sample)
            elif a not in mean:
                comparison.append(sample)
        samples.sort(key=lambda s: not s["withdrawn"])
        cases[case] = {"samples": samples + comparison[:2], "eligible": entry["withdrawal_ready"],
                       "reciprocal": entry["reciprocal_count"]}
    return {"metrics": report, "cases": cases}


def main():
    data = {phase: audit(phase) for phase in SEED}
    summary = verdict({phase: study["metrics"] for phase, study in data.items()})
    print(summary)
    (OUTPUT / "summary.json").write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n")
    data["summary"] = summary
    (ROOT / "docs/data/withdrawal.json").write_text(json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
