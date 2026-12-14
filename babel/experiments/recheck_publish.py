"""Join decisions with their labels only after scoring for the public audit."""
import json

from babel.experiments.chain_data import ROOT, digest
from babel.experiments.recheck_data import CACHE, CASES, OUTPUT


def audit(phase):
    locked = json.loads((OUTPUT / f"{phase}-predictions.json").read_text())
    report = json.loads((OUTPUT / f"{phase}-report.json").read_text())
    key = json.loads((CACHE / phase / "key.json").read_text())
    if digest(locked) != report["predictions"] or digest(key) != report["key"] or key["input"] != locked["input"]:
        raise ValueError("audit mismatch")
    examples = {}
    for name in CASES:
        state = locked[name]["v56"]
        old = {m["left"]: m["right"] for m in locked[name]["prior"]}
        new = {m["left"]: m["right"] for m in state["matches"]}
        rows = state["history"]
        if (len(rows) != len(old) or {h["left"]: h["before"] for h in rows} != old
                or {h["left"]: h["after"] for h in rows if h["after"]} != new):
            raise ValueError("invalid history")
        examples[name] = [{**h, "gold": key["gold"][h["left"]]} for h in rows
                          if h["before"] != h["after"] or h["before"] != key["gold"][h["left"]]]
        if sum(h["before"] != h["after"] for h in rows) != report[name]["v56"]["changed"]:
            raise ValueError("incorrect transition count")
    return {"metrics": report, "examples": examples}


def main():
    data = {phase: audit(phase) for phase in ("dev", "final")}
    (ROOT / "docs/data/recheck.json").write_text(json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
