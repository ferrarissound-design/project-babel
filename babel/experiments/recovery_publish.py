"""Publish the full search space of each revisited verdict without source text."""
import json

from babel.chain.context_audit import learn, usable_rows
from babel.chain.swap_search import rank_swaps
from babel.experiments.chain_data import ROOT
from babel.experiments.recovery_data import CACHE, CASES, OUTPUT, SEED, load, read
from babel.experiments.recovery_score import evaluate, verdict


def accidental_swaps(pairs, gold):
    """Post-score check only. A random shuffle can occasionally leave a single swap."""
    originals = {}
    for (x, y), (case, _, _) in zip(pairs, gold, strict=True):
        if case == "clean":
            originals.setdefault(tuple(x), []).append(y)
    result = []
    for i, ((x, y), (case, _, _)) in enumerate(zip(pairs, gold, strict=True)):
        if case != "random":
            continue
        matches = originals[tuple(x)]
        if len(matches) != 1:
            continue
        original = matches[0]
        for j in range(12, 17):
            if original[j] != original[j+1] and y[12:] == original[12:j] + [original[j+1], original[j]] + original[j+2:]:
                result.append({"index": i, "position": j})
                break
    return result


def audit(phase):
    locked, report = read(phase, "predictions"), read(phase, "report")
    key = json.loads((CACHE / phase / "key.json").read_text())
    if evaluate(phase, locked, key) != report:
        raise ValueError("study inputs, predictions or scores changed")
    inputs = load(phase)
    model = learn(inputs["parallel"])
    groups = {case: [] for case in CASES}
    for i, (case, pos, near) in enumerate(key["gold"]):
        if locked["v61"][i][0] != "clean":
            continue
        label, _, trace = locked["v62"][i]
        item = {"index": i, "actual": pos, "near": near, "adopted": label == "swap", **trace}
        if "position" in trace:
            usable, score = usable_rows(*inputs["pairs"][i], model)
            tail = range(12, 18)
            matrix = [[score(a, b) for b in tail] for a in tail]
            if not set(tail).issubset(usable) or not rank_swaps(matrix).items() <= trace.items():
                raise ValueError("reconstructed matrix disagrees with locked search")
            item["matrix"] = [[round(1000 * value) for value in row] for row in matrix]
        groups[case].append(item)
    for rows in groups.values():
        rows.sort(key=lambda row: (not row["adopted"], -row.get("gain", 0), row["index"]))
    return {"metrics": report, "examples": groups, "reference": locked["reference_lines"],
            "associations": locked["associations"], "accidental": accidental_swaps(inputs["pairs"], key["gold"])}


def main():
    studies = {p: audit(p) for p in SEED}
    summary = verdict({p: study["metrics"] for p, study in studies.items()})
    print(summary)
    (OUTPUT / "summary.json").write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n")
    data = {"summary": summary, "studies": studies}
    (ROOT / "docs/data/recovery.json").write_text(json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
