"""Join the score key after locking and export numeric evidence only."""
import json

from babel.chain.short_review import continuations, fit
from babel.experiments import repeat_data
from babel.experiments.chain_data import ROOT, digest
from babel.experiments.short_data import CACHE, OUTPUT, SEED, load, read
from babel.experiments.short_score import verdict


def retrospective(inputs, prior):
    """Require the same initial assignments, despite fresh anonymous identifiers."""
    old = json.loads((repeat_data.OUTPUT / "final-predictions.json").read_text())["extract"]["state"]
    mappings, labels = [], []
    originals = json.loads((repeat_data.CACHE / "final/extract.json").read_text())
    for letter, original, edition in zip("LR", originals, repeat_data.EDITIONS, strict=True):
        index = {tuple(d["sentences"]): d["id"] for d in original["documents"]}
        names = {tuple(seq[:12]): key for key, seq in repeat_data.collect(edition, repeat_data.BOOKS, "final").items()}
        docs = inputs["first-" + letter]["documents"]
        mappings.append({d["id"]: index[tuple(d["sentences"])] for d in docs})
        labels.append({d["id"]: names[tuple(d["sentences"])] for d in docs})
    if {(mappings[0][m["left"]], mappings[1][m["right"]]) for m in prior} != {(m["left"], m["right"]) for m in old["matches"]}:
        raise ValueError("different initial assignments")
    return labels


def audit(phase):
    locked, report = read(phase, "predictions"), read(phase, "report")
    key = json.loads((CACHE / phase / "key.json").read_text())
    inputs = load(phase)
    if (digest(locked) != report["predictions"] or digest(key) != report["key"]
            or key["input"] != locked["input"] or digest(inputs) != key["input"]):
        raise ValueError("audit mismatch")
    tails = [continuations(inputs["first-" + s], inputs["next-" + s]) for s in "LR"]
    labels = retrospective(inputs, locked["natural"]["prior"]) if phase == "ja-es" else None
    examples = {}
    for case in ("natural", "stress"):
        if case not in locked:
            continue
        state = locked[case]["v57"]
        before = {r["left"]: r["right"] for r in locked[case]["prior"]}
        after = {r["left"]: r["right"] for r in state["matches"]}
        rows = state["history"]
        if (len(rows) != len(before) or {r["left"]: r["before"] for r in rows} != before
                or {r["left"]: r["after"] for r in rows if r["after"]} != after):
            raise ValueError("invalid history")
        samples = examples[case] = []
        for row in rows:
            a, b = row["left"], row["before"]
            gold = key["gold"][a]
            if b == gold == row["after"]:
                continue
            sample = dict(row, gold=gold)
            n, error, corr = fit(tails[0].get(a, ()), tails[1].get(gold, ()))
            sample["gold_fit"] = {"shared": n, "error": round(error, 6) if error is not None else None,
                                  "correlation": round(corr, 6) if corr is not None else None}
            if labels:
                sample["names"] = [labels[0][a], labels[1][b], labels[1][gold]]
            targets = [b] + ([row["candidate"]["right"]] if "candidate" in row else [])
            sample["profiles"] = [[round(n, 4) for n in seq] for seq in
                                  [tails[0].get(a, ()), *(tails[1].get(k, ()) for k in targets)]]
            samples.append(sample)
        if sum(h["before"] != h["after"] for h in samples) != report[case]["v57"]["changed"]:
            raise ValueError("invalid changes")
    return {"metrics": report, "examples": examples}


def main():
    data = {phase: audit(phase) for phase in SEED}
    summary = verdict({p: study["metrics"] for p, study in data.items()})
    print(summary)
    (OUTPUT / "summary.json").write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n")
    data["summary"] = summary
    (ROOT / "docs/data/short-review.json").write_text(json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
