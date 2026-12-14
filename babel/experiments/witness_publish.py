"""Rebuild both evidence graphs after scoring, enforcing the published hashes."""
import json

from babel.chain import run
from babel.experiments.chain_data import ROOT, digest
from babel.experiments.witness_data import DEV, FINAL, OUTPUT, pairs, trial


def save(name, data):
    path = ROOT / "docs/data" / f"chain-witness-{name}.json"
    path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")


def main():
    metrics = {}
    fit = pairs()
    for phase, books in (("dev", DEV), ("final", FINAL)):
        predictions = json.loads((OUTPUT / f"{phase}-predictions.json").read_text())
        report = json.loads((OUTPUT / f"{phase}-report.json").read_text())
        if digest(predictions) != report["prediction_hash"] or digest(fit) != predictions["pairs"]:
            raise ValueError("prediction or training pairs changed")
        public, src = trial(books)
        state = run(public, src, witnesses=fit)
        if digest(state) != predictions["state_hash"]:
            raise ValueError("graph changed")
        save(phase, state)
        metrics[phase] = report
    save("metrics", metrics)


if __name__ == "__main__":
    main()
