"""Replay the paired arms for Pages, requiring the original prediction hashes."""
import json

from babel.chain import run
from babel.experiments.contrast_eval import ROOT, digest, inputs


def save(name, data):
    path = ROOT / "docs/data" / f"chain-contrast-{name}.json"
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")


def main():
    metrics = {}
    for phase in ("dev", "final"):
        report = json.loads((ROOT / "results/v51" / f"{phase}.json").read_text())
        _, src, dst = next(inputs(phase == "final"))
        prediction = run(dst, src, contrast=True)
        if digest(prediction) != report["paired"]["v51"]["prediction_hash"]:
            raise ValueError("v5.1 prediction changed")
        save(phase, prediction)
        metrics[phase] = report
    save("metrics", metrics)


if __name__ == "__main__":
    main()
