"""Export evaluation summaries and hypothesis records without raw text or answer keys."""
import json

from babel.experiments.chain_controls import update
from babel.experiments.chain_data import CACHE, RESULTS, ROOT, digest


def main():
    output = ROOT / "docs/data"
    def save(name, data):
        (output / f"chain-{name}.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    for name, data in zip(("before", "after"), update(), strict=True):
        save(name, data)
    metrics = {}
    for phase in ("dev", "final"):
        report = json.loads((RESULTS / f"{phase}.json").read_text())
        prediction = json.loads((CACHE / phase / "latin.json").read_text())["v5"]["prediction"]
        assert digest(prediction) == report["results"]["latin"]["v5"]["hash"]
        save(phase, prediction)
        if phase == "final":
            for scenario in ("wrong", "none", "artificial", "unspaced"):
                study = json.loads((CACHE / phase / (scenario + ".json")).read_text())["v5"]["prediction"]
                assert digest(study) == report["results"][scenario]["v5"]["hash"]
                save(scenario, study)
        metrics[phase] = report["results"]
    save("metrics", metrics)


if __name__ == "__main__":
    main()
