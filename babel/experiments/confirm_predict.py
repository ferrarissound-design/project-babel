"""Four paired predictions, without reading gold, cases or source chapter identities."""
import random

from babel.chain.block_moves import inspect_order
from babel.chain.confirmation import confirm, separate
from babel.chain.context_audit import learn, recovered_pair
from babel.chain.restoration import refine
from babel.experiments.block_predict import encode
from babel.experiments.chain_data import digest
from babel.experiments.confirm_data import SEED, cli, load, save


def shuffled(rows, seed):
    right = [y for _, y in rows]
    random.Random(seed).shuffle(right)
    return [[a, b] for (a, _), b in zip(rows, right, strict=True)]


def predict(phase):
    inputs = load(phase)
    primary = learn(inputs["parallel"])
    rows = separate(inputs["parallel"], inputs["secondary"])
    secondary = learn(rows)
    placebo = learn(shuffled(rows, SEED[phase]+1000))
    models = {"primary": primary, "secondary": secondary, "shuffled": placebo}
    result = {"input": digest(inputs), "overlap": len(inputs["secondary"])-len(rows),
              "models": {k: {"lines": len(m[1][0]), "weights": len(m[0])} for k, m in models.items()}, "rows": []}
    for x, y in inputs["pairs"]:
        base, scores = inspect_order(x, y, primary, recovered_pair(x, y, primary))
        original = refine(base, scores).get("restoration")
        reviewed = confirm(x, y, primary, secondary, base, scores)
        control = confirm(x, y, primary, placebo, base, scores)
        row = {"base": encode(base)}
        if original:
            row["v64"] = original
            row["existing"] = reviewed["restoration"]
        if "restoration" in reviewed:
            row["v65"] = reviewed["restoration"]
        if "confirmation" in reviewed:
            row["review"] = reviewed["confirmation"]
        if "restoration" in control:
            row["shuffled"] = control["restoration"]
        result["rows"].append(row)
    save(phase, "predictions", result)


if __name__ == "__main__":
    cli(predict)
