"""Predict on the public rows only. Keep failed secondary checks for the A-only comparison."""
from babel.chain.block_moves import inspect_order
from babel.chain.boundary import inspect_boundary
from babel.chain.confirmation import confirm, separate
from babel.chain.context_audit import learn, recovered_pair
from babel.experiments.block_predict import encode
from babel.experiments.boundary_data import cli, load, save
from babel.experiments.chain_data import digest


def predict(phase):
    inputs = load(phase)
    primary = learn(inputs["parallel"])
    secondary = learn(separate(inputs["parallel"], inputs["secondary"]))
    result = {"input": digest(inputs), "lines": [len(m[1][0]) for m in (primary, secondary)], "rows": []}
    for x, y in inputs["pairs"]:
        base, scores = inspect_order(x, y, primary, recovered_pair(x, y, primary))
        row = {"base": encode(base)}
        if base["kind"] == "disorder":
            row["order"] = confirm(x, y, primary, secondary, base, scores)["restoration"]["original_positions"]
        check = inspect_boundary(x, y, primary, secondary, base, scores)
        if check:
            row["check"] = check
        result["rows"].append(row)
    save(phase, "predictions", result)


if __name__ == "__main__":
    cli(predict)
