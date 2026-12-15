"""Compute the v6.2 baseline once, then compare restricted and unrestricted reviews."""
from babel.chain.block_moves import decide, evidence, guarded
from babel.chain.context_audit import learn, recovered_pair
from babel.experiments.block_data import METHODS, cli, load, save
from babel.experiments.chain_data import digest


def encode(item):
    pos = item["position"]
    if item["kind"] == "block":
        pos = [pos, item["size"], item["left_shift"]]
    return [item["kind"], pos]


def predict(phase):
    inputs = load(phase)
    model = learn(inputs["parallel"])
    result = {m: [] for m in METHODS}
    result.update(input=digest(inputs), reference_lines=len(model[1][0]), associations=len(model[0]))
    for x, y in inputs["pairs"]:
        old = recovered_pair(x, y, model)
        trace = evidence(x, y, model, old)
        result["v62"].append(encode(old))
        result["restricted"].append(encode(decide(old, trace, unrestricted=False)))
        item = decide(old, trace)
        result["v63"].append(encode(item))
        item = guarded(x, y, model, old, item)
        row = encode(item)
        if trace:
            row.append(item["order_check"])
        result["guarded"].append(row)
    save(phase, "predictions", result)


if __name__ == "__main__":
    cli(predict)
