"""Predict once per pair. Both ablations see exactly the same v6.0 proposal."""
from babel.chain.context_audit import inspect_pair, learn, reconsider, swap_evidence
from babel.experiments.chain_data import digest
from babel.experiments.conflict_data import METHODS, cli, load, save


def predict(phase):
    inputs = load(phase)
    model = learn(inputs["parallel"])
    result = {method: [] for method in METHODS}
    result.update(input=digest(inputs), reference_lines=len(model[1][0]), associations=len(model[0]))
    for x, y in inputs["pairs"]:
        old = inspect_pair(x, y, model)
        evidence = swap_evidence(x, y, model, old["position"]) if old["kind"] == "swap" else None
        for method in METHODS:
            item = old
            if evidence and method != "v60":
                item = reconsider(old, evidence, check_local=method != "surroundings_only", check_surroundings=method != "local_only")
            row = [item["kind"], item["position"]]
            if method == "v61" and evidence:
                row.append(item["review"])
            result[method].append(row)
    save(phase, "predictions", result)


if __name__ == "__main__":
    cli(predict)
