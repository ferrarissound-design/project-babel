"""Blind predictions and per-candidate evidence for clean decisions only."""
from babel.chain.context_audit import learn, reviewed_pair, search_evidence
from babel.chain.swap_search import apply_search
from babel.experiments.chain_data import digest
from babel.experiments.recovery_data import METHODS, cli, load, save


def predict(phase):
    inputs = load(phase)
    model = learn(inputs["parallel"])
    result = {method: [] for method in METHODS}
    result.update(input=digest(inputs), reference_lines=len(model[1][0]), associations=len(model[0]))
    for x, y in inputs["pairs"]:
        old = reviewed_pair(x, y, model)
        trace = search_evidence(x, y, model) if old["kind"] == "clean" else None
        for method in METHODS:
            item = old
            if trace is not None and method != "v61":
                item = apply_search(old, trace, mutual=method != "gain", surroundings=method == "v62")
            row = [item["kind"], item["position"]]
            if method == "v62" and trace is not None:
                row.append(item["search"])
            result[method].append(row)
    save(phase, "predictions", result)


if __name__ == "__main__":
    cli(predict)
