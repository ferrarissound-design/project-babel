"""Lock every condition before a separate evaluation process opens the key."""
from babel.chain.context_audit import inspect_pair, learn, reference_decision
from babel.experiments.chain_data import digest
from babel.experiments.context_data import METHODS, cli, load, save


def predict(phase):
    data = load(phase)
    model = learn(data["parallel"])
    result = {"input": digest(data), "reference_lines": len(model[1][0]), "associations": len(model[0])}
    for method in METHODS:
        rows = result[method] = []
        for x, y in data["pairs"]:
            if method == "v59":
                item = reference_decision(x, y)
            else:
                item = inspect_pair(x, y, model, ordered=method != "unordered", local=method == "local")
            row = [item["kind"], item["position"]]
            if method == "v60" and "context" in item:
                row.append(item["context"])
            rows.append(row)
        print(phase, method, len(rows), flush=True)
    save(phase, "predictions", result)


if __name__ == "__main__":
    cli(predict)
