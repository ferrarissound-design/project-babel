"""Lock raw and selective placements under identical v6.3 classifications."""
from babel.chain.block_moves import inspect_order
from babel.chain.context_audit import learn, recovered_pair
from babel.chain.restoration import placement, restoration, review_edges
from babel.experiments.block_predict import encode
from babel.experiments.chain_data import digest
from babel.experiments.restore_data import cli, load, save


def predict(phase):
    inputs = load(phase)
    model = learn(inputs["parallel"])
    result = {"input": digest(inputs), "reference_lines": len(model[1][0]), "associations": len(model[0]), "rows": []}
    for x, y in inputs["pairs"]:
        base, scores = inspect_order(x, y, model, recovered_pair(x, y, model))
        row = {"v63": encode(base), "edges": encode(base)}
        if base["kind"] == "disorder":
            order, gaps = placement(scores)
            row.update(raw=[12+j for j in order], selective=restoration(order, gaps))
        elif base["kind"] == "block":
            checked = review_edges(base, scores)
            row.update(edges=encode(checked), deltas=checked["edge_deltas"])
        result["rows"].append(row)
    save(phase, "predictions", result)


if __name__ == "__main__":
    cli(predict)
