"""Lock the deployed cut and each counterfactual hold before opening the keys."""
from babel.chain.preserve_cut import THRESHOLDS, review_observed, suspend
from babel.experiments.alternative_predict import infer_with_witnesses
from babel.experiments.preserve_data import SEED, cli, load, save


def decisions(cuts):
    old = cuts["pair"]["cut"]
    result = {"pair": old}
    for mode in THRESHOLDS:
        for prefix, trace in (("", "witness"), ("shuffle_", "shuffled")):
            result[prefix+mode] = None if suspend(cuts[trace], mode) else old
    return result


def infer(inputs, seed):
    result = infer_with_witnesses(inputs, seed, review_observed)
    for row in result["rows"]:
        if "cuts" in row:
            row["decisions"] = decisions(row["cuts"])
    return result


def predict(phase):
    save(phase, "predictions", infer(load(phase), SEED[phase]))


if __name__ == "__main__":
    cli(predict)
