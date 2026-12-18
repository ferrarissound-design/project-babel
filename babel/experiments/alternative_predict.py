"""Freeze both proposals and third-source comparisons without access to scoring keys."""
from functools import partial

from babel.chain.alternative_cut import THRESHOLDS, alternatives, shortlist, witness
from babel.chain.lexical_cut import learn_positions
from babel.experiments.alternative_data import SEED, cli, load, save
from babel.experiments.boundary_predict import infer


def choices(cuts):
    old, new = cuts["pair"]["cut"], cuts["joint"]["cut"]
    result = {"pair": [old], "all": [old] if old == new else [old, new]}
    for mode, threshold in THRESHOLDS.items():
        result[mode] = shortlist(old, new, cuts["witness"], threshold)
        result["shuffle_"+mode] = shortlist(old, new, cuts["shuffled"], threshold)
    return result


def infer_with_witnesses(inputs, seed, review):
    rows = inputs["parallel"], inputs["secondary"], inputs["third"]
    source = witness(*rows)
    control = witness(*rows, shuffle_seed=seed+1000)
    refine = partial(review, positions=learn_positions(rows[0]), source=source, control=control)
    result = infer(inputs, refine=refine)
    result["lines"].append(source.positions.lines)
    return result


def predict(phase):
    result = infer_with_witnesses(load(phase), SEED[phase], alternatives)
    for row in result["rows"]:
        if "cuts" in row:
            row["choices"] = choices(row["cuts"])
    save(phase, "predictions", result)


if __name__ == "__main__":
    cli(predict)
