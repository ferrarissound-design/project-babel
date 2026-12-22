"""Freeze positions and moved-word evidence without access to article or scoring keys."""
from functools import partial

from babel.chain.alternative_cut import witness
from babel.chain.lexical_cut import learn_positions
from babel.chain.moved_words import associations, decisions, review
from babel.experiments.boundary_predict import infer
from babel.experiments.moved_data import SEED, cli, load, save


def predict(phase):
    data = load(phase)
    a, b, c = data["parallel"], data["secondary"], data["third"]
    source = witness(a, b, c)
    models = associations(a+b+c, data["fourth"], control_seed=SEED[phase]+1000)
    refine = partial(review, positions=learn_positions(a), source=source, models=models)
    result = infer(data, refine=refine)
    result["lines"].extend([source.positions.lines, len(models[0][1][0])])
    result["associations"] = [len(model[0]) for model in models]
    for row in result["rows"]:
        if "cuts" in row:
            row["decisions"] = decisions(row["cuts"])
    save(phase, "predictions", result)


if __name__ == "__main__":
    cli(predict)
