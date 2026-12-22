"""Lock v7.4 predictions from normalized inputs, without the scoring key."""
from functools import partial

from babel.chain.alternative_cut import witness
from babel.chain.lexical_cut import learn_positions
from babel.chain.local_cut import review
from babel.chain.moved_words import associations
from babel.experiments.boundary_predict import infer
from babel.experiments.local_data import SEED, cli, load, save


def predict(phase):
    data = load(phase)
    a, b, c = data["parallel"], data["secondary"], data["third"]
    sources = {"edges": witness(a, b, c), "shuffle": witness(a, b, c, shuffle_seed=SEED[phase]+1000)}
    real, rotated = associations(a+b+c, data["fourth"], control_seed=SEED[phase]+2000)
    refine = partial(review, positions=learn_positions(a), sources=sources, models={"words": real, "rotate": rotated})
    result = infer(data, refine=refine)
    result["lines"].extend([sources["edges"].positions.lines, len(real[1][0])])
    result["associations"] = [len(real[0]), len(rotated[0])]
    save(phase, "predictions", result)


if __name__ == "__main__":
    cli(predict)
