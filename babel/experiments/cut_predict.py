"""Run all fixed comparisons from the same v6.6 candidates."""
from functools import partial

from babel.chain.cut import learn_cues, refine_cuts
from babel.experiments.boundary_predict import infer
from babel.experiments.cut_data import cli, load, save


def predict(phase):
    inputs = load(phase)
    refine = partial(refine_cuts, style=learn_cues(inputs["parallel"]))
    save(phase, "predictions", infer(inputs, refine=refine))


if __name__ == "__main__":
    cli(predict)
