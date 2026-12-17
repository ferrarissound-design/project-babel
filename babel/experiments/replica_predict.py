"""Freeze alternative offsets before comparing them to the isolated scoring key."""
from functools import partial

from babel.chain.confirmation import separate
from babel.chain.lexical_cut import learn_positions
from babel.chain.replicated_cut import compare_cuts
from babel.experiments.boundary_predict import infer
from babel.experiments.replica_data import SEED, cli, load, save


def predict(phase):
    inputs = load(phase)
    rows = separate(inputs["parallel"], inputs["secondary"])
    refine = partial(compare_cuts, first=learn_positions(inputs["parallel"]), second=learn_positions(rows),
                     shuffled=learn_positions(rows, shuffle_seed=SEED[phase]+1000))
    save(phase, "predictions", infer(inputs, refine=refine))


if __name__ == "__main__":
    cli(predict)
