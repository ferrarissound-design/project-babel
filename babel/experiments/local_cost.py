"""Linux per-process CPU and peak RSS, excluding scoring and shuffled controls."""
import argparse
import resource
from functools import partial

from babel.chain.alternative_cut import witness
from babel.chain.cut import refine_cuts
from babel.chain.lexical_cut import learn_positions
from babel.chain.local_cut import MODES, review
from babel.chain.moved_words import associations
from babel.experiments.boundary_predict import infer
from babel.experiments.local_data import SEED, load, read


def baseline(inputs, mode):
    a, b, c = inputs["parallel"], inputs["secondary"], inputs["third"]
    positions = learn_positions(a)
    if mode == "pair":
        refine = partial(refine_cuts, style={}, modes=("pair",), lexical_models={"pair": positions})
    else:
        sources = {"edges": witness(a, b, c)}
        models = {"words": associations(a+b+c, inputs["fourth"])[0]} if mode == "combined" else {}
        refine = partial(review, positions=positions, sources=sources, models=models, modes=(mode,))
    return refine


def measure(phase, mode, *, load_inputs=load, read_result=read, factory=None):
    inputs = load_inputs(phase)
    refine = factory(inputs) if factory else baseline(inputs, mode)
    out = infer(inputs, refine=refine)
    cost = resource.getrusage(resource.RUSAGE_SELF)
    for row, frozen in zip(out["rows"], read_result(phase, "predictions")["rows"], strict=True):
        actual, expected = row.pop("cuts", {}), frozen.pop("cuts", {})
        if row != frozen or any(actual.get(m) != expected.get(m) for m in ("pair", mode)):
            raise ValueError("timed and locked runs disagree")
    print(phase, mode, round(cost.ru_utime+cost.ru_stime, 2), "CPU seconds", round(cost.ru_maxrss/1024, 1), "MiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=SEED)
    parser.add_argument("mode", choices=("pair", *MODES))
    args = parser.parse_args()
    measure(args.phase, args.mode)
