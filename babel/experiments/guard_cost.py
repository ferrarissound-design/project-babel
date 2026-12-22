"""Compare one guard with the same timed v6.8/v7.4 baselines on Linux."""
import argparse

from babel.chain.guard_cut import MODES, build
from babel.experiments.guard_data import SEED, load, read
from babel.experiments.guard_predict import references
from babel.experiments.local_cost import measure


def run(phase, mode):
    def factory(inputs):
        return build(*references(inputs), modes=(mode,))
    measure(phase, mode, load_inputs=load, read_result=read, factory=factory if mode in MODES else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=SEED)
    parser.add_argument("mode", choices=("pair", "combined", *MODES))
    args = parser.parse_args()
    run(args.phase, args.mode)
