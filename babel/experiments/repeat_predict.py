"""Lock all conditions, including the length-only comparison, without reading keys."""
import json

from babel.chain.recurrence import extend
from babel.experiments.chain_data import digest
from babel.experiments.repeat_data import CACHE, CASES, cli, save


def predict(phase):
    locked = {}
    for case in CASES:
        inputs = json.loads((CACHE / phase / f"{case}.json").read_text())
        state, length = extend(*inputs, ablation=True)
        locked[case] = {"input": digest(inputs), "state": state, "length_only_additions": length}
        print(case, len(state["matches"]), flush=True)
    save(phase, "predictions", locked)
    print(digest(locked))


if __name__ == "__main__":
    cli(predict)
