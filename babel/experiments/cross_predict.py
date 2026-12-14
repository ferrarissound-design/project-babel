"""Read only anonymized public inputs and lock every arm before scoring."""
import json
from collections import Counter
from statistics import StatisticsError, correlation

from babel.chain.cross_language import profiles, retrieve
from babel.chain.realign import rank
from babel.experiments.chain_data import digest
from babel.experiments.cross_data import CACHE, CASES, cli, save


def baselines(a, b):
    left, right = profiles(a), profiles(b)
    counts = [Counter(map(len, side.values())) for side in (left, right)]
    unique, pairs = {}, {}
    for i, x in left.items():
        for j, y in right.items():
            if len(x) != len(y):
                continue
            if all(c[len(x)] == 1 for c in counts):
                unique[i] = j
            try:
                pairs[i, j] = (correlation(sorted(x), sorted(y)), len(x))
            except StatisticsError:
                continue
    def first(choices):
        return {k: opts[0][1] for k, opts in rank(choices).items() if len(opts) == 1 or opts[0][0] > opts[1][0]}
    forward = first(pairs)
    reverse = first({(j, i): score for (i, j), score in pairs.items()})
    return {"count": unique, "sorted": {i: j for i, j in forward.items() if reverse.get(j) == i}}


def predict(phase):
    locked = {}
    for case in CASES:
        data = json.loads((CACHE / phase / f"{case}.json").read_text())
        state = retrieve(*data)
        locked[case] = {"input": digest(data), **baselines(*data), "v54": state}
        print(case, len(state["matches"]), flush=True)
    save(phase, "predictions", locked)
    print(digest(locked))


if __name__ == "__main__":
    cli(predict)
