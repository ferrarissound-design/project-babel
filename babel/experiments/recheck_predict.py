"""Predict all verification conditions before opening the scoring key."""
import copy
import random

from babel.chain.recheck import review
from babel.chain.recurrence import extend
from babel.experiments.chain_data import digest
from babel.experiments.recheck_data import CASES, SEED, cli, load, save


def rotate(matches, rng):
    rows = copy.deepcopy(matches)
    chosen = rng.sample(rows, 15 * len(rows) // 100)
    for row, b in zip(chosen, [r["right"] for r in chosen[1:] + chosen[:1]], strict=True):
        row["right"] = b
    return rows


def predict(phase):
    inputs = load(phase)
    initial = inputs["first-L"], inputs["first-R"]
    fresh = inputs["next-L"], inputs["next-R"]
    rng = random.Random(SEED[phase])
    matches = [{k: m[k] for k in ("left", "right")} for m in extend(*initial)["matches"]]
    locked = {"input": digest(inputs)}
    for case in CASES:
        prior = rotate(matches, rng) if case == "stress" else matches
        extra = fresh
        if case.startswith("shuffle"):
            extra = fresh[0], copy.deepcopy(fresh[1])
            for d in extra[1]["documents"]:
                rng.shuffle(d["sentences"])
        elif case == "missing":
            extra = ({"documents": []},) * 2
        elif case == "replay":
            extra = initial
        entry = locked[case] = {"prior": prior, "extra": digest(extra)}
        for method in ("length", "v56"):
            entry[method] = review(initial, extra, prior, use_repeats=method == "v56")
        print(case, len(entry["v56"]["matches"]), flush=True)
    save(phase, "predictions", locked)
    print(digest(locked))


if __name__ == "__main__":
    cli(predict)
