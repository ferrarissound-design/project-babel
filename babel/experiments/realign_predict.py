"""Predict only from collections with no alignment keys."""
import json

from babel.chain.realign import realign
from babel.experiments.chain_data import digest
from babel.experiments.realign_data import CACHE, CASES, cli, save


def predict(phase):
    predictions = {}
    for case in CASES:
        data = json.loads((CACHE / phase / f"{case}.json").read_text())
        predictions[case] = {"input": digest(data), "prediction": realign(*data)}
    save(phase, "predictions", predictions)
    print(phase, digest(predictions))


if __name__ == "__main__":
    cli(predict)
