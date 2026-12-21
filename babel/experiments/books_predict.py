"""Run the unchanged v7.1 predictor without book labels or evaluation keys."""
from babel.experiments.books_data import SEED, cli, load, save
from babel.experiments.preserve_predict import infer


def predict(phase):
    save(phase, "predictions", infer(load(phase), SEED[phase]))


if __name__ == "__main__":
    cli(predict)
