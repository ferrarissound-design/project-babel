"""Keep the translation models fixed while shuffling only the positional counts."""
from functools import partial

from babel.chain.cut import learn_cues, refine_cuts
from babel.chain.lexical_cut import MODES, learn_positions
from babel.experiments.boundary_predict import infer
from babel.experiments.lexical_data import SEED, cli, load, save


def predict(phase):
    inputs = load(phase)
    rows = inputs["parallel"]
    model = learn_positions(rows)
    models = dict.fromkeys(MODES, model)
    models["shuffled"] = learn_positions(rows, shuffle_seed=SEED[phase]+1000)
    refine = partial(refine_cuts, style=learn_cues(rows), modes=("style", *models), lexical_models=models)
    result = infer(inputs, refine=refine)
    for row in result["rows"]:
        if "cuts" in row and row["cuts"]["style"]["cut"] != row["check"]["cut"]:
            raise ValueError("unexpected typography signal after masking")
    save(phase, "predictions", result)


if __name__ == "__main__":
    cli(predict)
