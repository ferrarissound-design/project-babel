"""Predict on article rows only and lock the decision traces before evaluation."""
from babel.chain.guard_cut import CONTROLS, MODES, build
from babel.experiments.boundary_predict import infer
from babel.experiments.guard_data import SEED, cli, load, save


def references(data):
    return tuple(data[name] for name in ("parallel", "secondary", "third", "fourth", "fifth"))


def predict(phase):
    data = load(phase)
    refine = build(*references(data), modes=MODES+CONTROLS, control_seed=SEED[phase]+3000)
    result = infer(data, refine=refine)
    config = refine.keywords
    models = [config["fourth"], *config["fifth"]]
    result["lines"].extend([config["source"].positions.lines, *(len(m[1][0]) for m in models[:2])])
    result["associations"] = [len(m[0]) for m in models]
    save(phase, "predictions", result)


if __name__ == "__main__":
    cli(predict)
