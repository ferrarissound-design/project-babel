"""Post-hoc cue removal. Freeze v6.6 detection and change only the typography channel."""
from babel.chain.confirmation import separate
from babel.chain.context_audit import features, forms, learn
from babel.chain.cross_language import line_length
from babel.chain.cut import WORD, learn_cues, refine_cuts
from babel.experiments.chain_data import digest
from babel.experiments.cut_data import cli, load, read, save

MASKS = ("lower", "unmarked", "plain")


def mask(line, name):
    from unicodedata import normalize

    line = normalize("NFC", line)
    if name == "lower":
        return line.casefold()
    if name == "unmarked":
        return " ".join(WORD.findall(line))
    if name == "plain":
        return " ".join(forms(line))
    raise ValueError("unknown mask")


def predict(phase):
    inputs, frozen = load(phase), read(phase, "predictions")
    if digest(inputs) != frozen["input"]:
        raise ValueError("input mismatch")
    primary = learn(inputs["parallel"])
    secondary = learn(separate(inputs["parallel"], inputs["secondary"]))
    result = {"input": frozen["input"], "predictions": digest(frozen)}
    for name in MASKS:
        style = learn_cues([[a, mask(b, name)] for a, b in inputs["parallel"]])
        cuts = result[name] = []
        for (x, y), row in zip(inputs["pairs"], frozen["rows"], strict=True):
            if "cuts" not in row:
                cuts.append(None)
                continue
            masked = [mask(line, name) for line in y]
            for a, b in zip(y, masked, strict=True):
                if features(a) != features(b) or line_length(a) != line_length(b):
                    raise ValueError("mask altered lexical or length evidence")
            review = refine_cuts(x, masked, primary, secondary, row["check"], style=style, modes=("style",))
            cuts.append(review["style"]["cut"])
    save(phase, "ablation", result)


if __name__ == "__main__":
    cli(predict)
