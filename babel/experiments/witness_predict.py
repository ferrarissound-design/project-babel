"""Freeze spelling proposals and unmodified lexical predictions before scoring."""
import argparse
import json

from babel.chain import run
from babel.chain.witness import annotate
from babel.experiments.chain_data import digest
from babel.experiments.witness_data import DEV, FINAL, OUTPUT, pairs, trial


def save(phase, name, data):
    OUTPUT.mkdir(exist_ok=True, parents=True)
    path = OUTPUT / f"{phase}-{name}.json"
    raw = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    if phase == "final" and path.exists() and path.read_text() != raw:
        raise ValueError(f"changed {name} for final")
    path.write_text(raw)


def predict(phase):
    public, src = trial(FINAL if phase == "final" else DEV)
    fit, wrong = pairs(), pairs(True)
    state = run(public, src, witnesses=fit)
    control = annotate(public, wrong)
    locked = {"input": digest([public, src]), "pairs": digest(fit), "shift": digest(wrong),
              "state_hash": digest(state), "dictionary": state["dictionary"],
              "spelling": state["spelling"], "control": control}
    save(phase, "predictions", locked)
    print(phase, digest(locked), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["dev", "final"])
    predict(parser.parse_args().phase)
