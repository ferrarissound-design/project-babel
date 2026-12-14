"""Check the locked study, including one-use-only constraints, without networking."""
import json

import pytest

from babel.experiments.chain_data import BOOKS, ROOT, digest
from babel.experiments.contrast_eval import BOOKS as CONTRAST
from babel.experiments.realign_data import CASES, FINAL, OUTPUT
from babel.experiments.witness_data import DEV, FIT
from babel.experiments.witness_data import FINAL as WITNESS


def test_alignment_trial_has_new_books():
    assert not set(FINAL).intersection(FIT + DEV + WITNESS + BOOKS + CONTRAST)


@pytest.mark.parametrize("phase", ["dev", "final"])
def test_alignment_publication(phase):
    report = json.loads((OUTPUT / f"{phase}-report.json").read_text())
    locked = json.loads((OUTPUT / f"{phase}-predictions.json").read_text())
    assert report["predictions"] == digest(locked)
    assert report == json.loads((ROOT / "docs/data/realign.json").read_text())[phase]
    for case in CASES:
        result = locked[case]["prediction"]
        scores = report[case]["v53"]
        assert len(result["matches"]) == scores["docs"]["correct"] + scores["docs"]["wrong"]
        assert sum(len(r["links"]) for r in result["matches"]) == scores["lines"]["correct"] + scores["lines"]["wrong"]
        for side in ("left", "right"):
            ids = [r[side] for r in result["matches"]] + result["held_" + side]
            assert len(ids) == len(set(ids))
            for record in result["matches"]:
                indices = [i for e in record["links"] for i in e[side]] + record["held_" + side]
                assert sorted(indices) == list(range(len(indices)))
