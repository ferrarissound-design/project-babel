import pytest

from babel.experiments.decode_paired import outcomes


def test_labels_follow_guesses_even_when_abstaining():
    guess = [1, 2, 3]
    rows = [dict(doc="d", sent=i, source_full=i != 0, best=guess if i != 1 else None,
                 selected=guess if i >= 3 else None, confidence=i / 10) for i in range(5)]
    curve = [(0.2, 0, None), (0.3, 1, None), (0.4, 0, None)]
    counts = dict(correct=1, wrong=1, abstain=2)
    assert outcomes(rows, curve, counts) == {
        ("d", 1): "abstain", ("d", 2): "abstain", ("d", 3): "correct", ("d", 4): "wrong",
    }
    with pytest.raises(ValueError, match="misaligned"):
        outcomes(rows, curve[1:], counts)
    with pytest.raises(ValueError, match="disagree"):
        outcomes(rows, curve, dict(counts, wrong=2))
    with pytest.raises(ValueError, match="Duplicate"):
        outcomes(rows + [rows[1]], curve, counts)
