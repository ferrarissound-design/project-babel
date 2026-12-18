from copy import deepcopy

from babel.chain.alternative_cut import witness
from babel.chain.preserve_cut import compare_observed, review_observed, suspend
from babel.experiments.preserve_predict import decisions


def test_only_the_observed_position_can_block_a_repair():
    def gap(d):
        return {"status": "compared", "delta": d}

    trace = {"pair": gap(.080), "joint": gap(.049999)}
    cuts = {"pair": {"cut": 12, "candidate": 15}, "joint": {"cut": 13},
            "witness": trace, "shuffled": {"pair": gap(.050), "joint": gap(.050)}}
    prior = deepcopy(cuts)
    assert decisions(cuts) == {"pair": 12, "first": None, "both": 12, "shuffle_first": 12, "shuffle_both": None}
    assert cuts == prior
    assert not suspend({"pair": gap(.079999)}, "first")
    assert suspend({"pair": gap(.050)}, "both")
    for status in ("same", "overlap", "empty"):
        assert not suspend({"pair": {"status": status}}, "first")
        assert not suspend({"pair": gap(.2), "joint": {"status": status}}, "both")


def test_compare_observed_once_and_reject_reconstructed_copies():
    left, right = ["left", "right"], ["a b", "c d e"]
    check = {"observed": 2, "position": 0}
    source = witness([], [], [["one", "x b"], ["two", "c z"]])
    trace = compare_observed(left, right, check, 3, 3, source)
    assert set(trace) == {"pair"} and trace["pair"]["delta"] > 0
    assert trace["pair"]["other"]["start_count"] == 1
    copied = witness([], [], [["one", "a b c d"]])
    trace = compare_observed(left, right, check, 3, 4, copied)
    assert trace["pair"]["status"] == "compared" and trace["joint"]["status"] == "overlap"
    assert not suspend(trace, "both")
    assert review_observed(None, None, None, None, None, positions=None, source=None) == {}
