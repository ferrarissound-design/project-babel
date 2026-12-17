from copy import deepcopy

from babel.chain.lexical_cut import learn_positions
from babel.chain.replicated_cut import compare_cuts, contrast, decide
from babel.experiments.cut_score import metrics


def test_limit_and_two_independent_conditions():
    trace = {"distance": 2, "edge_delta": .005, "lexical_delta": -.010}
    assert decide(10, 12, trace, 2)["cut"] == 12
    assert decide(10, 12, trace, 1)["reasons"] == ["distance"]
    conflict = dict(trace, edge_delta=.004999, lexical_delta=-.010001)
    assert decide(10, 12, conflict, None)["reasons"] == ["weak_replication", "lexical_conflict"]
    assert decide(10, 12, conflict, 2, verify=False)["cut"] == 12
    assert decide(10, 12, conflict, 1, verify=False)["cut"] == 10
    assert decide(10, 10, dict(trace, distance=0), 1)["reasons"] == ["unchanged"]


def test_rejected_candidate_does_not_supply_lexical_support():
    model = learn_positions([["one", "start new end"], ["two", "start old end"]])
    words = ("other", "end", "start", "new")
    check = {"second_gain": .015}
    old = {"cut": 1, "candidate": 3, "second_gain": -.01}
    new = {"cut": 2, "candidate": 2, "second_gain": .008}
    before = deepcopy((words, check, old, new))
    trace = contrast(words, check, old, new, model)
    assert trace["edge_delta"] > .005 and trace["lexical_delta"] == -.007
    assert contrast(words, check, new, old, model)["lexical_delta"] == .007
    assert (words, check, old, new) == before
    for unsupported in (None, {"supported": False}):
        assert compare_cuts(None, None, None, None, unsupported, first=None, second=None) == {}


def test_scoring_uses_deployed_offset_and_counts_far_errors():
    row = {"check": {"supported": True, "position": 13, "observed": 3, "cut": 7},
           "cuts": {"pair": {"cut": 8, "candidate": 8}, "open": {"cut": 13, "candidate": 13}}}
    events = [("early", [13, 8], row), ("early", [13, 13], row), ("late", [13, 8], row)]
    result = metrics(events, "open", baseline="pair", track_far=True)
    assert result["won"] == result["lost"] == result["far"] == result["near"] == 1
    assert result["answered"] == 3 and result["correct"] == 2
