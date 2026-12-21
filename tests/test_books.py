import pytest

from babel.experiments.books_data import windows
from babel.experiments.books_score import by_work, sign_test
from babel.experiments.boundary_data import CASES


def test_disjoint_windows_keep_gaps_and_enforce_cap():
    rows = [[str(i), "a b c d e f"] for i in range(18*64+9)]
    rows[4][0] = ""
    rows[19][1] = "a "*81
    valid = list(windows(rows))
    assert len(valid) == 60
    assert valid[0][0][0] == "36" and valid[-1][0][-1] == str(18*62-1)


def test_sign_test_uses_one_vote_per_work_and_drops_ties():
    def book(a, b):
        return {"both": a, "shuffle_both": b}

    assert sign_test([book(6, 6)], "both")["p"] == 1
    assert sign_test([book(0, 42), book(0, 1), book(1, 0), book(2, 2)], "both") == {
        "p": .5, "wins": 2, "losses": 1, "ties": 1}
    assert sign_test([book(0, 1)]*6, "both")["p"] == 1/64


def test_interval_counted_once_per_condition():
    key = {"works": ["title"], "indices": [0]*len(CASES), "gold": [(c, None, False) for c in CASES]}
    locked = {"rows": [{"decisions": {"pair": 3, "both": None}}]*len(CASES)}
    record = by_work(locked, key)["title"]
    assert record["n"] == record["pair"] == 1 and record["both"] == 0
    key["gold"][0] = key["gold"][1]
    with pytest.raises(ValueError, match="repeated"):
        by_work(locked, key)
