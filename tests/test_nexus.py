"""NEXUS compares fixed BABEL tasks and keeps scheduler time separate."""
import pytest

from nexus.__main__ import NAMES, SHARDS, compare, queue_times, tasks


def records():
    def record(name, seeds, start, elapsed):
        results = [dict(experiment=e, label=label, level=level, config=config, family=family,
                        seed=seed, digest=str(seed), metrics={"x": 1}, ok=True)
                   for e, label, level, config, _, family, seed in tasks(seeds)]
        return dict(name=name, revision="abc", python="3.13", results=results, start_unix=start,
                    elapsed_s=elapsed, peak_rss_mib=10)

    return [record("serial", SHARDS, 0, 40)] + [record(f"seed-{s}", [s], 50 + s, 10) for s in SHARDS]


def test_comparison():
    assert SHARDS == (0, 1, 2, 3)
    summary = compare(records(), dict.fromkeys(NAMES, 2))
    assert summary["matched"] == 36
    assert summary["speedup"] == 40 / 13
    assert summary["four_way_overlap_s"] == 7
    assert summary["parallel_peak_sum_upper_mib"] == 40
    assert summary["workers"][0]["queue_s"] == 2


def test_no_overlap():
    rows = records()
    rows[-1]["start_unix"] = 70
    assert compare(rows, dict.fromkeys(NAMES, 0))["four_way_overlap_s"] == 0


@pytest.mark.parametrize("change", [{"ok": False}, {"digest": "x"}, {"metrics": {}}, {"seed": 200}])
def test_reject_inconsistent_results(change):
    rows = records()
    rows[-1]["results"][0].update(change)
    with pytest.raises(ValueError):
        compare(rows, dict.fromkeys(NAMES, 0))


def test_missing_result():
    rows = records()
    rows[0]["results"].pop()
    with pytest.raises(ValueError):
        compare(rows, dict.fromkeys(NAMES, 0))


def test_waits():
    assert queue_times([dict(name="serial", created_at="2026-01-01T23:59:59Z",
                            started_at="2026-01-02T00:00:02Z")]) == {"serial": 3}
