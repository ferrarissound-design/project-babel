"""Replicate the v7.1 gates and compare real versus shuffled evidence once per work."""
import json
from collections import Counter
from math import comb

from babel.chain.preserve_cut import THRESHOLDS
from babel.experiments import preserve_score
from babel.experiments.books_data import CACHE, EXCLUDED, FINAL, cli, load, read, save
from babel.experiments.boundary_data import CASES


def by_work(locked, key):
    titles = key["works"]
    records = {name: dict.fromkeys(("n", *preserve_score.METHODS), 0) for name in sorted(set(titles))}
    seen = set()
    for i, (case, _, _), row in zip(key["indices"], key["gold"], locked["rows"], strict=True):
        if not 0 <= i < len(titles) or (i, case) in seen or case not in CASES:
            raise ValueError("invalid or repeated interval")
        seen.add((i, case))
        if case == "clean":
            stats = records[titles[i]]
            stats["n"] += 1
            for mode, position in row.get("decisions", {}).items():
                stats[mode] += position is not None
    if len(seen) != len(titles)*len(CASES) or any(v > 60 for v in Counter(titles).values()):
        raise ValueError("invalid number of intervals")
    return records


def evaluate(locked, key, inputs):
    report = preserve_score.evaluate(locked, key, inputs)
    if "works" in key:
        report["works"] = by_work(locked, key)
    return report


def sign_test(records, mode):
    """One-sided exact binomial tail on discordant books only."""
    differences = [r["shuffle_"+mode]-r[mode] for r in records]
    wins = sum(d > 0 for d in differences)
    losses = sum(d < 0 for d in differences)
    n = wins + losses
    p = sum(comb(n, i) for i in range(wins, n+1))/2**n
    return {"wins": wins, "losses": losses, "ties": len(differences)-n, "p": p}


def verdict(reports):
    result = preserve_score.verdict(reports, FINAL)
    seen = set(EXCLUDED)
    records = []
    for phase in FINAL:
        report = reports[phase]
        works = report["works"]
        if not works or seen.intersection(works):
            raise ValueError("reference or test work reused")
        seen.update(works)
        for mode in preserve_score.METHODS:
            if sum(r[mode] for r in works.values()) != report["clean"][mode]["answered"]:
                raise ValueError("work counts disagree")
        records.extend(works.values())
    result["sign"] = {}
    for mode in THRESHOLDS:
        improved = sum(reports[p]["clean"][mode]["suspended"] > 0 for p in FINAL)
        test = sign_test(records, mode)
        result["sign"][mode] = {**test, "improved_pairs": improved}
        result["tests"][mode].update(languages=improved >= 3, works=test["p"] <= .025)
    result["selected"] = preserve_score.select(result["tests"], result["totals"], result["controls"]["clean"])
    return result


def score(phase):
    key = json.loads((CACHE / phase / "key.json").read_text())
    if ("works" in key) != (phase in FINAL):
        raise ValueError("unexpected panel")
    report = evaluate(read(phase, "predictions"), key, load(phase))
    save(phase, "report", report)
    print(phase, {m: (s["answered"], s["exact"], report["clean"][m]["answered"])
                  for m, s in preserve_score.totals({phase: report}).items()})


if __name__ == "__main__":
    cli(score)
