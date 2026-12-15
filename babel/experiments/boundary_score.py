"""Score boundary pair and direction separately from an exact token offset."""
import json

from babel.chain.boundary import direction
from babel.experiments.boundary_data import CACHE, CASES, CONTROLS, FINAL, SHIFTS, cli, load, read, save
from babel.experiments.chain_data import digest

METHODS = ("v65", "primary", "both", "moves")


def accepted(row, method):
    check = row.get("check")
    if method == "moves":
        return row["base"][0] in ("swap", "block", "disorder") and accepted(row, "both")
    return bool(check and (method == "primary" or (method == "both" and check["supported"])))


def correct(case, pos, check):
    return case in SHIFTS and check["position"] == pos[0] and direction(check) == (1 if case == "early" else -1)


def metrics(events, case, method):
    result = dict.fromkeys(("n", "answered", "correct", "exact", "near", "moves", "cancelled", "saved",
                            "original_correct", "lost"), 0)
    for pos, row in events:
        result["n"] += 1
        moving = row["base"][0] in ("swap", "block", "disorder")
        hit = (case == "swap" and row["base"] == ["swap", pos]) or (case == "disorder" and row.get("order") == pos)
        result["moves"] += moving
        result["original_correct"] += hit
        if not accepted(row, method):
            continue
        result["answered"] += 1
        result["lost"] += hit
        result["cancelled"] += moving
        check = row["check"]
        if correct(case, pos, check):
            result["correct"] += 1
            result["saved"] += moving
            result["exact"] += check["cut"] == pos[1]
            result["near"] += abs(check["cut"]-pos[1]) <= 2
    result["wrong"] = result["answered"] - result["correct"]
    result["held"] = result["n"] - result["answered"]
    return result


def evaluate(locked, key, inputs):
    if locked["input"] != key["input"] or digest(inputs) != key["input"]:
        raise ValueError("input mismatch")
    if len(locked["rows"]) != len(inputs["pairs"]):
        raise ValueError("incomplete predictions")
    records = list(zip(key["gold"], locked["rows"], strict=True))
    report = {"predictions": digest(locked), "key": digest(key)}
    for case in CASES:
        events = [(pos, row) for (c, pos, _), row in records if c == case]
        if not events or len(events)*len(CASES) != len(records):
            raise ValueError("incomplete condition")
        report[case] = {m: metrics(events, case, m) for m in METHODS}
    return report


def verdict(reports):
    def combine(cases, method):
        return {k: sum(reports[p][c][method][k] for p in FINAL for c in cases)
                for k in reports[FINAL[0]][cases[0]][method]}

    shifts = {m: combine(SHIFTS, m) for m in METHODS}
    controls = {m: combine(CONTROLS, m) for m in METHODS}
    s, c = shifts["both"], controls["both"]
    checks = {
        "coverage": 4*s["correct"] >= s["n"] > 0,
        "precision": 100*s["correct"] >= 95*s["answered"] > 0,
        "directions": all(reports[p][k]["both"]["correct"] > 0 for k in SHIFTS for p in FINAL),
        "loss": 100*c["lost"] <= c["original_correct"],
        "saved": s["saved"] > 0,
        "comparison": s["wrong"]+c["answered"] <= shifts["primary"]["wrong"]+controls["primary"]["answered"],
    }
    for case in CONTROLS:
        m = combine([case], "both")
        checks[case] = 100*m["answered"] <= m["n"]
    restricted = {
        "both_pairs": all(sum(reports[p][k]["moves"]["saved"] for k in SHIFTS) > 0 for p in FINAL),
        "saved": shifts["moves"]["saved"] >= 5,
        "errors": shifts["moves"]["wrong"] == 0,
        "controls": controls["moves"]["answered"] == 0,
    }
    return {"shifts": shifts, "controls": controls, "checks": checks, "passed": all(checks.values()),
            "restricted": {"checks": restricted, "passed": all(restricted.values())}}


def score(phase):
    key = json.loads((CACHE / phase / "key.json").read_text())
    report = evaluate(read(phase, "predictions"), key, load(phase))
    for c in CASES:
        print(phase, c, report[c]["primary"]["answered"], report[c]["both"])
    save(phase, "report", report)


if __name__ == "__main__":
    cli(score)
