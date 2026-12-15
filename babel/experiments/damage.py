"""Reproduce the fixed line audit. Prediction consumes only anonymous numeric pairs."""
import argparse
import json
import urllib.request

from babel.chain.cross_language import line_length
from babel.chain.damage import diagnose
from babel.experiments.chain_data import ROOT
from babel.experiments.cross_data import PIN

OUTPUT = ROOT / "results/v59"
EDITS = ("missing", "split", "join", "swap")
CASES = ("clean", *EDITS, "wrong", "random")
SOURCES = {
    "dev": (("DutSVV", "Swe1917"), 2, 1601, ("Genesis",)),
    "final": (("Norsk", "Esperanto"), 1602, 6001, ("Exodus", "Leviticus", "Numbers", "Deuteronomy")),
}


def rebuild(phase):
    """Read physical rows, counting letters only. Commas inside text stay in field four."""
    names, start, end, books = SOURCES[phase]
    sides = []
    for name in names:
        with urllib.request.urlopen(PIN.replace("/json/", "/csv/") + name + ".csv", timeout=90) as source:
            rows = source.read().decode("utf-8").split("\n")[start-1:end]
        chapters = {}
        for row in rows:
            if not row.strip():
                continue
            book, chapter, verse, text = row.split(",", 3)
            if book in books and 1 <= int(verse) <= 18:
                counts = chapters.setdefault((book, chapter), [0] * 18)
                i = int(verse) - 1
                counts[i] = -1 if counts[i] else line_length(text)
        sides.append(chapters)
    a, b = sides
    return [[a[k], b[k]] for k in a if k in b and min(a[k] + b[k]) > 0]


def materialize(pairs, phase):
    """Return test inputs and separate scoring records in the same deterministic order."""
    seed = 590 if phase == "dev" else 591

    def pick(n):
        nonlocal seed
        seed = (1664525 * seed + 1013904223) % 2**32
        return seed * n // 2**32

    def shuffle(values):
        for i in range(len(values)-1, 0, -1):
            j = pick(i+1)
            values[i], values[j] = values[j], values[i]
        return values

    rows = []
    for i, (left, right) in enumerate(pairs):
        for kind in CASES:
            y, pos = right.copy(), None
            if kind == "wrong":
                y = pairs[(i+1) % len(pairs)][1]
            elif kind == "random":
                y = shuffle(y[:12]) + shuffle(y[12:])
            elif kind in EDITS:
                pos = 12 + pick(6 if kind in ("missing", "split") else 5)
                n = y[pos]
                if kind == "missing":
                    y.pop(pos)
                elif kind == "split":
                    y[pos:pos+1] = [n//2, n-n//2]
                elif kind == "join":
                    y[pos:pos+2] = [n+y[pos+1]]
                else:
                    y[pos], y[pos+1] = y[pos+1], n
            rows.append(((left, y), (kind, pos)))
    public, key = zip(*shuffle(rows), strict=True)
    return public, key


def predict(public):
    def run(baseline):
        results = []
        for x, y in public:
            decision = diagnose(x, y, baseline=baseline)
            results.append([decision["kind"], decision["position"]])
        return results
    return {"fixed": run(True), "v59": run(False)}


def evaluate(key, predictions):
    stats = {k: dict.fromkeys(("n", "correct", "type", "wrong", "held", "local", "mismatch"), 0) for k in CASES}
    for (kind, pos), (label, index) in zip(key, predictions, strict=True):
        row = stats[kind]
        row["n"] += 1
        if label == "held":
            row["held"] += 1
        elif kind != "random":
            hit = label == kind and pos == index
            row["type"] += label == kind
            row["correct"] += hit
            row["wrong"] += not hit
        row["local"] += label in EDITS
        row["mismatch"] += label == "wrong"
    return stats


def verdict(stats):
    def total(field):
        return sum(stats[k][field] for k in EDITS)
    n = total("n")
    answered = n - total("held")
    return (answered >= .4 * n and total("correct") >= .8 * answered and all(stats[k]["correct"] > 0 for k in EDITS)
            and all(stats[k]["local"] < .05 * stats[k]["n"] for k in ("clean", "wrong", "random"))
            and stats["wrong"]["mismatch"] >= .5 * stats["wrong"]["n"] and total("mismatch") < .05 * n)


def verify(phase, *, fetch=False):
    pairs = json.loads((OUTPUT / f"{phase}-lengths.json").read_text())
    if fetch and rebuild(phase) != pairs:
        raise ValueError("source lengths changed")
    public, key = materialize(pairs, phase)
    predictions = predict(public)
    if predictions != json.loads((OUTPUT / f"{phase}-predictions.json").read_text()):
        raise ValueError("prediction mismatch")
    metrics = {method: evaluate(key, values) for method, values in predictions.items()}
    metrics["passed"] = verdict(metrics["v59"])
    if metrics != json.loads((OUTPUT / f"{phase}-report.json").read_text()):
        raise ValueError("scoring mismatch")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true", help="also verify pinned source CSV files")
    args = parser.parse_args()
    for stage in SOURCES:
        print(stage, json.dumps(verify(stage, fetch=args.fetch), sort_keys=True))
