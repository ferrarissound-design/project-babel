"""Publish trial summaries and a separate unscored cross-edition check."""
import json
from collections import Counter

from babel.chain.realign import realign
from babel.experiments.chain_data import ROOT, corpus, digest
from babel.experiments.realign_data import FINAL, OUTPUT
from babel.experiments.witness_data import NAMES, verses


def inspect_editions():
    # Include 2 Thessalonians to inspect the numbering discrepancy reported in v5.2.
    books = [*FINAL, "2Thess"]
    names = {**NAMES, "Ps": "Psalms", "Esth": "Esther", "Obad": "Obadiah", "Jonah": "Jonah"}
    source = verses(books)
    other = verses(books, True, book_names=names)
    left = corpus({k: list(v.values()) for k, v in source.items()})
    right = corpus({k: list(v.values()) for k, v in other.items()})
    result = realign(left, right)
    record = next((d for d in result["matches"] if d["left"] == "2Thess:2"), None)
    example = []
    if record:
        a, b = list(source[record["left"]]), list(other[record["right"]])
        for link in record["links"]:
            example.append({**link, "left": [a[i] for i in link["left"]], "right": [b[i] for i in link["right"]]})
    return {"input": digest([left, right]), "prediction": result}, {
        "documents": len(source), "paired": len(result["matches"]),
        "kinds": Counter(e["kind"] for row in result["matches"] for e in row["links"]),
        "example": example, "target": record["right"] if record else None}


def write(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n")


def main():
    data = {}
    for phase in ("dev", "final"):
        report = json.loads((OUTPUT / f"{phase}-report.json").read_text())
        predictions = json.loads((OUTPUT / f"{phase}-predictions.json").read_text())
        if report["predictions"] != digest(predictions):
            raise ValueError("prediction hash mismatch")
        data[phase] = report
    raw, data["editions"] = inspect_editions()
    write(OUTPUT / "editions.json", raw)
    write(ROOT / "docs/data/realign.json", data)


if __name__ == "__main__":
    main()
