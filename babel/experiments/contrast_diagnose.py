"""Post-score inspection only. Never called by inference, prediction or scoring."""
import hashlib
import json
import re
import unicodedata
from collections import Counter

from babel.experiments.chain_data import CACHE, RESULTS, ROOT, cipher, digest
from babel.experiments.contrast_eval import BOOKS


def main():
    folder = ROOT / "results/v51"
    report = json.loads((folder / "final.json").read_text())["paired"]
    locked = json.loads((folder / "final-predictions.json").read_text())["paired"]
    for method in ("v50", "v51"):
        if digest(locked[method]["dictionary"]) != report[method]["hash"]:
            raise ValueError("dictionary mismatch")
    prediction = json.loads((ROOT / "docs/data/chain-contrast-final.json").read_text())
    if digest(prediction) != report["v51"]["prediction_hash"]:
        raise ValueError("prediction mismatch")
    # Count original printed tokens before the cipher and before ligature expansion.
    meta = json.loads((RESULTS / "latin-meta.json").read_text())["latin"]
    source = (CACHE / meta["url"].split("/")[-1]).read_bytes()
    if hashlib.sha256(source).hexdigest() != meta["sha256"]:
        raise ValueError("source mismatch")
    counts = Counter(w for book in json.loads(source)["books"] if book["book"] in BOOKS
                     for chapter in book["chapters"] for verse in chapter["verses"]
                     for w in re.findall(r"[^\W\d_]+", unicodedata.normalize("NFC", verse["text"]).casefold()))
    words = {}
    for w in sorted(counts):
        words.setdefault(cipher(w.replace("æ", "ae").replace("œ", "oe")), {})[w] = counts[w]
    incorrect = set(report["v51"]["meaning"]["incorrect_items"])
    rows = []
    for node in prediction["nodes"]:
        if node["kind"] != "lexical":
            continue
        key, meaning = node["word"], node["meaning"]
        old, new = [locked[m]["dictionary"].get(key) == meaning for m in ("v50", "v51")]
        if old != new or (new and meaning in incorrect):
            rows.append({"meaning": meaning, "printed_counts": words[key], "v50": old, "v51": new,
                         "incorrect": meaning in incorrect and new, "reason": node["reason"], "contrast": node["contrast"]})
    print(json.dumps(rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
