"""Small mechanism checks, separate from the language benchmark."""
import json

from babel.chain import run
from babel.experiments.chain_data import ROOT


def examples():
    return [json.loads((ROOT / f"examples/v5/{name}.json").read_text()) for name in ("target", "source")]


def update():
    dst, src = examples()
    initial = run(dst, src)
    for i in range(4):
        for data, word in ((dst, "other"), (src, "river")):
            data["documents"].append({"id": f"new{i}", "phase": "check", "sentences": [[word, f"fresh{i}"]]})
    dst["equations"].append({"doc": "new0", "op": "*", "args": ["su", "ti"], "result": "ne"})
    return initial, run(dst, src, initial)


def ledger(base):
    digits = [f"d{i}" for i in range(1, base)]
    known = [{"form": w, "meaning": f"#{i}"} for i, w in enumerate(digits, 1)]
    docs, rules = [], []
    def observe(x, y, op, result):
        doc = str(len(docs))
        docs.append({"id": doc, "sentences": [[x, op, y, result]]})
        rules.append({"doc": doc, "args": [x, y], "op": op, "result": result})
    observe("d1", "d1", "plus", "d2")
    observe("d1", "d2", "plus", "d3")
    observe(digits[-1], "d1", "plus", "bundle")
    observe("d2", "bundle", "*", "double")
    observe("d3", "bundle", "*", "triple")
    return {"documents": docs, "equations": rules, "known": known}


def controls(final):
    before, after = update()
    # In this deliberately misleading miniature corpus the two initial lexical
    # links and two arithmetic consequences are stipulated false.
    bad = {"ena", "moki", "ne", "nes"}
    def active(result):
        return {n["word"] for n in result["nodes"] if n["state"] in ("tentative", "verified")}
    original, current = active(before), active(after)
    quantities = []
    for base in ([7, 12, 20] if final else [5]):
        predicted = run(ledger(base))
        answers = [predicted["numbers"][w]["value"] for w in ("bundle", "double", "triple")]
        quantities.append({"base": base, "estimated": predicted["structure"]["base"], "answers": answers,
                           "right": sum(n == base * i for i, n in enumerate(answers, 1))})
    return {"initial_false": len(bad & original), "withdrawn_false": len((bad & original) - current),
            "lost_true": len((original - bad) - current), "initial_true": len(original - bad), "quantities": quantities}
