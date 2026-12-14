"""Evaluate annotated equations without imposing a radix or using lexical guesses."""
from collections import defaultdict
from math import prod

OPS = {"+": sum, "*": prod}


def equations(public):
    known = {}
    for item in public.get("known", []):
        meaning = str(item.get("meaning", ""))
        if meaning.startswith("#") and meaning[1:].isdecimal():
            w, v = item["form"], int(meaning[1:])
            if known.setdefault(w, v) != v:
                raise ValueError("contradictory numeric anchor")
    docs = {d["id"]: d for d in public["documents"]}
    rules = public.get("equations", [])
    votes = defaultdict(lambda: defaultdict(set))
    grouped = defaultdict(list)
    for r in rules:
        if (r.get("doc") not in docs or not isinstance(r.get("op"), str) or not r["op"]
                or not isinstance(r.get("args"), list) or not r["args"] or not r.get("result")):
            raise ValueError("equations need doc, op, args and result")
        w, args, op = r["result"], r["args"], r["op"]
        if op not in OPS and w in known and all(t in known for t in args):
            possible = [k for k, fn in OPS.items() if fn([known[t] for t in args]) == known[w]]
            if len(possible) != 2:
                votes[op][possible[0] if possible else "invalid"].add(r["doc"])
            continue
        grouped[w].append(r)
    operators = {}
    for marker, choices in votes.items():
        if len(choices) == 1:
            op, ids = next(iter(choices.items()))
            if op in OPS and len(ids) >= 2:
                operators[marker] = (op, ids)
    # Settle each symbol once, after ALL incoming equations. Cyclic components
    # remain unresolved. No computed quantity counts as a second observation.
    result = {w: {"value": n, "depends": [], "proofs": [], "status": "given"} for w, n in known.items() if w not in grouped}
    pending = set(grouped)
    while pending:
        ready = sorted(w for w in pending if not any(x in pending for r in grouped[w] for x in r["args"]))
        if not ready:
            for w in sorted(pending):
                result[w] = {"value": None, "status": "cycle", "proofs": [], "depends": []}
            break
        for w in ready:
            pending.remove(w)
            proofs, parents = [], set()
            values = {known[w]} if w in known else set()
            for r in grouped[w]:
                op, ids = operators.get(r["op"], (r["op"], set()))
                args, doc = r["args"], r["doc"]
                parents.update(x for x in args if x in result)
                if op not in OPS or doc in ids or any(result.get(x, {}).get("value") is None for x in args):
                    continue
                sources = set(ids)
                for x in args:
                    sources.update(result[x].get("sources", []))
                if doc in sources:
                    continue
                v = OPS[op]([result[x]["value"] for x in args])
                if v.bit_length() > 4096:
                    raise ValueError("quantity too large")
                values.add(v)
                proofs.append({"doc": doc, "op": op, "marker": r["op"], "args": args, "value": v, "prior": sorted(sources)})
            status = "conflict" if len(values) > 1 else "consistent" if values else "insufficient"
            result[w] = {"value": next(iter(values)) if len(values) == 1 else None, "status": status,
                         "alternatives": sorted(values), "proofs": proofs, "depends": sorted(parents),
                         "sources": sorted({k for p in proofs for k in [p["doc"], *p["prior"]]})}
    return result
