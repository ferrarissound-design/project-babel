"""Convert public structured clues to a pair of aligned document collections."""
from babel.decipher.align import flatten
from babel.restore import documents


def from_clues(public):
    lookup = dict(documents(public))
    source, target, roles, seen = {}, {}, {}, set()
    for clue in public.get("parallel", []):
        key, i = str(clue["doc"]), clue["sent"]
        if (key, i) in seen:
            continue
        if key not in lookup or type(i) is not int or not 0 <= i < len(lookup[key]):
            raise ValueError("invalid parallel location")
        seen.add((key, i))
        concepts, _, nums = flatten(clue["translation"])
        words = [w for w, _ in concepts] + [f"#{v}" for v, _ in nums]
        for w, role in concepts:
            roles[w] = "pred" if role == "pred" else "argument"
        source.setdefault(key, []).append(words)
        target.setdefault(key, []).append(lookup[key][i])
    def subset(rows):
        return [{"id": d["id"], "sentences": rows[d["id"]], **{k: d[k] for k in ("phase", "source_id", "block") if k in d}}
                for d in public["documents"] if d["id"] in rows]
    return {"documents": subset(source), "categories": roles}, {**public, "documents": subset(target), "parallel": []}
