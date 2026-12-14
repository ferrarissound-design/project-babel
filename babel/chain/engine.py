"""One-way proposal -> independent checks -> dependency-aware dictionary."""
import hashlib
import json
from collections import Counter, defaultdict

from babel.decipher.numerals import infer_base
from babel.discover import MISSING, cycles, discover
from babel.transfer import _overlap_tail, transfer

from .evidence import compare, occurrences, plural_markers, position, structure, units
from .numbers import equations
from .parallel import from_clues

ACTIVE = {"verified", "tentative"}


def identity(kind, *parts):
    return kind + "-" + hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()[:20]


def corpus(docs, keys):
    return {"documents": [{"id": k, "sentences": docs[k]} for k in sorted(keys)]}


def windows(docs, index, anchor, train):
    out = defaultdict(set)
    for key in sorted(train & index[anchor].keys()):
        for s, i in index[anchor][key]:
            for w in docs[key][s][max(0, i - 3):i + 4]:
                if w != anchor and w not in MISSING:
                    out[w].add(key)
    return out


def extend(parent, src, dst, a, b, train):
    """Only discovery documents are used to propose new links."""
    left = windows(src, a, parent["meaning"], train)
    right = windows(dst, b, parent["word"], train)
    right = {t: keys for t, keys in right.items() if len(keys) >= 2 and len(b[t].keys() & train) <= len(train) / 2}
    for source, keys in sorted(left.items()):
        if len(keys) < 2 or len(a[source].keys() & train) > len(train) / 2:
            continue
        options = []
        for target, other in right.items():
            shared = keys & other
            if len(shared) < 2:
                continue
            local = 2 * len(shared) / (len(keys) + len(other))
            x, y = a[source].keys() & train, b[target].keys() & train
            global_score = 2 * len(x & y) / (len(x) + len(y))
            if local >= .65 and global_score >= .45:
                options.append(((local + global_score) / 2, target, sorted(shared)))
        for score, target, shared in sorted(options, reverse=True)[:2]:
            yield source, target, score, shared, parent["id"]


def alternatives(a, b, train, focus):
    """Competing form hypotheses, including narrower subsets of inflected words."""
    candidates = {word: keys.keys() & train for word, keys in b.items() if len(keys) >= 2}
    for source in sorted(focus):
        left = a.get(source, {}).keys() & train
        if len(left) < 2:
            continue
        options = []
        for word, right in candidates.items():
            common = left & right
            if len(common) < 2 or len(common) < .75 * len(right):
                continue
            score = 2 * len(common) / (len(left) + len(right))
            if score >= .48 and _overlap_tail(len(train), len(left), len(right), len(common)) <= .02:
                options.append((score, word, sorted(common)))
        for score, word, docs in sorted(options, reverse=True)[:2]:
            yield source, word, score, docs, None


def context(rows, hits):
    nearby = set()
    roles = set()
    for s, i in hits:
        line = rows[s]
        nearby.update(line[max(i - 2, 0):i] + line[i + 1:i + 3])
        roles.add(position(i, line))
    return nearby - MISSING, roles


def evaluate(proposal, data, parent, depth):
    source, target, score, training, dependency = proposal
    src, dst, a, b, check, ref, public, numeric = data
    blocked = set(parent["used"]) if parent else set()
    available = check - blocked
    left, right = a[source].keys() & available, b[target].keys() & available
    support, against = [], []
    # Compare against each side's own training contexts, without assuming
    # matching word order or a shared alphabet.
    def profile(lines, index):
        contexts, roles = Counter(), Counter()
        for k in training:
            neighbours, positions = context(lines[k], index[k])
            contexts.update(neighbours)
            roles.update(positions)
        return {x for x in contexts if contexts[x] >= 2}, {x for x in roles if roles[x] >= 2}
    lp, lr = profile(src, a[source])
    rp, rr = profile(dst, b[target])
    for key in sorted(left | right):
        if key not in left or key not in right:
            against.append({"doc": key, "reason": "target_only" if key in right else "source_only"})
            continue
        obs = compare(src[key], dst[key], a[source][key], b[target][key])
        lc, ls = context(src[key], a[source][key])
        rc, rs = context(dst[key], b[target][key])
        obs.update(doc=key, repeated_context=[sorted(lc & lp)[:4], sorted(rc & rp)[:4]],
                   recurring_position=[bool(ls & lr), bool(rs & rr)])
        if obs["distance"] > .35 and min(len(src[key]), len(dst[key])) >= 4:
            against.append({**obs, "reason": "position"})
        else:
            support.append(obs)
    role = ref.get("categories", {}).get(source)
    conflict = role and target in public.get("categories", {}) and role != public["categories"][target]
    value = ref.get("values", {}).get(source)
    arithmetic = numeric.get(target)
    if conflict:
        against.append({"reason": "known_category", "observed": public["categories"][target]})
    if value is not None and arithmetic and (arithmetic["status"] == "conflict" or arithmetic["value"] not in (None, value)):
        conflict = True
        against.append({"reason": "quantity", "expected": value, "observed": arithmetic})
    # A target inflection may cover a subset of occurrences. Require repeated
    # local cues on both sides before discounting one-sided omissions.
    local = sum(all(o["recurring_position"]) and all(o["repeated_context"]) for o in support)
    penalties = sum(.5 if local >= 2 and x["reason"] == "source_only" else 1 for x in against)
    if conflict:
        state, reason = "held", "contradiction"
    elif not support:
        state, reason = ("held", "counterevidence") if against else ("untested", "no_check")
    elif len(support) < 2 or len(support) < 2 * penalties:
        state, reason = "held", "weak"
    elif len(support) >= 3 and len(support) >= 3 * penalties:
        state, reason = "verified", "replicated"
    else:
        state, reason = "tentative", "limited"
    return {"id": identity("lex", source, target), "kind": "lexical", "word": target, "meaning": source,
            "role": role, "strength": round(score, 5), "training": training, "support": support, "against": against,
            "depends": [dependency] if dependency else [], "used": sorted(blocked | left | right),
            "depth": depth, "state": state, "reason": reason}


def infer(data, train):
    src, dst, a, b, check, ref, public, numeric = data
    if not train or not src:
        return []
    roots = transfer(corpus(src, train), corpus(dst, train))["matches"]
    pending = [(m["source"], m["target"], m["dice"], m["shared"], None) for m in roots]
    pending.extend(alternatives(a, b, train, set(ref.get("categories", {})) | set(ref.get("values", {}))))
    nodes, accepted_src, accepted_dst = {}, set(), set()
    depth = 0
    while pending:
        batch = {}
        for p in sorted(pending, key=lambda x: (-x[2], x[0], x[1], x[4] or "")):
            key = identity("lex", p[0], p[1])
            if key in nodes or key in batch or p[0] in accepted_src or p[1] in accepted_dst:
                continue
            batch[key] = evaluate(p, data, nodes.get(p[4]), depth)
        rivals = defaultdict(list)
        for n in batch.values():
            if n["state"] in ACTIVE:
                for field in ("meaning", "word"):
                    rivals[field, n[field]].append(n)
        pending = []
        for n in batch.values():
            if n["state"] in ACTIVE:
                conflicts = [r["id"] for f in ("meaning", "word") for r in rivals[f, n[f]] if r != n]
                if conflicts:
                    n.update(state="held", reason="ambiguous", rivals=conflicts)
                else:
                    accepted_src.add(n["meaning"])
                    accepted_dst.add(n["word"])
                    if n["state"] == "verified":
                        pending.extend(extend(n, src, dst, a, b, train))
            nodes[n["id"]] = n
        depth += 1
    return list(nodes.values())


def grammar(nodes, dst, index, train):
    votes = defaultdict(set)
    parents = defaultdict(set)
    for n in nodes:
        if n["state"] not in ACTIVE or n["role"] != "pred":
            continue
        for k in train & index[n["word"]].keys():
            for s, i in index[n["word"]][k]:
                loc = position(i, dst[k][s])
                votes[loc].add(k)
                parents[loc].add(n["id"])
    result = []
    for loc, docs in sorted(votes.items()):
        other = set().union(*(v for k, v in votes.items() if k != loc))
        ok = len(docs) >= 3 and len(docs) > 2 * len(other)
        result.append({"kind": "grammar", "id": identity("rule", loc), "word": "pred", "meaning": loc, "role": "pred",
                       "state": "tentative" if ok else "held", "reason": "derived_position", "depth": 1,
                       "depends": sorted(parents[loc]), "support": [{"doc": d} for d in sorted(docs)],
                       "against": [{"doc": d} for d in sorted(other)], "strength": len(docs)})
    return result


def history(nodes, previous):
    prior = {r["id"]: r for r in previous.get("nodes", [])}
    revision = previous.get("revision", 0) + 1
    for n in nodes:
        old = prior.pop(n["id"], {})
        n["history"] = list(old.get("history", []))
        if old.get("state") in ACTIVE | {"withdrawn"} and n["state"] not in ACTIVE:
            n["state"] = "withdrawn"
        if any(old.get(k) != n[k] for k in ("state", "reason", "depends", "meaning")):
            n["history"].append({"revision": revision, "meaning": n["meaning"], "state": n["state"], "reason": n["reason"], "depends": n["depends"]})

    for old in prior.values():
        if old["state"] == "withdrawn":
            nodes.append(old)
            continue
        nodes.append({**old, "state": "withdrawn", "reason": "lost_basis",
                      "history": old["history"] + [{"revision": revision, "state": "withdrawn", "reason": "lost_basis", "depends": old["depends"]}]})
    return revision


def run(public, reference=None, previous=None, *, contrast=False, witnesses=None):
    original = public
    if reference is None and public.get("parallel") and public.get("has_word_boundaries"):
        reference, public = from_clues(public)
    dst, src, train, check, excluded, unseg = units(public, reference)
    valid = set(dst)
    numeric = equations({**public, "equations": [e for e in public.get("equations", []) if e.get("doc") in valid]})

    b = occurrences(dst)
    data = (src, dst, occurrences(src), b, check, reference or {}, public, numeric)
    nodes = infer(data, train)
    extra = {}
    if contrast:
        from .contrast import audit
        blocks = {d["id"]: d.get("block") for d in public["documents"]}
        extra["contrast"] = audit(nodes, check, blocks)
    if witnesses is not None:
        from .witness import annotate
        extra["spelling"] = annotate(original, witnesses)
    nodes.extend(grammar(nodes, dst, b, train))
    for w, rule in sorted(numeric.items()):
        if rule["status"] == "given":
            continue
        conflict = rule["status"] == "conflict"
        nodes.append({"kind": "quantity", "id": identity("number", w), "word": w, "meaning": rule["value"], "role": "numeral",
                      "state": "tentative" if rule["value"] is not None else "held", "reason": rule["status"],
                      "depends": [identity("number", x) for x in rule["depends"] if numeric[x]["status"] != "given"],
                      "support": [] if conflict else rule["proofs"], "against": rule["proofs"] if conflict else [],
                      "strength": len({p["doc"] for p in rule["proofs"]}), "depth": 0})
    revision = history(nodes, previous or {})
    docs = list(dst.items())
    values = {w: v["value"] for w, v in numeric.items() if v["value"] is not None}
    observations = structure(dst, public.get("opaque", False))
    observations["plural_candidates"] = plural_markers(original, train, check)
    observations["base"], _ = infer_base(values.values())
    observations["cycles"] = cycles(docs, values)
    if not reference and not public.get("opaque"):
        observations["local"] = discover({**public, **corpus(dst, dst)})
    dictionary = {n["word"]: n["meaning"] for n in nodes if n["kind"] == "lexical" and n["state"] in ACTIVE}
    version = "5.2" if witnesses is not None else "5.1" if contrast else "5.0"
    return {**extra, "version": version, "revision": revision, "dictionary": dictionary, "nodes": nodes,
            "summary": dict(Counter(n["state"] for n in nodes)), "numbers": numeric, "structure": observations,
            "inputs": {"train": sorted(train), "check": sorted(check), "excluded": excluded, "segmented": unseg}}
