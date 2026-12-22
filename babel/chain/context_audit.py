"""Rerank adjacent line swaps with observed within-language recurrences and aligned reference lines."""
import re
from collections import Counter
from math import log, sqrt
from unicodedata import normalize

from babel.decipher.align import NULL, ibm1
from babel.robust.rowsim import lcs_score

from .cross_language import line_length
from .damage import audit, average, diagnose, held
from .recheck import lines
from .recurrence import similarity, unit
from .swap_search import apply_search, rank_swaps


def forms(line):
    return re.findall(r"[^\W\d_]+", normalize("NFC", line).casefold())


def features(line):
    # Prefixes are surface cues, never merged entries in the dictionary.
    return tuple(w[:5] for w in forms(line))


def references(rows):
    """Retain only observed, non-duplicate line pairs. Ignore multiply copied lines."""
    if not isinstance(rows, list):
        raise ValueError("parallel must be a list of string pairs")
    pairs = set()
    for pair in rows:
        if not isinstance(pair, list) or len(pair) != 2 or not all(isinstance(v, str) for v in pair):
            raise ValueError("expected two strings per parallel line")
        x, y = map(features, pair)
        if x and y:
            pairs.add((x, y))
    left = Counter(x for x, _ in pairs)
    right = Counter(y for _, y in pairs)
    return [(x, y) for x, y in sorted(pairs) if left[x] == right[y] == 1]


def learn(rows):
    """Symmetric IBM model 1 associations from a separate parallel sample only."""
    pairs = references(rows)
    seen = ({x for x, _ in pairs}, {y for _, y in pairs})
    counts = [Counter(w for pair in pairs for w in set(pair[i])) for i in range(2)]
    filtered = []
    for x, y in pairs:
        a, b = [sorted({w for w in seq if 3 <= freq[w] <= .35 * len(pairs)})
                for seq, freq in zip((x, y), counts, strict=True)]
        if a and b:
            filtered.append((a, b))
    support = Counter((a, b) for xs, ys in filtered for a in xs for b in ys)
    fwd = ibm1(filtered, lambda a, b: a == NULL or support[a, b] >= 3, n_iter=5)
    rev = ibm1([(b, a) for a, b in filtered], lambda b, a: b == NULL or support[a, b] >= 3, n_iter=5)
    weights = {}
    for (a, b), n in support.items():
        if n >= 3:
            strength = sqrt(fwd[a].get(b, 0.) * rev[b].get(a, 0.))
            if strength >= .06:
                weights[a, b] = strength
    return weights, seen


def recurrence(rows):
    """Represent each later line by the earlier lines in which its forms recur."""
    counts = Counter(w for seq in rows[:12] for w in set(seq))
    vectors = []
    for seq in rows[12:]:
        values = [sum(log(12 / counts[w]) for w in sorted(set(seq).intersection(old))) for old in rows[:12]]
        vectors.append(unit(values))
    return vectors


def lexical(x, y, weights, ordered):
    def weight(a, b):
        return weights.get((a, b), 0.)
    if ordered:
        return lcs_score(x, y, weight)
    # Greedy one-to-one pairing with no positional constraint.
    edges = sorted(((weight(a, b), a, b) for a in set(x) for b in set(y) if (a, b) in weights), reverse=True)
    left, right = Counter(x), Counter(y)
    score = 0.
    for w, a, b in edges:
        n = min(left[a], right[b])
        score += w*n
        left[a] -= n
        right[b] -= n
    return score


def word_score(a, b, weights, ordered):
    return lexical(a, b, weights, ordered) / sqrt(max(1, len(a)*len(b)))


def reference_decision(left, right):
    # Same textual replay check as v5.9 for a single input pair.
    for side in (left, right):
        seq = lines({"sentences": side})
        if set(seq[:12]).intersection(seq[12:]):
            return held("missing_or_reused")
    return diagnose(*[list(map(line_length, seq)) for seq in (left, right)])


def inspect_pair(left, right, model, *, ordered=True, local=False):
    lengths = [list(map(line_length, seq)) for seq in (left, right)]
    old = reference_decision(left, right)
    if (len(left) != 18 or len(right) != 18 or old["kind"] in ("wrong", "swap")
            or old.get("prefix_error", 1.) > .26):
        return old
    weights, seen = model
    x, y = [list(map(features, seq)) for seq in (left, right)]
    rx, ry = recurrence(x), recurrence(y)
    offset = average([log(a/b) for a, b in zip(lengths[0][:12], lengths[1][:12], strict=True)])

    def compare(i, j):
        a, b = x[12+i], y[12+j]
        length = abs(log(lengths[0][12+i]/lengths[1][12+j]) - offset)
        repeat = similarity(rx[i], ry[j])
        word = 0.
        if not local and a not in seen[0] and b not in seen[1]:
            word = word_score(a, b, weights, ordered)
        return length, repeat, word

    straight = [compare(i, i) for i in range(6)]
    options = []
    for i in range(5):
        cross = [compare(i, i+1), compare(i+1, i)]
        before = straight[i:i+2]
        length, repeat, word = [sum(r[j] for r in cross) - sum(r[j] for r in before) for j in range(3)]
        gain = -length + .24 * repeat + 3 * word
        error = average([r[0] for r in straight[:i] + cross + straight[i+2:]])
        options.append((gain, i, error, -length, repeat, word))
    options.sort(reverse=True)
    gain, i, error, length, repeat, word = options[0]
    margin = gain - options[1][0]
    details = {"position": 12+i, "gain": round(gain, 6), "margin": round(margin, 6),
               "length_gain": round(length, 6), "repeat_gain": round(repeat, 6),
               "lexical_gain": round(word, 6), "error": round(error, 6)}
    if (gain >= .30 and margin >= .12 and error <= .22 and (word >= .04 or repeat >= .75)):
        return {"kind": "swap", "position": 12+i, "reason": "context_swap", "context": details, "previous": old}
    return {**old, "context": details}


def usable_rows(left, right, model):
    weights, seen = model
    x, y = [list(map(features, seq)) for seq in (left, right)]
    cx, cy = Counter(x), Counter(y)
    usable = [i for i, (a, b) in enumerate(zip(x, y, strict=True))
              if a and b and cx[a] == cy[b] == 1 and a not in seen[0] and b not in seen[1]]

    def score(i, j):
        return word_score(x[i], y[j], weights, False)

    return usable, score


def swap_evidence(left, right, model, position):
    """Challenge a proposed swap without using its two rows as surrounding support."""
    return contrast(*usable_rows(left, right, model), position)


def contrast(usable, score, position):
    other = [i for i in usable if i not in (position, position+1)]
    a, b = position, position+1
    delta = None
    if a in usable and b in usable:
        delta = round(score(a, b) + score(b, a) - score(a, a) - score(b, b), 6)
    return {"lexical_delta": delta, "surrounding_rows": len(other), "surrounding_margin": lexical_margin(other, score)}


def lexical_margin(other, score):
    margin = None
    if len(other) >= 6:
        direct = average([score(i, i) for i in other])
        shifted = average([score(i, other[(j+k) % len(other)]) for j, i in enumerate(other) for k in (-1, 1)])
        margin = round(direct - shifted, 6)
    return margin


def reconsider(decision, evidence, *, check_local=True, check_surroundings=True):
    """Only a swap can be held. Never turn rejection into a clean verdict."""
    if decision["kind"] != "swap":
        return decision
    reasons = []
    delta, margin = evidence["lexical_delta"], evidence["surrounding_margin"]
    if check_local and delta is not None and delta <= -.020:
        reasons.append("lexical_conflict")
    if check_surroundings and (margin is None or margin <= .005):
        reasons.append("insufficient_surrounding_support")
    review = {**evidence, "reasons": reasons}
    if reasons:
        return {**held("swap_reconsidered"), "previous": decision, "review": review}
    return {**decision, "review": review}


def search_evidence(left, right, model):
    usable, score = usable_rows(left, right, model)
    tail = range(12, 18)
    if not all(i in usable for i in tail):
        return {}
    ranked = rank_swaps([[score(i, j) for j in tail] for i in tail])
    evidence = contrast(usable, score, ranked["position"])
    return {**ranked, "surrounding_rows": evidence["surrounding_rows"], "surrounding_margin": evidence["surrounding_margin"]}


def reviewed_pair(left, right, model, *, ordered=True):
    decision = inspect_pair(left, right, model, ordered=ordered)
    if decision["kind"] == "swap":
        return reconsider(decision, swap_evidence(left, right, model, decision["position"]))
    return decision


def recovered_pair(left, right, model, *, ordered=True):
    decision = reviewed_pair(left, right, model, ordered=ordered)
    if decision["kind"] == "clean":
        return apply_search(decision, search_evidence(left, right, model))
    return decision


def context_audit(initial, extra, matches, parallel, *, ordered=True, review_swaps=False, recover_swaps=False,
                  block_moves=False, restore_order=False, confirm_pairs=None, check_boundaries=None,
                  refine_cuts=False, pair_cuts=False, guard_pairs=None):
    if sum((refine_cuts, pair_cuts, guard_pairs is not None)) > 1:
        raise ValueError("select only one cut refinement")
    if (refine_cuts or pair_cuts or guard_pairs is not None) and not check_boundaries:
        raise ValueError("cut refinement requires boundary checks")
    if check_boundaries is not None:
        if confirm_pairs is None or check_boundaries not in ("all", "moves"):
            raise ValueError("boundary checks require a second source and scope all or moves")
        from .boundary import apply_boundary, inspect_boundary
    state = audit(initial, extra, matches)
    model = learn(parallel)
    if refine_cuts:
        from .cut import apply_style, learn_cues
        style = learn_cues(parallel)
    if pair_cuts:
        from .cut import apply_pair
        from .lexical_cut import learn_positions
        positions = learn_positions(parallel)
    if confirm_pairs is not None:
        from .confirmation import confirm, separate
        secondary = learn(separate(parallel, confirm_pairs))
        restore_order = True
    if guard_pairs is not None:
        from .guard_cut import apply_guard, prepare_guard
        guard, counts = prepare_guard(parallel, confirm_pairs, guard_pairs, model, secondary)
        state["guard_lines"] = counts
    if restore_order:
        from .restoration import refine
        block_moves = True
    if block_moves:
        from .block_moves import inspect_order
    judge = recovered_pair if recover_swaps or block_moves else reviewed_pair if review_swaps else inspect_pair
    docs = []
    for old, new in zip(initial, extra, strict=True):
        if any("sentences" not in d for side in (old, new) for d in side["documents"]):
            raise ValueError("context audit requires string sentences")
        parts = [{d["id"]: [s for s in d["sentences"] if line_length(s)] for d in side["documents"]} for side in (old, new)]
        docs.append({k: rows + parts[1].get(k, []) for k, rows in parts[0].items()})
    for i, row in enumerate(state["diagnostics"]):
        if row["reason"] != "missing_or_reused":
            a, b = row["left"], row["right"]
            decision = judge(docs[0][a], docs[1][b], model, ordered=ordered)
            if block_moves:
                decision, scores = inspect_order(docs[0][a], docs[1][b], model, decision)
                base = decision
                # Reopening undetected cases failed the preregistered safety checks.
                if confirm_pairs is not None and decision["kind"] == "disorder":
                    decision = confirm(docs[0][a], docs[1][b], model, secondary, decision, scores)
                elif restore_order:
                    decision = refine(decision, scores)
                if check_boundaries == "all" or (check_boundaries == "moves" and base["kind"] in ("swap", "block", "disorder")):
                    check = inspect_boundary(docs[0][a], docs[1][b], model, secondary, base, scores)
                    decision = apply_boundary(decision, check)
                    if refine_cuts:
                        decision = apply_style(docs[0][a], docs[1][b], model, secondary, decision, style)
                    if pair_cuts:
                        decision = apply_pair(docs[0][a], docs[1][b], model, secondary, decision, positions)
                    if guard_pairs is not None:
                        decision = apply_guard(docs[0][a], docs[1][b], model, secondary, decision, guard)
            state["diagnostics"][i] = {"left": a, "right": b, **decision}
    version = "6.3" if block_moves else "6.2" if recover_swaps else "6.1" if review_swaps else "6.0"
    if restore_order:
        version = "6.4"
        state["restore_order"] = True
    if confirm_pairs is not None:
        version = "6.5"
        state.update(confirmation_scope="existing", second_lines=len(secondary[1][0]), second_associations=len(secondary[0]))
    if check_boundaries is not None:
        version = "6.6"
        state["boundary_scope"] = check_boundaries
    if refine_cuts:
        version = "6.7"
        state["refine_cuts"] = "style"
    if pair_cuts:
        version = "6.8"
        state["refine_cuts"] = "pair"
    if guard_pairs is not None:
        version = "7.5"
        state["refine_cuts"] = "guard"
    state.update(version=version, ordered=ordered, reference_lines=len(model[1][0]), associations=len(model[0]))
    return state
