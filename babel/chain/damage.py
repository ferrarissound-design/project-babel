"""Length-only audit of proposed links. No text reconstruction or reassignment."""
from math import log

from .cross_language import profiles
from .recheck import lines, validate_prior


def average(values):
    return sum(values) / len(values)


def hypotheses(left, right):
    """Yield a single edit in the right continuation relative to the left."""
    def merge(seq, i):
        return seq[:i] + (seq[i] + seq[i+1],) + seq[i+2:]

    if len(right) == 6:
        yield "clean", None, left, right
    for i in range(6):
        if len(right) == 5:
            yield "missing", 12+i, left[:i] + left[i+1:], right
            if i < 5:
                yield "join", 12+i, merge(left, i), right
        elif len(right) == 7:
            yield "split", 12+i, left, merge(right, i)
        elif i < 5:
            yield "swap", 12+i, left, right[:i] + (right[i+1], right[i]) + right[i+2:]


def held(reason):
    return {"kind": "held", "position": None, "reason": reason}


def diagnose(left, right, *, baseline=False):
    """Inputs include a 12-line scale reference. Positions are zero-based on the left."""
    if len(left) != 18 or len(right) not in (17, 18, 19):
        return held("line_count")
    if any(type(v) is not int or v <= 0 for side in (left, right) for v in side):
        raise ValueError("positive integer line lengths required")
    if baseline and len(right) != 18:
        return held("line_count")
    offset = average(list(map(log, left[:12]))) - average(list(map(log, right[:12])))

    def distance(a, b):
        return average([abs(log(x) - log(y) - offset) for x, y in zip(a, b, strict=True)])

    prefix = distance(left[:12], right[:12])
    options = [(distance(a, b), kind, pos) for kind, pos, a, b in hypotheses(tuple(left[12:]), tuple(right[12:]))
               if not baseline or kind == "clean"]
    original = options[0][0] if len(right) == 18 else None
    options.sort(key=lambda item: item[0])
    best, kind, pos = options[0]
    gap = options[1][0] - best if len(options) > 1 else None
    if prefix > .36 and best > .28:
        decision = {"kind": "wrong", "position": None, "reason": "both_blocks_disagree"}
    elif prefix > .26:
        decision = held("unstable_reference")
    elif original is not None and (baseline or kind == "clean" or original - best < .07):
        decision = {"kind": "clean", "position": None, "reason": "no_clear_edit"} if original <= .22 else held("uncertain_order")
    elif best > .22 or gap < .045:
        decision = held("poor_fit" if best > .22 else "close_rival")
    else:
        decision = {"kind": kind, "position": pos, "reason": "localized"}
    return {**decision, "prefix_error": round(prefix, 6), "margin": round(gap, 6) if gap is not None else None,
            "original_error": round(original, 6) if original is not None else None,
            "candidates": [{"kind": k, "position": p, "error": round(e, 6)} for e, k, p in options[:2]]}


def audit(initial, extra, matches):
    """Annotate existing one-to-one proposals. Reject exact textual replays."""
    left, right, prior = validate_prior(initial, matches)
    sides = []
    for old, new, sizes in zip(initial, extra, (left, right), strict=True):
        tail = profiles(new)
        if tail.keys() - sizes.keys():
            raise ValueError("unknown continuation id")
        seen = {s for d in old["documents"] if "sentences" in d for s in lines(d)}
        reused = {d["id"] for d in new["documents"] if "sentences" in d and seen.intersection(lines(d))}
        sides.append({k: sizes[k] + seq for k, seq in tail.items() if len(sizes[k]) == 12 and k not in reused})
    checks = []
    for a, b in sorted(prior.items()):
        if a not in sides[0] or b not in sides[1]:
            check = held("missing_or_reused")
        else:
            check = diagnose(sides[0][a], sides[1][b])
        checks.append({"left": a, "right": b, **check})
    return {"version": "5.9", "matches": matches, "diagnostics": checks, "diagnostic_only": True}
