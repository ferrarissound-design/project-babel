"""Refine one supported boundary without reopening the decision to move it."""
import re
from collections import Counter
from itertools import accumulate
from math import log
from unicodedata import normalize

from .boundary import candidates, direction, gain
from .context_audit import features, forms, references
from .cross_language import line_length
from .damage import average

WORD = re.compile(r"[^\W\d_]+")
MODES = ("style", "local", "both")


def cue(gap, initial):
    case = "upper" if initial.isupper() else "lower" if initial.islower() else "other"
    return "".join(gap.split())[-2:], case


def cues(text):
    """Keep case for typography, but never map a cue to a different tokenization."""
    text = normalize("NFC", text)
    words = list(WORD.finditer(text))
    if not words or len(words) != len(forms(text)):
        return None
    inside = [cue(text[a.end():b.start()], b[0][0]) for a, b in zip(words, words[1:])]
    return text[:words[0].start()], words[0][0][0], text[words[-1].end():], inside


def learn_cues(rows):
    pairs = references(rows)
    raw = {}
    for a, b in rows:
        key = features(a), features(b)
        raw[key] = min(raw.get(key, b), b)
    lines = [v for pair in pairs if (v := cues(raw[pair]))]
    edges, internal = Counter(), Counter()
    for cur, nxt in zip(lines, lines[1:]+lines[:1], strict=True):
        edges[cue(cur[2]+nxt[0], nxt[1])] += 1
        internal.update(cur[3])
    return {key: log((edges[key]+1)/(internal[key]+1)) for key in edges.keys() | internal.keys()}


def scales(left, right, i):
    a, b = [list(map(line_length, side)) for side in (left, right)]
    prefix = average([log(a[k]/b[k]) for k in range(12)])
    starts = [k for k in (i-1, i) if 12 <= k <= 15]
    local = average([log(sum(a[k:k+3])/sum(b[k:k+3])) for k in starts])
    return prefix, (prefix+local)/2


def eligible_cuts(left, right, primary, check):
    for item in candidates(left, right, primary[0], position=check["position"]):
        if direction(item) != direction(check):
            continue
        margin = round(check["order_margin"] + item["gain"] - check["gain"], 6)
        if margin < .025:
            continue
        yield item, margin


def refine_cuts(left, right, primary, secondary, check, *, style, modes=MODES, lexical_models=None):
    if not check or not check["supported"]:
        return {}
    i, old = check["position"], check["cut"]
    x = list(map(features, left[i:i+2]))
    y = features(right[i]) + features(right[i+1])
    sizes = list(accumulate(map(len, forms(" ".join(right[i:i+2]))), initial=0))
    a, b = map(line_length, left[i:i+2])
    prefix, local = scales(left, right, i)
    marks = cues(" ".join(right[i:i+2])) if style else None

    def error(k, scale):
        return abs(log(a/sizes[k])-scale) + abs(log(b/(sizes[-1]-sizes[k]))-scale)

    choices = []
    for item, margin in eligible_cuts(left, right, primary, check):
        k = item["cut"]
        bonus = .035 * style.get(marks[3][k-1], 0.) if marks else 0.
        delta = .10 * (error(k, prefix)-error(k, local))
        choices.append((item, margin, bonus, delta))
    reviews = {}
    for mode in modes:
        adjustments = {}
        if lexical_models and mode in lexical_models:
            from .lexical_cut import adjustment
            for candidate, *_ in choices:
                k = candidate["cut"]
                adjustments[k] = adjustment(lexical_models[mode], y, k, mode)

        def rank(entry):
            item, _, bonus, delta = entry
            if adjustments:
                value = item["gain"] + adjustments[item["cut"]][0]
            else:
                value = item["gain"] + (bonus if mode != "local" else 0.) + (delta if mode != "style" else 0.)
            return round(value, 6), item["cut"] == old, -item["cut"]

        item, margin, bonus, delta = max(choices, key=rank)
        k = item["cut"]
        support = round(gain(x, y, check["observed"], k, secondary[0]), 6)
        reviews[mode] = {"candidate": k, "cut": k if support >= .005 else old, "second_gain": support,
                         "style_bonus": round(bonus, 6), "local_delta": round(delta, 6), "order_margin": margin,
                         "lexical_gain": item["lexical_gain"], "length_gain": item["length_gain"], "gain": item["gain"]}
        if adjustments:
            review = reviews[mode]
            del review["style_bonus"], review["local_delta"]
            review.update(evidence=adjustments[k][1], prior_evidence=adjustments[old][1])
    return reviews


def apply_style(left, right, primary, secondary, decision, style):
    """Keep the old audit intact, even if the new candidate fails the veto."""
    if decision["kind"] != "boundary":
        return decision
    old = decision["boundary_check"]
    review = refine_cuts(left, right, primary, secondary, old, style=style, modes=("style",))["style"]
    return apply_review(decision, review, "boundary_style")


def apply_pair(left, right, primary, secondary, decision, positions):
    if decision["kind"] != "boundary":
        return decision
    reviews = refine_cuts(left, right, primary, secondary, decision["boundary_check"],
                          style={}, modes=("pair",), lexical_models={"pair": positions})
    return apply_review(decision, reviews["pair"], "boundary_pair")


def apply_review(decision, review, reason):
    old = decision["boundary_check"]
    if review["cut"] == old["cut"]:
        return {**decision, "cut_review": review}
    # The rival margin belongs to the original pair selection, not the new offset.
    updated = {k: review.get(k, v) for k, v in old.items() if k != "rival_margin"}
    return {"kind": "boundary", "position": old["position"], "reason": reason,
            "boundary_check": updated, "cut_review": review, "previous": decision}
