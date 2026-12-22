"""Rerank only nearby, independently supported offsets of an accepted boundary."""
from .alternative_cut import assess
from .boundary import gain
from .context_audit import features
from .cut import eligible_cuts, refine_cuts
from .lexical_cut import adjustment
from .moved_words import movement

MODES = ("combined", "edges")
CONTROLS = ("words", "shuffle", "rotate")
MARGIN = .005


def score(option, mode):
    value = option["base"]
    if mode != "words":
        edge = option["shuffle" if mode == "shuffle" else "edges"]
        if edge is None:
            return None
        value += .65 * edge
    if mode in ("combined", "rotate", "words"):
        word = option["rotate" if mode == "rotate" else "words"]
        if word is None or word <= -.100:
            return None
        value += .04 * max(-.5, min(.5, word))
    return round(value, 6)


def choose(old, options, mode):
    ranks = []
    for option in options:
        delta = score(option, mode)
        if delta is not None and delta >= MARGIN:
            cut = option["cut"]
            ranks.append((delta, -abs(cut-old), -cut))
    return -max(ranks)[2] if ranks else old


def review(left, right, primary, secondary, check, *, positions, sources, models, modes=MODES+CONTROLS):
    result = refine_cuts(left, right, primary, secondary, check, style={}, modes=("pair",),
                         lexical_models={"pair": positions})
    if not result:
        return {}
    i = check["position"]
    old = result["pair"]["cut"]
    x = list(map(features, left[i:i+2]))
    y = features(right[i]) + features(right[i+1])
    scores = {}
    options = result["options"] = []
    for item, margin in eligible_cuts(left, right, primary, check):
        k = item["cut"]
        if abs(k-old) > 2:
            continue
        scores[k] = item["gain"] + adjustment(positions, y, k, "pair")[0]
        if k == old:
            continue
        support = round(gain(x, y, check["observed"], k, secondary[0]), 6)
        if support < .005:
            continue
        option = {"cut": k, "second_gain": support, "order_margin": margin}
        for name, source in sources.items():
            option[name] = assess(left, right, check, old, k, source).get("delta")
        for name, model in models.items():
            option[name] = movement(left, right, i, k, model, baseline=old).get("delta")
        options.append(option)
    for option in options:
        option["base"] = round(scores[option["cut"]]-scores[old], 9)
    for mode in modes:
        selected = choose(old, options, mode)
        result[mode] = {"cut": selected, "candidate": selected}
    return result
