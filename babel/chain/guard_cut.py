"""Check the extended side of a local offset against unseen parallel lines."""
from functools import partial

from .alternative_cut import witness
from .lexical_cut import learn_positions
from .local_cut import review as local_review
from .moved_words import MARGIN, associations, movement

MODES = ("window", "fallback")
CONTROLS = ("span", "rotate_window", "rotate_fallback")
WIDTH = 5


def decide(cuts, mode):
    old, proposed = cuts["pair"]["cut"], cuts["combined"]["cut"]
    if old == proposed:
        return old
    evidence = cuts["guard"]
    source = "span" if mode == "span" else "rotated" if mode.startswith("rotate_") else "real"
    status = evidence[source]["status"]
    if status == "move":
        return proposed
    if status == "uncertain" and mode in ("fallback", "rotate_fallback") and evidence["prior"] >= MARGIN:
        return proposed
    return old


def review(left, right, primary, secondary, check, *, positions, source, fourth, fifth, modes):
    cuts = local_review(left, right, primary, secondary, check, positions=positions, sources={"edges": source},
                        models={"words": fourth}, modes=("combined",))
    if not cuts:
        return {}
    old, proposed = cuts["pair"]["cut"], cuts["combined"]["cut"]
    if old != proposed:
        prior = next(o["words"] for o in cuts["options"] if o["cut"] == proposed)
        inspect = partial(movement, left, right, check["position"], proposed, baseline=old)
        evidence = cuts["guard"] = {"prior": prior, "real": inspect(fifth[0], window=WIDTH)}
        if "span" in modes:
            evidence["span"] = inspect(fifth[0])
        if fifth[1] is not None:
            evidence["rotated"] = inspect(fifth[1], window=WIDTH)
    for mode in modes:
        k = decide(cuts, mode)
        cuts[mode] = {"candidate": k, "cut": k}
    return cuts


def build(a, b, c, d, e, *, modes=MODES, control_seed=None):
    """Reuse A–D and exclude their raw rows before learning E or rotating its pairs."""
    fourth, _ = associations(a+b+c, d)
    fifth = associations(a+b+c+d, e, control_seed=control_seed)
    return partial(review, positions=learn_positions(a), source=witness(a, b, c),
                   fourth=fourth, fifth=fifth, modes=modes)
