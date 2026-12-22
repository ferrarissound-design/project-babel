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


def apply_guard(left, right, primary, secondary, decision, refine):
    """Attach evidence without transferring a losing position's gain to the winner."""
    if decision["kind"] != "boundary":
        return decision
    from .cut import apply_review, eligible_cuts
    check = decision["boundary_check"]
    cuts = refine(left, right, primary, secondary, check)
    prior = apply_review(decision, cuts["pair"], "boundary_pair")
    selected = cuts["fallback"]["cut"]
    trace = {"before": cuts["pair"]["cut"], "proposed": cuts["combined"]["cut"], "selected": selected,
             "options": cuts["options"], "evidence": cuts.get("guard")}
    if selected == trace["before"]:
        return {**prior, "guard_review": trace}
    option = next(o for o in cuts["options"] if o["cut"] == selected)
    item = next(v for v, _ in eligible_cuts(left, right, primary, check) if v["cut"] == selected)
    updated = {**check, **item, "order_margin": option["order_margin"], "second_gain": option["second_gain"]}
    updated.pop("rival_margin", None)
    return {"kind": "boundary", "position": check["position"], "reason": "boundary_guard",
            "boundary_check": updated, "guard_review": trace, "previous": prior}


def prepare_guard(a, b, panels, primary, secondary):
    from .context_audit import references
    if len(panels) != 3:
        raise ValueError("expected independent C, D and E panels")
    for panel in panels:
        references(panel)
    guard = build(a, b, *panels, modes=("fallback",))
    config = guard.keywords
    counts = [len(primary[1][0]), len(secondary[1][0]), config["source"].positions.lines,
              len(config["fourth"][1][0]), len(config["fifth"][0][1][0])]
    if not all(counts):
        raise ValueError("each of A–E needs distinct usable reference pairs")
    return guard, dict(zip("ABCDE", counts, strict=True))
