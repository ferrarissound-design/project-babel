"""Individual role clues for translated sentences without a reliable complete triple."""
from __future__ import annotations

import math


def supported_roles(features):
    """Indices in S,V,O order and the independent support for each marginal."""
    if not features:
        return []
    supported = []
    for i, role in enumerate("svo"):
        if features[role + "_marg"] < 0.95:
            continue
        if features[role + "_anchor"] >= 0.90:
            supported.append((i, "anchor"))
        else:
            mass = math.expm1(features[role + "_lex"])
            total = math.expm1(features[role + "_concept"])
            if total > 0 and mass >= 1.0 and mass >= 0.8 * total:
                supported.append((i, "lexicon"))
    return supported
