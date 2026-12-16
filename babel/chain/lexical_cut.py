"""Position and adjacent-word evidence from observed, deduplicated right lines."""
import random
from collections import Counter
from dataclasses import dataclass
from math import log

from .context_audit import references

MODES = ("edge", "pair", "joint")


@dataclass(frozen=True)
class Counts:
    lines: int
    tokens: int
    frequency: Counter
    first: Counter
    last: Counter
    adjacent: Counter

    def evidence(self, u, v):
        left, right = self.frequency[u], self.frequency[v]
        end, start = self.last[u], self.first[v]
        prior = self.lines/self.tokens if self.tokens else 0

        def lift(count, total):
            return log((count+8*prior)/((total+8)*prior)) if prior else 0.

        edges = lift(end, left) + lift(start, right)
        count = self.adjacent[u, v]
        opportunities = self.tokens - self.lines
        expected = (left-end)*(right-start)/opportunities if opportunities else 0.
        association = max(0., log((count+1)/(expected+1))) if count >= 2 else 0.
        return {"end_count": end, "end_total": left, "start_count": start, "start_total": right,
                "adjacent": count, "expected": round(expected, 6),
                "edge_bonus": .025*edges, "pair_penalty": .020*association}


def learn_positions(rows, *, shuffle_seed=None):
    rng = random.Random(shuffle_seed) if shuffle_seed is not None else None
    first, last, frequency, adjacent = Counter(), Counter(), Counter(), Counter()
    pairs = references(rows)
    for _, words in pairs:
        if rng is not None:
            words = list(words)
            rng.shuffle(words)
        first[words[0]] += 1
        last[words[-1]] += 1
        frequency.update(words)
        adjacent.update(zip(words, words[1:]))
    return Counts(len(pairs), sum(frequency.values()), frequency, first, last, adjacent)


def adjustment(model, words, cut, mode):
    evidence = model.evidence(words[cut-1], words[cut])
    score = (0 if mode == "pair" else evidence["edge_bonus"]) - (0 if mode == "edge" else evidence["pair_penalty"])
    return score, {**evidence, "edge_bonus": round(evidence["edge_bonus"], 6),
                   "pair_penalty": round(evidence["pair_penalty"], 6)}
