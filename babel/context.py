"""Two-sided completion and distributional neighbours from observed tokens only."""
from collections import defaultdict
from itertools import combinations

GAP = "[MASK]"


class Sides:
    def __init__(self, docs):
        self.index = defaultdict(dict)
        for key, lines in docs:
            for sent, words in enumerate(lines):
                for start in range(len(words) - 2):
                    a, b, c = words[start:start + 3]
                    if GAP in (a, b, c):
                        continue
                    for side, pair, word, pos in (("left", (a, b), c, start + 2), ("right", (b, c), a, start)):
                        matches = self.index[side, pair].setdefault(word, {})
                        matches.setdefault(key, {"doc": key, "sent": sent, "position": pos})

    def query(self, doc, left, right, base, minimum):
        # A direct contradiction always takes precedence over these partial matches.
        if base["reason"] not in ("unseen", "sparse"):
            return None
        support = set()
        sources = {}
        choices = set(base["candidates"])
        for side, pair in (("left", tuple(left)), ("right", tuple(right))):
            if len(pair) != 2 or GAP in pair:
                return None
            sources[side] = []
            for word, refs in self.index.get((side, pair), {}).items():
                for key, ref in refs.items():
                    if key != doc:
                        support.add(key)
                        choices.add(word)
                        if len(choices) > 1:
                            return None
                        sources[side].append(ref)
            if not sources[side]:
                return None
        if len(support) < minimum:
            return None
        return {"word": next(iter(choices)), "left": list(left), "right": list(right), "sources": sources, "documents": len(support)}


def find_relations(frames, labels):
    """Pairs sharing multiple contexts. Keep an audit trail for each word."""
    if not isinstance(labels, dict) or not all(isinstance(v, str) and v.strip() for v in labels.values()):
        raise ValueError("categories must map words to non-empty strings")
    pairs = defaultdict(list)
    for (left, right), docs in sorted(frames.items()):
        by_word = defaultdict(list)
        for key, matches in docs.items():
            for word, source in matches.items():
                by_word[word].append({"doc": key, **source})
        # Very open slots give little information and cause quadratic growth.
        if len(by_word) > 32:
            continue
        for a, b in combinations(sorted(by_word), 2):
            pairs[a, b].append({"left": left, "right": right, "a": by_word[a], "b": by_word[b]})
    edges = []
    for (a, b), contexts in sorted(pairs.items()):
        if len(contexts) < 2 or any(len({r["doc"] for c in contexts for r in c[side]}) < 2 for side in ("a", "b")):
            continue
        edges.append({"a": a, "b": b, "contexts": contexts})
    return {"edges": edges, "hints": category_hints(edges, labels)}


def category_hints(edges, labels):
    votes = defaultdict(dict)
    for edge in edges:
        a, b = edge["a"], edge["b"]
        for target, other in ((a, b), (b, a)):
            if target not in labels and other in labels:
                votes[target][other] = labels[other]
    hints = []
    for word, anchors in sorted(votes.items()):
        categories = set(anchors.values())
        category = next(iter(categories)) if len(categories) == 1 and len(anchors) >= 2 else None
        hints.append({"word": word, "category": category, "anchors": anchors})
    return hints
