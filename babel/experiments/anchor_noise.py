"""Stress-test name anchors with spelling noise and unrelated translations."""
import json
import random

from babel.decode.anchors import NameAnchors


def evaluate(seed):
    """Measure correct positions and false matches at posterior >= 0.5."""

    rng = random.Random(seed)
    letters = "abcdefghijklmnopqrstuvwxyz"
    table = dict(zip(letters, rng.sample("αβγδεζηθικλμνξοπρστυφχψωϊϋ", 26), strict=True))
    names = ["obama", "trump", "london", "germany", "merkel", "putin", "macron", "brussels", "nairobi", "tokyo",
             "kenya", "canada", "mexico", "brazil", "toronto", "chicago", "madrid", "berlin", "warsaw", "vienna"]

    def noise():
        return "".join(rng.choice(list(table.values())) for _ in range(rng.randint(3, 8)))

    sents, occ, gold = [], [], set()
    for i in range(200):
        name = names[i % len(names)]
        toks = [noise() for _ in range(6)]
        k = rng.randrange(6)
        toks[k] = "".join(table[c] for c in name) + rng.choice(["", "ος", "ι"])
        if i % 2:
            j = rng.randrange(len(name))
            toks[k] = toks[k][:j] + rng.choice(list(table.values())) + toks[k][j + 1:]
        sents.append(toks[:-1] + [toks[-1] + "。"])
        occ.append((i, "S", name, i))
        gold.add((i, "S", k))
    a = NameAnchors(sents, occ).fit()
    found = {key for key, p in a.posterior.items() if p >= 0.5}
    # unrelated strings: concepts that never appear in the sentence
    occ2 = [(i, "S", names[(i + 7) % len(names)] + "x", i) for i in range(200)]
    sents2 = [[noise() for _ in range(5)] + [noise() + "。"] for _ in range(200)]
    b = NameAnchors(sents2, occ2).fit()
    return {"seed": seed, "examples": len(gold), "correct": len(found & gold), "wrong": len(found - gold),
            "unrelated_examples": len(occ2), "unrelated_matches": sum(p >= 0.5 for p in b.posterior.values())}


if __name__ == "__main__":
    print(json.dumps([evaluate(seed) for seed in range(10, 20)], indent=2))
