"""Anonymous cross-language document retrieval using only ordered line lengths."""
from collections import Counter
from itertools import accumulate
from math import log10
from unicodedata import normalize

from .realign import rank

MAX_LINES = 200


def line_length(line):
    return sum(c.isalpha() for c in normalize("NFC", line).casefold())


def profiles(public):
    """Accept length-only inputs or count letters locally, without sharing a lexicon."""
    if not isinstance(public, dict) or not isinstance(public.get("documents"), list):
        raise ValueError("documents must be a list")
    result = {}
    for doc in public["documents"]:
        key = doc.get("id") if isinstance(doc, dict) else None
        if not isinstance(key, str) or not key.strip() or key in result:
            raise ValueError("unique nonempty document ids required")
        if ("lengths" in doc) == ("sentences" in doc):
            raise ValueError("provide lengths or sentences")
        lengths = doc.get("lengths")
        if "sentences" in doc:
            if not isinstance(doc["sentences"], list) or any(not isinstance(line, str) for line in doc["sentences"]):
                raise ValueError("sentences must be strings")
            lengths = [line_length(line) for line in doc["sentences"]]
        if not isinstance(lengths, list) or any(type(n) is not int or n < 0 for n in lengths):
            raise ValueError("lengths must be nonnegative integers")
        result[key] = tuple(n for n in lengths if n)
    return result


def inversion_tails(sizes):
    """Exact Mahonian permutation counts. Store only the small tail as floats."""
    tails, counts, factorial = {}, [1], 1
    for n in range(1, max(sizes, default=0) + 1):
        factorial *= n
        prefix = list(accumulate(counts))
        counts = [prefix[min(i, len(prefix)-1)] - (prefix[i-n] if i >= n else 0)
                  for i in range(len(prefix) + n - 1)]
        if n in sizes:
            tails[n] = [k / factorial for k in accumulate(counts[:len(counts)//2])]
    return tails


def order(values):
    """Bit masks of strict inequalities between all pairs of lines."""
    greater = less = 0
    for i, x in enumerate(values):
        gt = lt = 0
        for y in values[:i]:
            gt = (gt << 1) | (x > y)
            lt = (lt << 1) | (x < y)
        greater = (greater << i) | gt
        less = (less << i) | lt
    return greater, less


def options(lengths, n):
    if len(lengths) == n:
        return [(None, order(lengths))]
    return [(i, order(lengths[:i] + lengths[i+1:])) for i in range(n+1)]


def search_size(n, counts):
    return counts[n] + n * counts[n-1] + (n+1) * counts[n+1]


def candidates(left, right):
    def counts(rows):
        return Counter(len(v) for v in rows.values() if 8 <= len(v) <= MAX_LINES)
    a, b = counts(left), counts(right)
    sizes = {min(n, m) for n in a for m in b if abs(n-m) <= 1}
    tails = inversion_tails(sizes)
    choices = {}
    for n in sorted(sizes):
        pairs = n * (n-1) // 2
        for u, v in [(n, n), (n+1, n), (n, n+1)]:
            if not a[u] or not b[v]:
                continue
            trials = max(search_size(u, b), search_size(v, a))
            targets = {key: options(lengths, n) for key, lengths in right.items() if len(lengths) == v}
            for i, x in left.items():
                if len(x) != u:
                    continue
                lopts = options(x, n)
                for j, ropts in targets.items():
                    best, skips = -1, []
                    for li, (lg, ll) in lopts:
                        for ri, (rg, rl) in ropts:
                            same = (lg & rg).bit_count() + (ll & rl).bit_count()
                            if same > best:
                                best, skips = same, [(li, ri)]
                            elif same == best:
                                skips.append((li, ri))
                    # Treat ties as failures. Random tie-breaking could only add agreements.
                    errors = pairs - best
                    if errors >= len(tails[n]):
                        continue
                    bound = min(1., max(1e-300, tails[n][errors]) * trials)
                    choices[i, j] = {"bound": bound, "comparisons": pairs, "agree": best, "trials": trials,
                                     "skip_left": skips[0][0] if len(skips) == 1 else None,
                                     "skip_right": skips[0][1] if len(skips) == 1 else None, "best_offsets": len(skips)}
    return choices


def retrieve(source, target):
    left, right = profiles(source), profiles(target)
    evidence = candidates(left, right)
    scores = {key: (-log10(row["bound"]), row["agree"]) for key, row in evidence.items()}
    forward = rank(scores)
    reverse = rank({(j, i): score for (i, j), score in scores.items()})
    matches, reasons = [], {}
    for i, lengths in sorted(left.items()):
        if not 8 <= len(lengths) <= MAX_LINES:
            reasons[i] = "length"
            continue
        if i not in forward or forward[i][0][0] < 2:
            reasons[i] = "insufficient"
            continue
        score, j, _ = forward[i][0]
        rival = max([0.] + [s for opts in (forward[i], reverse[j]) for s, _, _ in opts[1:]])
        if reverse[j][0][1] != i or score - rival < 1:
            reasons[i] = "ambiguous"
            continue
        matches.append({"left": i, "right": j, **evidence[i, j], "log_margin": round(score - rival, 6)})
    return {"version": "5.4", "matches": matches, "held_left": reasons,
            "held_right": sorted(set(right) - {m["right"] for m in matches})}
