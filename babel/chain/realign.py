"""Locate related copies by shared bigrams, then align lines without semantic votes."""
from collections import Counter, defaultdict

from babel.discover import MISSING
from babel.restore import documents
from babel.robust.rowsim import lcs_score


def profile(rows):
    return {(a, b) for row in rows for a, b in zip(row, row[1:]) if a not in MISSING and b not in MISSING}


def rank(pairs):
    """Keep the best score and runner-up in each direction, including ties."""
    options = defaultdict(list)
    for (a, b), (score, shared) in pairs.items():
        options[a].append((score, b, shared))
    return {a: sorted(items, reverse=True)[:2] for a, items in options.items()}


def choose(options):
    if not options or options[0][0] < .38 or options[0][2] < 3:
        return None
    if len(options) > 1 and options[0][0] - options[1][0] < .1:
        return None
    return options[0][1]


def match_docs(left, right):
    index = defaultdict(set)
    lengths = {}
    for b, rows in right.items():
        grams = profile(rows)
        lengths[b] = len(grams)
        for pair in grams:
            index[pair].add(b)
    pairs = {}
    for a, rows in left.items():
        grams = profile(rows)
        hits = Counter(b for pair in grams for b in index.get(pair, ()))
        for b, count in hits.items():
            pairs[a, b] = (2 * count / (len(grams) + lengths[b]), count)
    forward = rank(pairs)
    reverse = rank({(b, a): info for (a, b), info in pairs.items()})
    for a in sorted(forward):
        b = choose(forward[a])
        if b is not None and choose(reverse[b]) == a:
            score, count = pairs[a, b]
            yield a, b, round(score, 6), count


def spans(rows):
    parts = {}
    for end in range(1, len(rows) + 1):
        for width in range(1, min(2, end) + 1):
            chunks = [tuple(w for w in row if w not in MISSING) for row in rows[end-width:end]]
            if all(chunks):
                words = sum(chunks, ())
                parts[end, width] = (words, Counter(words), chunks)
    return parts


def compare(a, b):
    if not a or not b:
        return None
    x, cx, xx = a
    y, cy, yy = b
    total = len(x) + len(y)
    minimum = max(2, .34 * total)
    if min(len(x), len(y)) < minimum or sum((cx & cy).values()) < minimum:
        return None
    if any(cy.keys().isdisjoint(row) for row in xx) or any(cx.keys().isdisjoint(row) for row in yy):
        return None
    shared = int(lcs_score(x, y, lambda u, v: u == v))
    if shared < minimum:
        return None
    return 4 * shared - total, shared, round(2 * shared / total, 6)


def align_rows(left, right):
    """Trace *all* best paths. Return only links invariant across them."""
    n, m = len(left), len(right)
    a, b = spans(left), spans(right)
    scores = [[0] * (m + 1) for _ in range(n + 1)]
    paths = {}
    for i in range(n + 1):
        for j in range(m + 1):
            if not (i or j):
                continue
            choices = []
            if i:
                choices.append((scores[i-1][j], i-1, j, ()))
            if j:
                choices.append((scores[i][j-1], i, j-1, ()))
            for u, v, kind in ((1, 1, "same"), (1, 2, "split"), (2, 1, "join")):
                info = compare(a.get((i, u)), b.get((j, v)))
                if info:
                    points, shared, dice = info
                    edge = (i-u, i, j-v, j, kind, shared, dice)
                    choices.append((scores[i-u][j-v] + points - 2 * (u + v - 2), i-u, j-v, (edge,)))
            if i >= 2 and j >= 2:
                first = compare(a.get((i-1, 1)), b.get((j, 1)))
                second = compare(a.get((i, 1)), b.get((j-1, 1)))
                if first and second:
                    edges = ((i-2, i-1, j-1, j, "swap", *first[1:]), (i-1, i, j-2, j-1, "swap", *second[1:]))
                    choices.append((scores[i-2][j-2] + first[0] + second[0] - 1, i-2, j-2, edges))
            best = max(item[0] for item in choices)
            scores[i][j] = best
            paths[i, j] = [item[1:] for item in choices if item[0] == best]

    possible = defaultdict(set)
    pending, seen = [(n, m)], set()
    while pending:
        i, j = pending.pop()
        if (i, j) in seen:
            continue
        seen.add((i, j))
        for p, q, edges in paths.get((i, j), []):
            pending.append((p, q))
            if not edges:
                for k in range(p, i):
                    possible[k].add(None)
            for edge in edges:
                for k in range(edge[0], edge[1]):
                    possible[k].add(edge)
    links = []
    for k in range(n):
        if len(possible[k]) != 1:
            continue
        edge = next(iter(possible[k]))
        if edge is None or k != edge[0]:
            continue
        start, end, lo, hi, kind, shared, dice = edge
        links.append({"left": list(range(start, end)), "right": list(range(lo, hi)),
                      "kind": kind, "shared": shared, "dice": dice})
    return links


def realign(source, copy):
    left, right = dict(documents(source)), dict(documents(copy))
    matches = []
    for a, b, score, count in match_docs(left, right):
        links = align_rows(left[a], right[b])
        if not links:
            continue
        record = {"left": a, "right": b, "dice": score, "shared_bigrams": count, "links": links}
        for side, rows in (("left", left[a]), ("right", right[b])):
            used = {i for link in links for i in link[side]}
            record["held_" + side] = sorted(set(range(len(rows))) - used)
        matches.append(record)
    return {"version": "5.3", "matches": matches,
            "held_left": sorted(set(left) - {r["left"] for r in matches}),
            "held_right": sorted(set(right) - {r["right"] for r in matches})}
