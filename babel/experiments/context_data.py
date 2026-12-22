"""Separate paired context, blinded diagnostics and scoring keys by book."""
import json
import random

from babel.chain.cross_language import line_length
from babel.experiments import cross_data, short_data
from babel.experiments.chain_data import RESULTS, ROOT, digest, verified_books
from babel.experiments.witness_data import DEV, FIT, NAMES

CACHE = ROOT / ".cache/v60"
OUTPUT = ROOT / "results/v60"
SEED = {"dev": 600, "cs-tl": 601, "da-et": 602}
FINAL = ("cs-tl", "da-et")
BOOKS = dict(zip(FINAL, (short_data.BOOKS[k] for k in short_data.FINAL), strict=True))
EDITIONS = {
    "cs-tl": [("CzeBKR", "3f79eedd31ab3e2958951ea56a181cf2657c98a6e34d575af06c9c95081b9a7c"),
              ("TagAngBiblia", "d171f5d70731e21343d005af77596a1f876cfa39d2ce7517224c0d005e7f69d4")],
    "da-et": [("DaOT1871NT1907", "6dc1aad64a46223cf5628b2d1ecdd44701a126df8f114a486055e2c1be621ab9"),
              ("Est", "ffdbddf2b6353815e6f9ae1d2530a12a8c91f6094ac1af38f76123104d5f75fb")],
}
CASES = ("clean", "swap", "wrong", "random")
METHODS = ("v59", "local", "unordered", "v60")


def cli(action):
    short_data.cli(action, SEED)


def collect(info, books, dev):
    chapters = {}
    for book in verified_books(info, cross_data.CACHE):
        name = book["book" if dev else "name"]
        if name not in books:
            continue
        for ch in book["chapters"]:
            key = name, int(ch["chapter"])
            if key in chapters:
                raise ValueError("duplicate chapter")
            lines = chapters[key] = {}
            for v in ch["verses"]:
                n = int(v["number" if dev else "verse"])
                if n in lines:
                    raise ValueError("duplicate verse")
                if n <= 18 and line_length(v["text"]):
                    lines[n] = v["text"]
    if {name for name, _ in chapters} != set(books):
        raise ValueError("incomplete source")
    return chapters


def prepare(phase):
    prepare_study(phase, CACHE, SEED, EDITIONS, BOOKS)


def prepare_study(phase, cache, seeds, sources, groups, cases=CASES, extra_case=None, second_books=(),
                  eligible=None, normalize_line=None, third_books=()):
    dev = phase == "dev"
    if dev:
        meta = json.loads((RESULTS / "latin-meta.json").read_text())
        editions = [meta[k] for k in ("english", "latin")]
        fit, test = FIT, DEV
    else:
        editions = [{"url": cross_data.PIN + name + ".json", "sha256": sha} for name, sha in sources[phase]]
        fit, test = [NAMES[k] for k in FIT], groups[phase]
    books = fit + list(second_books) + list(third_books) + test
    if len(set(books)) != len(books):
        raise ValueError("overlapping books")
    left, right = [collect(e, books, dev) for e in editions]
    if normalize_line:
        for side in (left, right):
            for chapter in side.values():
                for n, line in chapter.items():
                    chapter[n] = normalize_line(line)
                    if not chapter[n]:
                        raise ValueError("empty normalized line")
    keys = sorted(left.keys() & right.keys(), key=lambda k: (books.index(k[0]), k[1]))
    train, secondary, third, pairs = [], [], [], []
    for key in keys:
        a, b = left[key], right[key]
        if key[0] not in test:
            rows = train if key[0] in fit else secondary if key[0] in second_books else third
            rows.extend([[a[n], b[n]] for n in range(1, 13) if n in a and n in b])
        elif all(n in a and n in b for n in range(1, 19)):
            pairs.append([[side[n] for n in range(1, 19)] for side in (a, b)])
    if eligible is not None:
        pairs = [(x, y) for x, y in pairs if eligible(y)]
    write_study(cache / phase, seeds[phase], train, pairs, cases, extra_case,
                secondary if second_books else None, third if third_books else None)


def write_study(folder, seed, train, pairs, cases, extra_case, secondary, third, *, works=None, fourth=None, fifth=None, articles=None):
    """Shuffle experiments together while keeping provenance and answers in the scoring key."""
    if not pairs:
        raise ValueError("no common chapters with text in all 18 verses")
    rng = random.Random(seed)
    events = []
    for i, (x, y) in enumerate(pairs):
        for case in cases:
            pos, near = None, False
            target = y.copy()
            if case == "swap":
                pos = rng.randrange(12, 17)
                lengths = list(map(line_length, y[pos:pos+2]))
                near = min(lengths) >= .8 * max(lengths)
                target[pos], target[pos+1] = target[pos+1], target[pos]
            elif case == "wrong":
                target = pairs[(i+1) % len(pairs)][1]
            elif case == "rotate":
                target = y[:12] + y[14:] + y[12:14]
            elif case == "random":
                first, last = y[:12], y[12:]
                rng.shuffle(first)
                rng.shuffle(last)
                target = first + last
            elif case != "clean":
                if extra_case is None:
                    raise ValueError("unknown condition")
                target, pos = extra_case(case, y, rng)
            events.append(([x, target], [case, pos, near], i))
    rng.shuffle(events)
    public, key, indices = zip(*events, strict=True)
    inputs = {"parallel": train, "pairs": public}
    if secondary is not None:
        inputs["secondary"] = secondary
    if third is not None:
        inputs["third"] = third
    if fourth is not None:
        inputs["fourth"] = fourth
    if fifth is not None:
        inputs["fifth"] = fifth
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "inputs.json").write_text(json.dumps(inputs, ensure_ascii=False))
    answer = {"input": digest(inputs), "gold": key}
    if works is not None:
        if len(works) != len(pairs):
            raise ValueError("missing provenance")
        answer.update(works=works, indices=indices)
    if articles is not None:
        answer["articles"] = articles
    (folder / "key.json").write_text(json.dumps(answer))


def load(phase, cache=CACHE):
    return json.loads((cache / phase / "inputs.json").read_text())


def save(phase, name, value):
    short_data.save(phase, name, value, OUTPUT)


def read(phase, name):
    return short_data.read(phase, name, OUTPUT)


if __name__ == "__main__":
    cli(prepare)
