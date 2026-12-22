"""Separate Global Voices articles across language panels and evidence sources."""
import hashlib
from functools import partial
from xml.etree import ElementTree
from zipfile import ZipFile

from babel.experiments import boundary_data, context_data, lexical_data, short_data
from babel.experiments.books_data import verified_archive
from babel.experiments.chain_data import ROOT

CACHE = ROOT/".cache/v73"
OUTPUT = ROOT/"results/v73"
URL = "https://object.pouta.csc.fi/OPUS-GlobalVoices/v2018q4/moses/"
FINAL = ("en-de", "en-fr", "en-es")
SEED = {p: i for i, p in enumerate(("en-it", *FINAL), 730)}
HASHES = {
    "en-de": "54617c1d134f7775d598066ebd25a5968217807288ac5b457c94bedf8c87d704",
    "en-it": "44fbeb026eb2d36c9b294f3700d33b67d4dedf6eb552858202c9b75842cabc41",
    "en-fr": "abea68d59b79ab2882015747f6a4fd403d374f4d46b3f314b2a93e02d189ab14",
    "en-es": "bfc160f021af8c667182cc7425ccabfab34b29943e4d02ebe21b6bf229f8d642",
}
ORDER = tuple(HASHES)
HASHES["en-ru"] = "4bd4960fb71e63323ab80362de3c7079c8770785aa6b972deda268571ecc3565"


def cli(action):
    short_data.cli(action, SEED)


def load(phase):
    return context_data.load(phase, CACHE)


def stage(phase):
    return "dev" if phase == "en-it" else phase


def read(phase, name):
    return short_data.read(stage(phase), name, OUTPUT)


def save(phase, name, value):
    short_data.save(stage(phase), name, value, OUTPUT)


def metadata(xml, phase):
    if phase in ("en-fr", "en-es") and xml.rstrip().endswith(b"</linkGrp>"):
        xml += b"</cesAlign>"
    root = ElementTree.fromstring(xml)
    for group in root:
        a, b = group.attrib["fromDoc"], group.attrib["toDoc"]
        if b.startswith("en/"):
            a, b = b, a
        if not a.startswith("en/") or not b.startswith(phase[3:]+"/"):
            raise ValueError("unexpected language")
        yield a, b, len(group)


def articles(phase, *, ids_only=False):
    pair = "-".join(sorted(phase.split("-")))
    path = verified_archive(CACHE, URL, pair+".txt.zip", HASHES[phase])
    stem = "GlobalVoices."+pair+"."
    with ZipFile(path) as z:
        groups = metadata(z.read(stem+"xml"), phase)
        if ids_only:
            return {a for a, _, _ in groups}
        left, right = [z.read(stem+lang).decode().removesuffix("\n").split("\n") for lang in phase.split("-")]
        records = {}
        seen = set()
        start = 0
        for a, b, count in groups:
            end = start + count
            if end >= min(len(left), len(right)) or left[end] or right[end]:
                raise ValueError("article separator mismatch")
            if a not in records and b not in seen:
                records[a] = (start, end)
                seen.add(b)
            start = end+1
        if start != len(left) or start != len(right):
            raise ValueError("unassigned rows")
    return records, left, right


def identifier(name):
    return hashlib.sha256(name.encode()).hexdigest()


def split(records, left, right, limit, *, sizes=(2400, 2400, 2400, 4800), labels="ABCD"):
    panels, ids = [], {}
    names = iter(sorted(records, key=identifier))
    for label, size in zip(labels, sizes, strict=True):
        rows = []
        ids[label] = []
        for name in names:
            ids[label].append(identifier(name))
            for i in range(*records[name]):
                row = [lexical_data.plain(side[i]) for side in (left, right)]
                if all(1 <= len(s.split()) <= 80 for s in row):
                    rows.append(row)
                    if len(rows) == size:
                        break
            if len(rows) == size:
                break
        if len(rows) != size:
            raise ValueError("insufficient reference articles")
        panels.append(rows)
    pairs = []
    ids["test"] = []
    for name in names:
        i, end = records[name]
        if end-i < 18:
            continue
        x, y = [[lexical_data.plain(s) for s in side[i:i+18]] for side in (left, right)]
        if all(1 <= len(s.split()) <= 80 for s in x+y) and boundary_data.eligible(y):
            pairs.append((x, y))
            ids["test"].append(identifier(name))
            if len(pairs) == limit:
                break
    if len(pairs) < 2:
        raise ValueError("insufficient evaluation articles")
    return panels, pairs, ids


def prepare(phase, *, previous=(), cache=CACHE, seeds=SEED, limit=None, order=ORDER, fifth=False):
    excluded = set()
    for other in order[:order.index(phase)]:
        excluded.update(articles(other, ids_only=True))
    records, left, right = articles(phase)
    available = {k: v for k, v in records.items() if k not in excluded and identifier(k) not in previous}
    config = dict(sizes=(2400, 2400, 2400, 4800, 4800), labels="ABCDE") if fifth else {}
    panels, pairs, ids = split(available, left, right, limit or (540 if phase in FINAL else 120), **config)
    if limit and len(pairs) != limit:
        raise ValueError("insufficient new articles")
    a, b, c, d = panels[:4]
    change = partial(boundary_data.change, fractions=(4, 5, 6, 7))
    context_data.write_study(cache/phase, seeds[phase], a, pairs, boundary_data.CASES, change, b, c,
                             fourth=d, fifth=panels[4] if fifth else None, articles=ids)
    print(phase, {k: len(v) for k, v in ids.items()})


if __name__ == "__main__":
    cli(prepare)
