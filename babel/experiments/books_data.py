"""Build non-overlapping windows of OPUS Books (Farkas / Tiedemann, 2012)."""
import hashlib
import urllib.request
from collections import defaultdict
from functools import partial
from zipfile import ZipFile

from babel.experiments import boundary_data, confirm_data, context_data, lexical_data, short_data
from babel.experiments.chain_data import ROOT

CACHE = ROOT / ".cache/v72"
OUTPUT = ROOT / "results/v72"
URL = "https://object.pouta.csc.fi/OPUS-Books/v1/moses/"
JANE = "Bronte_Charlotte-Jane_Eyre"
TOM = "Twain_Mark-Tom_Sawyer"
ANNA = "Tolstoy_Leo-Anna_Karenina_vol1"
DUMAS = "Dumas_Alexandre-Trois_Mousquetaires"
VERNE = "Verne_Jules-20000_lieues_sous_les_mers"
REFERENCES = {"en-de": (JANE, TOM, ANNA), "en-nl": (TOM, DUMAS, VERNE),
              "en-es": (JANE, DUMAS, ANNA), "en-fr": (JANE, DUMAS, VERNE)}
EXCLUDED = {book for group in REFERENCES.values() for book in group} | {ANNA[:-1]+"2"}
FINAL = tuple(REFERENCES)
SUPPLEMENT = "ru-no"
SEED = {p: i for i, p in enumerate(("dev", *FINAL, SUPPLEMENT), 720)}
HASHES = {
    "en-de": "556f5f2d9a954ee84bfd617e7648ed526312233d55b7bfd4d99cb3adbb5c75a3",
    "en-nl": "91e1551a04bdb992c9063e76d4d42f052b4dd385f84a88b2dd68be84ab86e3dd",
    "en-es": "81917fa2df54b0472434d9eae7d1dc54556d5d0bf6ea265ac5a9edb30e7acfc2",
    "en-fr": "3b9eade0b11d6cc280502cbe52908ec476d9faa3bb589e70cf3ee1e44fcfc473",
}
EDITIONS = {SUPPLEMENT: [
    ("RusSynodal", "5fbf2ff04f3e87d0cc9ee465fd276f3a8727b4688cdbd8988b99312566b4978e"),
    ("Norsk", "9c3ed3d9ec651937895f0d2a903932b5807071683402dde1c45f27ccf4e1fccb")]}
BOOKS = {SUPPLEMENT: [b for group in confirm_data.BOOKS.values() for b in group]}


def cli(action):
    short_data.cli(action, SEED)


def load(phase):
    return context_data.load(phase, CACHE)


def read(phase, name):
    return short_data.read(phase, name, OUTPUT)


def save(phase, name, data):
    short_data.save(phase, name, data, OUTPUT)


def archive(phase):
    name = "-".join(sorted(phase.split("-"))) + ".txt.zip"
    return verified_archive(CACHE, URL, name, HASHES[phase])


def verified_archive(cache, url, name, expected):
    path = cache / name
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url + name, timeout=120) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("OPUS download mismatch")
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("OPUS archive mismatch")
    return path


def works(phase, *, ids_only=False):
    path = archive(phase)
    stem = "Books." + path.name.removesuffix(".txt.zip") + "."
    result = defaultdict(list)
    with ZipFile(path) as z:
        ids = z.read(stem+"ids").decode().split("\n")
        if ids[-1] == "":
            ids.pop()
        names = []
        for line in ids:
            a, b, _, _ = line.split("\t")
            if a[3:] != b[3:] or not a.endswith(".xml.gz"):
                raise ValueError("inconsistent work identifiers")
            names.append(a[3:-7])
        if ids_only:
            return set(names)
        left, right = [z.read(stem+lang).decode().removesuffix("\n").split("\n") for lang in phase.split("-")]
        for title, x, y in zip(names, left, right, strict=True):
            result[title].append([lexical_data.plain(x), lexical_data.plain(y)])
    return dict(result)


def usable(row):
    return all(1 <= len(line.split()) <= 80 for line in row)


def windows(rows):
    count = 0
    for start in range(0, len(rows)-17, 18):
        block = rows[start:start+18]
        if not all(map(usable, block)):
            continue
        left, right = map(list, zip(*block, strict=True))
        if boundary_data.eligible(right):
            yield left, right
            count += 1
            if count == 60:
                break


def prepare(phase):
    if phase not in FINAL:
        third = ["Ps", "Isa", "Jer"] if phase == "dev" else ["Psalms", "Luke", "John", "Acts"]
        lexical_data.prepare_unmarked(phase, CACHE, SEED, EDITIONS, BOOKS, third_books=third)
        return
    excluded = EXCLUDED.copy()
    for previous in FINAL[:FINAL.index(phase)]:
        excluded.update(works(previous, ids_only=True))
    data = works(phase)
    train, second, third = [[r for r in data[name] if usable(r)][:2400] for name in REFERENCES[phase]]
    pairs, titles = [], []
    for title in sorted(data.keys()-excluded):
        for pair in windows(data[title]):
            pairs.append(pair)
            titles.append(title)
    change = partial(boundary_data.change, fractions=(4, 5, 6, 7))
    context_data.write_study(CACHE/phase, SEED[phase], train, pairs, boundary_data.CASES, change,
                             second, third, works=titles)
    print(phase, len(set(titles)), len(titles))


if __name__ == "__main__":
    cli(prepare)
