"""Create blinded cases by exchanging two contiguous blocks at three cut points."""
from itertools import combinations, permutations

from babel.experiments import context_data, short_data
from babel.experiments.chain_data import ROOT

CACHE = ROOT / ".cache/v63"
OUTPUT = ROOT / "results/v63"
SEED = {"dev": 630, "lv-el": 631, "he-hy": 632}
FINAL = ("lv-el", "he-hy")
BOOKS = dict(zip(FINAL, context_data.BOOKS.values(), strict=True))
CASES = (*context_data.CASES, "rotate", "block", "disorder")
METHODS = ("v62", "restricted", "v63", "guarded")
EDITIONS = {
    "lv-el": [("LvGluck8", "b781bdfbb7e3d205af4e16b7afee5d287100845c4d13a823c57b455fbb7fe03b"),
              ("GreVamvas", "2f72c1e19619237b972d97429b3af91dbdf5b0a8b5187afdf0cec2eb521a9063")],
    "he-hy": [("HebModern", "26e9d2fec738239d7beac5ad68c941e592c166f44b5b439e3edef6064948ece8"),
              ("ArmEastern", "f65e78513497320d33a762a54e0a274dc0690f3126b691ede898743cd7fd0a17")],
}
BASE = tuple(range(6))
MOVES = {BASE[:a]+BASE[b:c]+BASE[a:b]+BASE[c:]: (12+a, c-a, b-a) for a, b, c in combinations(range(7), 3)}
BLOCKS = [p for p, code in MOVES.items() if code[1] >= 3 and code != (12, 6, 2)]
DISORDER = [p for p in permutations(BASE) if p != BASE and p not in MOVES]


def change(case, y, rng):
    order = rng.choice({"block": BLOCKS, "disorder": DISORDER}[case])
    return y[:12] + [y[12+i] for i in order], MOVES.get(order)


def cli(action):
    short_data.cli(action, SEED)


def load(phase):
    return context_data.load(phase, CACHE)


def read(phase, name):
    return short_data.read(phase, name, OUTPUT)


def save(phase, name, data):
    short_data.save(phase, name, data, OUTPUT)


def prepare(phase):
    context_data.prepare_study(phase, CACHE, SEED, EDITIONS, BOOKS, CASES, extra_case=change)


if __name__ == "__main__":
    cli(prepare)
