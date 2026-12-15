"""Keep the exact gold permutation in the key, never in the prediction input."""
from babel.experiments import block_data, context_data, short_data
from babel.experiments.chain_data import ROOT

CACHE = ROOT / ".cache/v64"
OUTPUT = ROOT / "results/v64"
SEED = {"dev": 640, "sr-tpi": 641, "nn-eo": 642}
FINAL = ("sr-tpi", "nn-eo")
BOOKS = {phase: [name for name in group if name != "Leviticus" or phase != "nn-eo"]
         for phase, group in zip(FINAL, block_data.BOOKS.values(), strict=True)}
EDITIONS = {
    "sr-tpi": [("SrKDEkavski", "3233649810a5b9fed61249a03c87178bae255ed536c84d4fad40beddc868f025"),
               ("TpiKJPB", "14e2989292dba384a7191938f72591d6ec34b86cb89d2d5c6853fbadcec6e623")],
    "nn-eo": [("NorSMB", "a0678c7b88790e9dec03195ff34068ead44d4483e767d8d50e96bce2cd08a737"),
              ("Esperanto", "c73b0dcf5b310563d528153b5164eaaa0db3ba7c50d8401a2832116e052a326b")],
}


def change(case, y, rng):
    if case != "disorder":
        return block_data.change(case, y, rng)
    order = rng.choice(block_data.DISORDER)
    return y[:12] + [y[12+j] for j in order], [12+j for j in order]


def cli(action):
    short_data.cli(action, SEED)


def load(phase):
    return context_data.load(phase, CACHE)


def read(phase, name):
    return short_data.read(phase, name, OUTPUT)


def save(phase, name, data):
    short_data.save(phase, name, data, OUTPUT)


def prepare(phase):
    context_data.prepare_study(phase, CACHE, SEED, EDITIONS, BOOKS, block_data.CASES, extra_case=change)


if __name__ == "__main__":
    cli(prepare)
