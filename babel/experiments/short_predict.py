"""Lock all arms before reading any keys."""
import copy
import random

from babel.chain.recheck import review
from babel.chain.recurrence import extend, similarity
from babel.chain.short_review import ShortReview
from babel.experiments.chain_data import digest
from babel.experiments.recheck_data import CASES
from babel.experiments.short_data import SEED, cli, load, save


def swap(matches, left, rng):
    remaining = {r["left"]: r["right"] for r in matches}
    rows = remaining.copy()
    for _ in range(15 * len(matches) // 200):
        a = rng.choice(sorted(remaining))
        x = remaining.pop(a)
        b = max(remaining, key=lambda k: (similarity(left[a][0], left[k][0]), k))
        rows[a], rows[b] = remaining.pop(b), x
    return [{"left": a, "right": b} for a, b in rows.items()]


def predict(phase):
    data = load(phase)
    initial = data["first-L"], data["first-R"]
    fresh = data["next-L"], data["next-R"]
    matches = [{k: r[k] for k in ("left", "right")} for r in extend(*initial)["matches"]]
    engine = ShortReview(initial)
    locked = {"input": digest(data)}
    rng = random.Random(SEED[phase])
    for case in CASES if phase != "ja-es" else ("natural",):
        extra, prior = fresh, matches
        if case == "stress":
            prior = swap(matches, engine.left, rng)
        elif case.startswith("shuffle"):
            extra = fresh[0], copy.deepcopy(fresh[1])
            for doc in extra[1]["documents"]:
                rng.shuffle(doc["sentences"])
        elif case == "replay":
            extra = tuple({"documents": [{"id": d["id"], "sentences": d["sentences"][:6]}
                                          for d in side["documents"]]} for side in initial)
        elif case == "missing":
            extra = ({"documents": []},) * 2
        entry = locked[case] = {"prior": prior, "extra": digest(extra)}
        old = review(initial, extra, prior)
        if old["batch_ready"] or any(h["before"] != h["after"] for h in old["history"]):
            raise ValueError("unexpected v5.6 changes on short continuations")
        entry["v56"] = {"matches": old["matches"]}
        for method in ("length", "v57"):
            state = engine.run(extra, prior, repeats=method == "v57")
            entry[method] = state if method == "v57" and case in ("natural", "stress") else {"matches": state["matches"]}
        print(phase, case, len(entry["v57"]["matches"]), flush=True)
    save(phase, "predictions", locked)


if __name__ == "__main__":
    cli(predict)
