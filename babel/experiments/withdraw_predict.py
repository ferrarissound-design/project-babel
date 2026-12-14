"""Make all interventions and decisions without reading the scoring key."""
import copy
import json
import random

from babel.chain.recurrence import extend, similarity
from babel.chain.short_review import ShortReview
from babel.chain.withdrawal import abstain
from babel.experiments.chain_data import digest
from babel.experiments.withdraw_data import CACHE, CASES, SEED, cli, load, save, subset


def remove_partners(data, matches, left, rng):
    remaining = {r["left"]: r["right"] for r in matches}
    excluded = {"L": set(), "R": set()}
    rows = []
    for _ in range(15 * len(matches) // 100):
        a = rng.choice(sorted(remaining))
        excluded["R"].add(remaining.pop(a))
        b = max(remaining, key=lambda k: (similarity(left[a][0], left[k][0]), k))
        excluded["L"].add(b)
        rows.append({"left": a, "right": remaining.pop(b)})
    rows.extend({"left": a, "right": b} for a, b in remaining.items())
    return subset(data, excluded), rows


def blocks(data):
    return tuple(data["first-" + k] for k in "LR"), tuple(data["next-" + k] for k in "LR")


def control(case, initial, fresh, rng):
    if case == "missing":
        return ({"documents": []},) * 2
    if case == "replay":
        return tuple({"documents": [{"id": d["id"], "sentences": d["sentences"][:6]}
                                    for d in side["documents"]]} for side in initial)
    extra = fresh[0], copy.deepcopy(fresh[1])
    for doc in extra[1]["documents"]:
        lines = doc["sentences"]
        if case.startswith("shuffle"):
            rng.shuffle(lines)
        elif case == "damage" and lines:
            lines[rng.randrange(len(lines))] *= 3
    return extra


def predict(phase):
    data = load(phase)
    initial, fresh = blocks(data)
    rng = random.Random(SEED[phase])
    matches = extend(*initial)["matches"]
    base = ShortReview(initial)
    locked = {"input": digest(data)}
    for case in CASES if phase != "ja-es" else ("full",):
        engine, extra, prior = base, fresh, matches
        if case in ("absent", "partial"):
            if case == "partial":
                altered = json.loads((CACHE / phase / "partial.json").read_text())
                prior = extend(*blocks(altered)[0])["matches"]
            else:
                altered, prior = remove_partners(data, matches, base.left, rng)
            docs, extra = blocks(altered)
            engine = ShortReview(docs)
        elif case != "full":
            extra = control(case, initial, fresh, rng)
        baseline, tails, winner_count = engine.analyze(extra, prior)
        entry = locked[case] = {"input": digest([engine.initial, extra]),
                                "ids": [[d["id"] for d in side["documents"]] for side in engine.initial],
                                "v57": baseline["matches"], "ready": baseline["batch_ready"]}
        for method in ("mean", "v58"):
            state = abstain(baseline, tails, winner_count, mean_only=method == "mean")
            entry[method] = state["matches"]
        entry.update(withdrawal_ready=state["withdrawal_ready"], reciprocal_count=winner_count)
        entry["audits"] = [r for r in state["history"] if "audit" in r]
        print(phase, case, len(entry["v57"]), len(entry["v58"]), flush=True)
    save(phase, "predictions", locked)


if __name__ == "__main__":
    cli(predict)
