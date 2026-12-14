"""Run without importing any scorer. Archive predictions before opening evaluation keys."""
import argparse
import gc
import json
import time
import tracemalloc

from babel.chain import run
from babel.experiments.chain_data import CACHE, datasets, digest
from babel.transfer import transfer


def predict(name, src, dst, method):
    gc.collect()
    tracemalloc.start()
    start = time.perf_counter()
    if method == "v44":
        result = transfer(src, dst) if src else {"matches": []}
    else:
        result = run(dst, src)
    seconds = time.perf_counter() - start
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    print(name, method, round(seconds, 2), peak // 1048576, len(result.get("dictionary", result.get("matches", []))), flush=True)
    return {"seconds": round(seconds, 4), "peak_bytes": peak, "prediction": result, "hash": digest(result)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["dev", "final"])
    args = ap.parse_args()
    folder = CACHE / args.phase
    folder.mkdir(exist_ok=True, parents=True)
    for name, src, dst in datasets(args.phase == "final"):
        path = folder / (name + ".json")
        data = {"input": digest([src, dst])}
        if path.exists() and args.phase == "final":
            if json.loads(path.read_text())["input"] != data["input"]:
                raise ValueError("different locked final input")
            continue
        for method in ("v44", "v5"):
            data[method] = predict(name, src, dst, method)
        path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
