"""Linux worker and reducer for BABEL's development benchmark."""
import argparse
import json
import os
import platform
import resource
import time
from datetime import datetime
from pathlib import Path

from babel.experiments.run import DEV_SEEDS, FAMILIES, conditions, run_one

SHARDS = tuple(DEV_SEEDS[:4])
NAMES = ["serial", *(f"seed-{s}" for s in SHARDS)]


def tasks(seeds):
    return [(*c, family, seed) for seed in seeds for c in conditions()
            if c[0] == "E1_main" and c[1] in ("levelA", "levelB", "levelC")
            for family in FAMILIES]


def worker(name):
    seeds = SHARDS if name == "serial" else [int(name.split("-")[1])]
    start = time.time()
    clock = time.perf_counter()
    cpu = time.process_time()
    results = [run_one(task) for task in tasks(seeds)]
    cpu = time.process_time() - cpu
    elapsed = time.perf_counter() - clock
    return dict(name=name, revision=os.getenv("GITHUB_SHA"), python=platform.python_version(),
                start_unix=start, elapsed_s=elapsed, cpu_s=cpu, cpu_pct=100 * cpu / elapsed,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                results=results)


def verified_results(record, seeds):
    rows = record["results"]
    expected = [(c[0], c[1], c[2], c[3], c[5], c[6]) for c in tasks(seeds)]
    keys = [tuple(r[k] for k in ("experiment", "label", "level", "config", "family", "seed")) for r in rows]
    if not expected or keys != expected or not all(r["ok"] for r in rows):
        raise ValueError(f"Invalid or incomplete results in {record['name']}")
    return [(r["digest"], r["metrics"]) for r in rows]


def queue_times(jobs):
    waits = {}
    for job in jobs:
        if job["name"] in NAMES:
            start = datetime.fromisoformat(job["started_at"])
            created = datetime.fromisoformat(job["created_at"])
            waits[job["name"]] = (start - created).total_seconds()
    return waits


def compare(records, waits):
    if [r["name"] for r in records] != NAMES or len({(r["revision"], r["python"]) for r in records}) != 1:
        raise ValueError("Worker identity, revision or Python mismatch")
    serial, *parts = records
    baseline = verified_results(serial, SHARDS)
    parallel = [row for part, seed in zip(parts, SHARDS, strict=True) for row in verified_results(part, [seed])]
    if baseline != parallel:
        raise ValueError("BABEL predictions or metrics differ")
    starts = [r["start_unix"] for r in parts]
    ends = [r["start_unix"] + r["elapsed_s"] for r in parts]
    span = max(ends) - min(starts)
    metrics = [{k: v for k, v in r.items() if k != "results"} | {"queue_s": waits[r["name"]]} for r in records]
    return dict(matched=len(baseline), serial_s=serial["elapsed_s"], parallel_span_s=span,
                speedup=serial["elapsed_s"] / span, four_way_overlap_s=max(0, min(ends) - max(starts)),
                parallel_peak_sum_upper_mib=sum(r["peak_rss_mib"] for r in parts), workers=metrics)


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=[*NAMES, "summary"])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    root = args.directory
    root.mkdir(parents=True, exist_ok=True)
    if args.job != "summary":
        record = worker(args.job)
        save(root / f"{args.job}.json", record)
        print({k: v for k, v in record.items() if k != "results"})
        if not all(r["ok"] for r in record["results"]):
            raise SystemExit("BABEL task failed")
        return
    records = [json.loads((root / f"{name}.json").read_text()) for name in NAMES]
    waits = queue_times(json.loads((root / "jobs.json").read_text())["jobs"])
    summary = compare(records, waits)
    save(root / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as out:
            print("### NEXUS\n\u0060\u0060\u0060json", json.dumps(summary, indent=2), "\u0060\u0060\u0060", sep="\n", file=out)


if __name__ == "__main__":
    main()
