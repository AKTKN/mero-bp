#!/usr/bin/env python3
"""Run a bounded local integration pilot from already verified schema-4 locks."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True, help="Work root from validate.py")
    parser.add_argument(
        "--output", type=Path, required=True, help="Dedicated local pilot directory"
    )
    parser.add_argument("--code", choices=("bb144", "bb70", "gb102"), required=True)
    parser.add_argument(
        "--p", help="Exact decimal rate from the manifest; omit for all rates of this code"
    )
    parser.add_argument("--shots", type=int, default=256)
    parser.add_argument("--cpus", type=int, choices=(1, 2), default=2)
    parser.add_argument(
        "--memory-limit", default="2GiB", help="Local native execution memory limit"
    )
    args = parser.parse_args()
    if not 1 <= args.shots <= 256:
        parser.error("the local validation pilot accepts 1 to 256 shots per physical point")
    from generate import BENCHMARK, load_json
    from qec_decoder_sim.campaign import load_campaign_lock, run_campaign
    from validate import write_runtime

    manifest = load_json(BENCHMARK / "experiment_manifest.json")
    points = [p for p in manifest["points"] if p["code"] == args.code and args.p in (None, p["p"])]
    if not points:
        parser.error("unknown code/rate in the experiment manifest")
    locks = [
        args.prepared
        / args.code
        / Path(point["config"]).name.removesuffix(".v4.yaml")
        / "catalog/benchmark.lock.json"
        for point in points
    ]
    if absent := [str(path) for path in locks if not path.is_file()]:
        parser.error(f"validate these locks first: {', '.join(absent)}")
    out = args.output.resolve()
    # A unique directory for this code protects existing accepted results.
    case_root = out / args.code
    if case_root.exists() or (out / "dataset.json").exists():
        parser.error("choose a fresh local validation directory outside existing datasets")
    work = out / "runtime"
    work.mkdir(parents=True, exist_ok=True)
    runtime = write_runtime(work / f"{args.code}.yaml", case_root, args.cpus, args.memory_limit)
    for path, point in zip(locks, points, strict=True):
        plan = load_campaign_lock(path)
        if plan.name != point["dataset"]:
            raise ValueError("Prepared lock dataset name differs from manifest")
        for shard in plan.points:
            result = run_campaign(
                plan,
                runtime=runtime,
                shard=shard["point_store_id"],
                max_shots=args.shots,
            )
            if not result.complete or result.decoder_rows != 4 * args.shots:
                raise RuntimeError(
                    f"Incomplete pilot for {point['code']} {point['p']} {shard['source']}"
                )
            print(
                f"{point['code']} {point['p']} {shard['source']}: {args.shots} shots, "
                f"{result.decoder_rows} decoder rows",
                flush=True,
            )


if __name__ == "__main__":
    for variable in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "RAYON_NUM_THREADS",
    ):
        os.environ[variable] = "1"
    main()
