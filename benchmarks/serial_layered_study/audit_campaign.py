"""Cross-check both sample manifests, every archived rank and the fixed-core replays."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from analyze import digest, write_csv
from freeze import test_arms
from models import SEEDS
from protocol import controls

FROZEN = Path(__file__).with_name("frozen.json")


def require(expression, context):
    if not expression:
        raise ValueError(context)


def index_inputs(inputs, split):
    index = {}
    manifest = inputs / f"{split}-manifest.jsonl"
    for line in manifest.read_text().splitlines():
        entry = json.loads(line)
        name = entry.pop("file")
        path = inputs / split / name
        require(entry.pop("bytes") == path.stat().st_size, name)
        require(name not in index and name == path.name, name)
        require(entry["split"] == split and entry["root_seed"] == SEEDS[split], name)
        require(
            entry["truth_mismatches"] == 0 and entry["truth_rows_verified"] == entry["shots"], name
        )
        index[name] = (entry, digest(path))
    return index


def check(inputs, root):
    samples = {s: index_inputs(inputs, s) for s in ("dev", "test")}
    require(len(samples["dev"]) == 8 and len(samples["test"]) == 10, "incomplete input grid")
    for name, (dev, _) in samples["dev"].items():
        test, _ = samples["test"][name]
        for key in ("model_hash", "raw_dem_sha256", "circuit_sha256", "shape", "p", "basis"):
            require(dev[key] == test[key], f"{name}: different physics in Dev and Test")
        for key in ("sample_set_id", "data_sha256", "root_seed"):
            require(dev[key] != test[key], f"{name}: same sample identity across splits")
    frozen = json.loads(FROZEN.read_text())
    policy_digest = digest(FROZEN)
    release = json.loads((root / "cluster-meta/release.json").read_text())
    require(release["frozen"] == policy_digest, "wrong release policy")
    results = []
    for split, index in samples.items():
        groups = defaultdict(list)
        tables = root / "tables" / split
        n_parts = 1 if split == "dev" else 2
        for meta in json.loads((tables / "provenance.json").read_text()):
            groups[meta["input_sha256"]].append(meta)
        require(set(groups) == {v[1] for v in index.values()}, "missing or extra result")
        with (tables / "metrics.csv").open() as f:
            metrics = list(csv.DictReader(f))
        if split == "test":
            with (tables / "timing.csv").open() as f:
                clocks = list(csv.DictReader(f))
        for name, (model, sha) in sorted(index.items()):
            records = groups[sha]
            require(sorted(m["part"] for m in records) == list(range(n_parts)), name)
            arms = test_arms(model, FROZEN) if split == "test" else controls(model["code"])
            arm_records = [a.record() for a in arms]
            n = model["shots"]
            for rec in records:
                file = root / split / rec["output"]
                require(rec["output_sha256"] == digest(file), f"changed output {file}")
                require(rec["parts"] == n_parts and rec["model"] == model, name)
                require(rec["arms"] == arm_records, f"unexpected arm {name}")
                require(rec["verified"] == n // n_parts * len(arms) and not rec["mismatches"], name)
                if split == "test":
                    require(rec["policy_sha256"] == policy_digest, name)
                    require(
                        rec["source"] == release["revision"]
                        and rec["binary_sha256"] == release["core"],
                        name,
                    )
                    require(rec["decoder_seed"] == frozen["seed"], name)
                elif model["basis"] == "X":
                    require(
                        rec["output_sha256"] == frozen["dev_results_sha256"][Path(name).stem], name
                    )

            def matches(row, model=model):
                return (
                    all(row[k] == model[k] for k in ("code", "basis"))
                    and float(row["p"]) == model["p"]
                )

            group = [r for r in metrics if matches(r)]
            require(sorted(r["arm"] for r in group) == sorted(a.name for a in arms), name)
            require(all(int(r["shots"]) == n for r in group), name)
            first_mc = 0
            if model["basis"] == "X":
                first_mc = int(next(r for r in group if r["arm"] == "greedy_adaptive")["mc"])
            plans = 0 if model["basis"] == "Z" else (17 if split == "test" else 15)
            steps = first_mc * plans * 128
            require(steps == sum(m["interventions_verified"] for m in records), name)
            timed = 0
            if split == "test":
                timings = [r for r in clocks if matches(r)]
                require(sorted(r["arm"] for r in timings) == sorted(a.name for a in arms), name)
                file = root / "timing" / (Path(name).stem + ".timing.npz")
                time_sha = digest(file)
                require(
                    all(
                        int(r["mismatches"]) == 0
                        and int(r["timed"]) == 1024
                        and r["timing_sha256"] == time_sha
                        for r in timings
                    ),
                    name,
                )
                with np.load(file, allow_pickle=False) as f:
                    timing_meta = json.loads(f["meta"].item())
                    require(
                        timing_meta["model"] == model and timing_meta["input_sha256"] == sha, name
                    )
                    require(timing_meta["warmup"] == 16, name)
                    require(all(np.all(f[a.name]["ns"] > 0) for a in arms), name)
                timed = 1024 * len(arms)
            results.append(
                {
                    "split": split,
                    "point": Path(name).stem,
                    "root_seed": model["root_seed"],
                    "shots": n,
                    "truth_checks": model["truth_rows_verified"],
                    "arms": len(arms),
                    "parts": n_parts,
                    "decodes": n * len(arms),
                    "h5_first_mc": first_mc,
                    "h5_plans": plans,
                    "h5_steps": steps,
                    "timed_replays": timed,
                    "mismatches": 0,
                    "raw_dem_sha256": model["raw_dem_sha256"],
                    "sample_sha256": model["data_sha256"],
                    "sample_set_id": model["sample_set_id"],
                    "input_sha256": sha,
                }
            )
        print(
            split,
            {
                k: sum(r[k] for r in results if r["split"] == split)
                for k in (
                    "shots",
                    "decodes",
                    "h5_first_mc",
                    "h5_steps",
                    "timed_replays",
                    "mismatches",
                )
            },
        )
    write_csv(root / "tables/verification.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    check(args.inputs, args.root)
