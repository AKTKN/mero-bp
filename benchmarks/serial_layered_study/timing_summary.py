"""Check the pinned reruns against the main execution, then compute Pareto sets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from analyze import common, digest, load_point, write_csv


def nondominated(points):
    x = np.array(points)
    return [not np.any(np.all(x <= p, axis=1) & np.any(x < p, axis=1)) for p in x]


def summarize_timing(root, timing, dest):
    groups = {}
    for path in root.glob("*.npz"):
        with np.load(path, allow_pickle=False) as z:
            groups.setdefault(json.loads(z["meta"].item())["input_sha256"], []).append(path)
    records = []
    for path in sorted(timing.glob("*.npz")):
        with np.load(path, allow_pickle=False) as t:
            info = json.loads(t["meta"].item())
            manifests, rows, _ = load_point(groups[info["input_sha256"]], "test")
            meta = manifests[0]
            if (
                info["revision"] != meta["source"]
                or info["count"] != 1024
                or info["policy_sha256"] != meta["policy_sha256"]
                or info["binary_sha256"] != meta["binary_sha256"]
                or info["verified"] != 1024 * len(rows)
                or info["mismatches"] != 0
                or set(t.files) != {"meta", *rows}
            ):
                raise ValueError("timing and main run differ")
            cases = []
            for name, arm in rows.items():
                measured = t[name]
                for key in ("nc", "mc", "sweeps", "depth"):
                    if not np.array_equal(measured[key], arm[key][:1024]):
                        raise ValueError(f"timing replay drift: {name}/{key}")
                cpu = measured["ns"] / 1e6
                cases.append(
                    {
                        **common(meta),
                        "arm": name,
                        "core": info["cpu"][name],
                        "n": len(arm),
                        "failure_rate": (arm["nc"] | arm["mc"]).mean(),
                        "mean_cpu_ms": cpu.mean(),
                        **{f"cpu_p{q}_ms": np.percentile(cpu, q) for q in (50, 95, 99)},
                        "mean_depth": arm["depth"].mean(),
                        "mean_sweeps": arm["sweeps"].mean(),
                        "timed_mean_depth": measured["depth"].mean(),
                        "timed_mean_sweeps": measured["sweeps"].mean(),
                        "timed": len(cpu),
                        "warmup": info["warmup"],
                        "mismatches": 0,
                        "timing_sha256": digest(path),
                    }
                )
            for key, labels in (
                ("front_cpu", ["mean_cpu_ms"]),
                ("front_depth", ["mean_depth"]),
                ("front_joint", ["mean_cpu_ms", "mean_depth"]),
            ):
                pts = [[r[k] for k in ["failure_rate", *labels]] for r in cases]
                for r, n in zip(cases, nondominated(pts)):
                    r[key] = int(n)
            records.extend(cases)
    if not records:
        raise ValueError("no timings")
    write_csv(dest / "timing.csv", records)
    print("timing replays", len(records) * 1024, "zero differences")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "timing", "dest"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    summarize_timing(args.root, args.timing, args.dest)
