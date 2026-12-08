"""Validate exact BB144 replay across worker, checkpoint, and node assignments."""
from argparse import ArgumentParser
from pathlib import Path
import json
import resource
import time

import numpy as np

from run import ARMS, execute, init_run, timing, write_json

FIELDS = ("shot_id", "iterations", "outcome", "converged", "logical_error")


def read_run(path):
    parts = {name: [] for name in FIELDS}
    diagnostics = []
    for chunk in sorted((path / "shards").glob("*/*.npz")):
        with np.load(chunk, allow_pickle=False) as data:
            for name in parts:
                parts[name].append(data[name])
            diagnostics.extend(json.loads(data["diagnostics_json"].item()))
    columns = {name: np.concatenate(value) for name, value in parts.items()}
    order = np.argsort(columns["shot_id"])
    return {name: value[order] for name, value in columns.items()}, diagnostics


def check(prepared, build, out, shots, workers):
    start = time.monotonic()
    out.mkdir(parents=True)
    reference = out / "serial"
    resumed = out / "resumed"
    init_run(prepared, build, reference, shots, checkpoint_shots=24)
    execute(prepared, build, reference, workers=1, rank=0, nodes=1)

    init_run(prepared, build, resumed, shots, checkpoint_shots=16)
    execute(prepared, build, resumed, workers=workers, rank=0, nodes=2)
    saved = {path: path.stat().st_mtime_ns for path in resumed.glob("shards/*/*.npz")}
    execute(prepared, build, resumed, workers=workers, rank=0, nodes=2)
    if not saved or saved != {path: path.stat().st_mtime_ns for path in resumed.glob("shards/*/*.npz")}:
        raise ValueError("Resume rewrote a committed chunk")
    execute(prepared, build, resumed, workers=workers, rank=1, nodes=2)

    a, diagnostics_a = read_run(reference)
    b, diagnostics_b = read_run(resumed)
    np.testing.assert_array_equal(a["shot_id"], np.arange(shots, dtype=np.uint64))
    for name in a:
        np.testing.assert_array_equal(a[name], b[name])
    key = lambda record: (record["shot_id"], record["decoder"])
    if sorted(diagnostics_a, key=key) != sorted(diagnostics_b, key=key):
        raise ValueError("Diagnostic records depend on batch or resume")
    initial = (a["iterations"][:, :6] <= 60) & a["converged"][:, :6]
    np.testing.assert_array_equal(initial, np.broadcast_to(initial[:, :1], initial.shape))
    for name in ("outcome", "iterations"):
        values = a[name][initial[:, 0], :6]
        np.testing.assert_array_equal(values, np.broadcast_to(values[:, :1], values.shape))
    if not np.all(np.max(a["iterations"][:, :6], axis=0) > 80):
        raise ValueError("Increase smoke cohort to exercise multiple disordered legs in all six arms")

    timing(prepared, build, resumed, min(32, shots))
    result = {
        "shots": shots, "rows": shots * len(ARMS), "second_leg_exercised": True,
        "smoke_workers": workers, "initial_phase_matched_shots": int(initial[:, 0].sum()),
        "diagnostic_records": len(diagnostics_b),
        "peak_worker_rss_kib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        "elapsed_seconds": time.monotonic() - start,
        "arm_counts": {
            arm: {
                "max_iterations": int(a["iterations"][:, col].max()),
                "correct": int((a["outcome"][:, col] == 0).sum()),
                "wrong": int((a["outcome"][:, col] == 1).sum()),
                "unconverged": int((a["outcome"][:, col] == 2).sum()),
            } for col, arm in enumerate(ARMS)
        },
    }
    write_json(out / "validation.json", result)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=lambda p: Path(p).resolve())
    parser.add_argument("build", type=lambda p: Path(p).resolve())
    parser.add_argument("output", type=lambda p: Path(p).resolve())
    parser.add_argument("--shots", type=int, default=128)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    check(args.prepared, args.build, args.output, args.shots, args.workers)
