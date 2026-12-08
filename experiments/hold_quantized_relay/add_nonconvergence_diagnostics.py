"""Replay up to eight already-committed non-convergences per arm for diagnostics."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path

import numpy as np

import study


def select_cases(run, manifest):
    family, config = manifest["family"], manifest["config"]
    stride = config["execution"]["nonconverged_diagnostic_stride"]
    arms = study.ARMS[family]
    eligible = [[] for _ in arms]
    paths = sorted((run / "shards").glob("*/*.npz"))
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            outcome = data["outcome"]
            if not np.any(outcome == 2):
                continue
            shots = data["shot_id"]
            iterations = data["iterations"]
            errors = data["logical_error"]
            for row, col in zip(*np.nonzero((outcome == 2) & (shots[:, None] % stride != 0)), strict=True):
                eligible[col].append((int(shots[row]), int(col), int(iterations[row, col]), bool(errors[row, col])))
    selected = []
    for candidates in eligible:
        candidates.sort()
        if candidates:
            selected.extend(candidates[i] for i in np.linspace(0, len(candidates) - 1, min(8, len(candidates)), dtype=int))
    return selected


def probe(expected):
    shot, col, iterations, logical_error = expected
    _, syndrome, truth = next(study.sample_rows(shot, shot + 1))
    _, h, o, _, _, family, _ = study.STATE
    correction, converged, observed_iterations, detail = study.decode(syndrome, col, diagnostics=True)
    outcome, wrong = study.classify(correction, converged, syndrome, truth, h, o)
    if (outcome, wrong, observed_iterations) != (2, logical_error, iterations):
        raise ValueError(f"Diagnostic replay disagrees with the committed result for {shot}/{col}")
    return {"shot_id": shot, "decoder": study.ARMS[family][col], "outcome": 2, **detail}


def enrich(previous, build, run, destination, workers):
    if workers < 1:
        raise ValueError("Expected at least one worker")
    manifest = json.loads((run / "manifest.json").read_text())
    family = manifest["family"]
    study.reference_manifest(previous, manifest["config"])
    for name, expected in manifest["native_sha256"].items():
        binary, = build.glob(f"{name}*.so")
        if study.sha256(binary) != expected:
            raise ValueError(f"Supplement requires the original production binary for {name}")
    cases = select_cases(run, manifest)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork"),
                             initializer=study.initialize_worker, initargs=(previous, build, manifest)) as pool:
        records = list(pool.map(probe, cases))
    study.atomic_write(destination, lambda stream: stream.writelines(
        (json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n").encode()
        for record in records
    ))
    study.emit("matched_nonconvergences", family=family, records=len(records),
               by_arm={arm: sum(x["decoder"] == arm for x in records) for arm in study.ARMS[family]})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("previous", "build", "run", "destination"):
        parser.add_argument(name, type=lambda path: Path(path).resolve())
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    enrich(args.previous, args.build, args.run, args.destination, args.workers)
