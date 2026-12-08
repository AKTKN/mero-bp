"""Verify Relay K=1 parity and deterministic split/resume of both new experiments."""
from argparse import ArgumentParser
import json
from pathlib import Path
import resource
import time

import numpy as np
from relay_bp import RelayDecoderF64

import study

FIELDS = ("shot_id", "outcome", "iterations", "executed_sweeps", "bias_updates",
          "convergence_leg", "logical_error", "converged")


def load(path):
    records = {key: [] for key in FIELDS}
    diagnostics = []
    for file in sorted((path / "shards").glob("*/*.npz")):
        with np.load(file, allow_pickle=False) as chunk:
            for key in records:
                records[key].append(chunk[key])
            diagnostics.extend(json.loads(chunk["diagnostics_json"].item()))
    arrays = {key: np.concatenate(values) for key, values in records.items()}
    order = np.argsort(arrays["shot_id"])
    return {key: value[order] for key, value in arrays.items()}, diagnostics


def validate_relay(previous, build, reference, indices=None):
    manifest = study.open_run(previous, build, "A", reference)
    study.initialize_worker(previous, build, manifest)
    _, h, o, _, _, _, config = study.STATE
    _, _, _, _, priors = study.prepared_inputs(previous / "prepared")
    parent, _, _ = study.reference_manifest(previous, config)
    options = dict(parent["config"]["relay_bp_1"])
    options["gamma_dist_interval"] = tuple(options["gamma_dist_interval"])
    relay = RelayDecoderF64(h, priors, **options)
    with np.load(reference / "baseline.npz", allow_pickle=False) as data:
        historical_iters = data["iterations"]
        historical_outcomes = data["outcome"]
    max_observed = 0
    if indices is None:
        rows = study.sample_rows(0, manifest["shots"])
    else:
        rows = (next(study.sample_rows(int(i), int(i) + 1)) for i in indices)
    for shot, syndrome, truth in rows:
        actual = study.decode(syndrome, len(study.ARMS["A"]))
        expected = relay.decode_detailed(syndrome)
        if not study.same_result(actual, (expected.decoding, expected.success, expected.iterations)):
            raise ValueError(f"K=1 differs from native Rust Relay-BP-1 on shot {shot}")
        verdict, _ = study.classify(actual[0], actual[1], syndrome, truth, h, o)
        if (actual[2], verdict) != (historical_iters[shot], historical_outcomes[shot]):
            raise ValueError(f"K=1 differs from checked-in benchmark outcomes on shot {shot}")
        max_observed = max(max_observed, actual[2])
    if max_observed <= 140:
        raise ValueError("Relay validation needs at least two subsequent legs")
    return max_observed


def check_family(previous, build, family, output, shots, workers):
    before = time.monotonic()
    serial, resumed = output / "serial" / family, output / "resumed" / family
    baseline = output / "baseline"
    study.init_run(previous, build, family, serial, shots, 8, baseline)
    study.execute(previous, build, family, serial, workers=1, rank=0, nodes=1)
    serial_seconds = time.monotonic() - before
    study.init_run(previous, build, family, resumed, shots, 4, baseline)
    study.execute(previous, build, family, resumed, workers=workers, rank=0, nodes=2)
    saved = {path: path.stat().st_mtime_ns for path in resumed.glob("shards/*/*.npz")}
    study.execute(previous, build, family, resumed, workers=workers, rank=0, nodes=2)
    if not saved or any(path.stat().st_mtime_ns != old for path, old in saved.items()):
        raise ValueError("A resumed rank changed committed checkpoints")
    study.execute(previous, build, family, resumed, workers=workers, rank=1, nodes=2)
    a, diag_a = load(serial)
    b, diag_b = load(resumed)
    for key in FIELDS:
        np.testing.assert_array_equal(a[key], b[key])
    np.testing.assert_array_equal(a["shot_id"], np.arange(shots, dtype=np.uint64))
    order = lambda x: (x["shot_id"], x["decoder"])
    if sorted(diag_a, key=order) != sorted(diag_b, key=order):
        raise ValueError("Diagnostic samples change with the execution partition")
    study.time_standalone(previous, build, family, resumed, 4)
    study.difficult_probes(previous, build, family, resumed)
    return {
        "shots": shots, "family": family, "rows": shots * len(study.ARMS[family]),
        "serial_seconds": serial_seconds, "observed_batch_seconds": time.monotonic() - before,
        "diagnostic_records": len(diag_b), "max_sweeps": a["iterations"].max(axis=0).tolist(),
        "mean_executed_sweeps": a["executed_sweeps"].mean(axis=0).tolist(),
        "outcome_counts": {
            arm: np.bincount(a["outcome"][:, col], minlength=3).tolist()
            for col, arm in enumerate(study.ARMS[family])
        },
    }


def main(previous, build, output, shots, workers):
    output.mkdir(parents=True)
    result_a = check_family(previous, build, "A", output, shots, workers)
    relay_max = validate_relay(previous, build, output / "resumed" / "A")
    result_b = check_family(previous, build, "B", output, shots, workers)
    result = {
        "confirmed_k1_against_rust_and_historical_shots": shots, "reference_relay_max_sweeps": relay_max,
        "peak_worker_rss_kib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        "family_a": result_a, "family_b": result_b,
    }
    study.write_json(output / "validation.json", result)
    study.emit("smoke_complete", **result)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("previous", "build", "output"):
        parser.add_argument(arg, type=lambda path: Path(path).resolve())
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--shots", type=int, default=32)
    parser.add_argument("--audit-existing", action="store_true", help="Check stratified K=1 on a verified production baseline")
    args = parser.parse_args()
    if args.audit_existing:
        with np.load(args.output / "baseline.npz", allow_pickle=False) as data:
            iterations, outcomes = data["iterations"], data["outcome"]
        wrong = np.flatnonzero(outcomes == 1)[:8]
        failed = np.flatnonzero(outcomes == 2)[:4]
        hard = np.flatnonzero((outcomes == 0) & (iterations >= 500))[:8]
        if not (wrong.size and failed.size and hard.size):
            raise ValueError("Full historical audit requires wrong, non-converged and late correct shots")
        indices = np.unique(np.concatenate((np.arange(32), wrong, failed, hard)))
        maximum = validate_relay(args.previous, args.build, args.output, indices)
        study.emit("reference_bit_exact", shots=len(indices), max_sweeps=maximum,
                   wrong_convergence_shots=len(wrong), nonconvergence_shots=len(failed), late_correct_shots=len(hard))
    else:
        main(args.previous, args.build, args.output, args.shots, args.workers)
