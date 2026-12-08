"""Run the two independent Relay-BP studies on the verified historical cohort."""
from argparse import ArgumentParser
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from importlib import import_module, metadata
import json
import math
import multiprocessing
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import numpy as np
from qec_decoder_sim.benchmark.models import SamplingIdentity
from qec_decoder_sim.benchmark.sampling import DemSampler, unpack_detectors

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "bb144.json"
sys.path.append(str(HERE.parent / "adaptive_local_bp"))
from campaign import (  # noqa: E402
    atomic_write, classify, emit, extract_reference, lock, prepared_inputs,
    reference_manifest, sha256, write_json,
)

ARMS = {
    "A": ("SH-3", "SH-6", "SH-20", "SH-LEG"),
    "B": tuple(f"Q{bits}-{scale}-Q6" for bits in (3, 4, 5, 6) for scale in ("A0", "2A0"))
    + ("Q4-A0-Q3", "Q5-A0-Q3", "GAMMA-Q6"),
}
A_INTERVALS = (3, 6, 20, 80)
FORMATS = ("_hold_relay", "_quantized_relay")
STATE = None


def model_decoders(previous, build, family):
    model, dem, h, o, priors = prepared_inputs(previous / "prepared")
    sys.path.insert(0, str(build))
    arrays = (np.asarray(h.indptr, dtype=np.int64), np.asarray(h.indices, dtype=np.int64),
              np.fromiter((math.log((1.0 - p) / p) for p in map(float, priors)),
                          dtype=np.float64, count=len(priors)))
    hold = import_module(FORMATS[0]).Decoder(*arrays)
    quant = import_module(FORMATS[1]).Decoder(*arrays) if family == "B" else None
    return model, dem, h, o, hold, quant


def science_identity(previous, build, family, shots, chunk_size):
    config = json.loads(CONFIG.read_text())
    if not 1 <= shots <= config["shots"] or chunk_size < 1:
        raise ValueError("Invalid shot budget or checkpoint size")
    reference, model, receipt = reference_manifest(previous, config)
    relay = config["relay_bp"]
    old = reference["config"]["relay_bp_1"]
    actual = {
        "solutions_requested": old["stop_nconv"], "min_sum_alpha": old["alpha"],
        "initial_memory_strength": old["gamma0"], "memory_strength_interval": old["gamma_dist_interval"],
        "initial_leg_iterations": old["pre_iter"], "subsequent_leg_iterations": old["set_max_iter"],
        "maximum_subsequent_legs": old["num_sets"], "seed": old["seed"],
        "maximum_total_iterations": old["pre_iter"] + old["set_max_iter"] * old["num_sets"],
    }
    if relay != actual:
        raise ValueError("Declared Relay settings differ from the verified historical run")
    binary_hashes = {}
    for module in FORMATS[:1 if family == "A" else 2]:
        native, = build.glob(f"{module}*.so")
        binary_hashes[module] = sha256(native)
    identity = {
        "schema": 1, "family": family, "shots": shots, "decoders": list(ARMS[family]),
        "baseline": "Relay-BP-1", "physical_error_rate": config["physical_error_rate"],
        "model": model, "config": config, "checkpoint_shots": chunk_size,
        "checks": model["matrix_shape"][0], "variables": model["matrix_shape"][1],
        "edges": model["edges"],
        "reference_manifest_sha256": receipt, "native_sha256": binary_hashes,
        "experiment_revision": subprocess.check_output(
            ["git", "-C", str(HERE), "rev-parse", "HEAD"], text=True,
        ).strip(),
        "packages": {name: metadata.version(name) for name in ("numpy", "scipy", "stim", "qec-decoder-sim", "relay-bp")},
        "memory_rng": "Original Relay StdRng/rand 0.8, reset from fixed seed 0 for every shot",
        "convergence_leg": "0=unconverged, 1=initial 80, 2..301=continuation legs",
        "outcomes": ["correct_convergence", "wrong_logical_convergence", "non_convergence"],
    }
    for package, version in identity["packages"].items():
        if package in model["packages"] and version != model["packages"][package]:
            raise ValueError(f"Runtime package differs from the source for {package}")
    return identity, reference


def init_run(previous, build, family, run, shots, chunk_size, baseline_dir):
    identity, reference = science_identity(previous, build, family, shots, chunk_size)
    run.mkdir(parents=True, exist_ok=True)
    with lock(run / ".init.lock"):
        if (run / "manifest.json").exists():
            saved = open_run(previous, build, family, run)
            if (saved["shots"], saved["checkpoint_shots"]) != (shots, chunk_size):
                raise ValueError("Existing run has a different shot or checkpoint count")
            return
        baseline_dir.mkdir(parents=True, exist_ok=True)
        shared = baseline_dir / "baseline.npz"
        with lock(baseline_dir / ".baseline.lock"):
            if not (baseline_dir / "baseline-receipt.json").is_file():
                extract_reference(previous, baseline_dir, shots, reference)
                write_json(baseline_dir / "baseline-receipt.json", {
                    "shots": shots, "reference_manifest_sha256": identity["reference_manifest_sha256"],
                    "baseline_sha256": sha256(shared),
                })
            receipt = json.loads((baseline_dir / "baseline-receipt.json").read_text())
            if (receipt["shots"], receipt["reference_manifest_sha256"], receipt["baseline_sha256"]) != (
                shots, identity["reference_manifest_sha256"], sha256(shared),
            ):
                raise ValueError("Shared baseline does not match the cohort")
            target = run / "baseline.npz"
            if not target.exists():
                os.link(shared, target)
            if not os.path.samefile(shared, target):
                raise ValueError("Local baseline does not point to the verified compact reference")
            identity["baseline_sha256"] = receipt["baseline_sha256"]
        if family == "B":
            _, _, _, _, _, decoder = model_decoders(previous, build, family)
            identity["quantization_formats"] = {
                arm: decoder.format(i) for i, arm in enumerate(ARMS[family][:-1])
            }
            identity["quantization_formats"]["GAMMA-Q6"] = {
                "edge_storage_bits": 64, "prior_storage_bits": 64, "marginal_storage_bits": 64,
                "gamma_fractional_bits": 6, "mode": "floating_control",
            }
        write_json(run / "manifest.json", identity)
    emit("run_initialized", family=family, shots=shots,
         sample_set_id=identity["model"]["sample_set_id"], baseline_sha256=identity["baseline_sha256"])


def open_run(previous, build, family, run):
    saved = json.loads((run / "manifest.json").read_text())
    expected, _ = science_identity(previous, build, family, saved["shots"], saved["checkpoint_shots"])
    expected["baseline_sha256"] = sha256(run / "baseline.npz")
    if family == "B":
        expected["quantization_formats"] = saved["quantization_formats"]
    if saved != expected:
        raise ValueError("Resume rejected because source, configuration, or native binary changed")
    return saved


def initialize_worker(previous, build, manifest):
    global STATE
    model, dem, h, o, hold, quant = model_decoders(previous, build, manifest["family"])
    if model != manifest["model"]:
        raise ValueError("Prepared matrices differ from the verified historical inputs")
    sampler = DemSampler(dem, SamplingIdentity(**model["sampling_identity"]), manifest["shots"])
    if sampler.sample_set_id != model["sample_set_id"]:
        raise ValueError("Stim cohort ID changed")
    STATE = sampler, h, o, hold, quant, manifest["family"], manifest["config"]


def sample_rows(start, stop):
    sampler, h, _, _, _, _, _ = STATE
    for block, slc in sampler.spans(start, stop):
        syndromes = unpack_detectors(block.packed_detectors[slc], h.shape[0]).astype(np.uint8)
        for shot, syndrome, truth in zip(
            range(block.shot_start + slc.start, block.shot_start + slc.stop),
            syndromes, block.actual_obs_value[slc], strict=True,
        ):
            yield shot, syndrome, truth


def decode(syndrome, col, diagnostics=False, timing=False):
    _, _, _, hold, quant, family, _ = STATE
    if col == len(ARMS[family]):
        return hold.decode(syndrome, 0, diagnostics, timing)
    if family == "A":
        return hold.decode(syndrome, col + 1, diagnostics, timing)
    if col == 10:
        return hold.decode(syndrome, 5, diagnostics, timing)
    return quant.decode(syndrome, col, diagnostics, timing)


def number_of_updates(sweeps, interval):
    first = min(sweeps, 80)
    complete_legs, remaining = divmod(max(sweeps - 80, 0), 60)
    return (first + interval - 1) // interval + complete_legs * ((60 + interval - 1) // interval) + (
        remaining + interval - 1
    ) // interval


def same_result(a, b):
    return a[1:3] == b[1:3] and np.array_equal(a[0], b[0])


def compute(start, stop):
    _, h, o, _, _, family, config = STATE
    n = len(ARMS[family])
    shape = (stop - start, n)
    iterations = np.empty(shape, dtype=np.uint16)
    executed_sweeps = np.empty(shape, dtype=np.uint16)
    outcome = np.empty(shape, dtype=np.uint8)
    logical_error = np.empty(shape, dtype=np.bool_)
    leg = np.zeros(shape, dtype=np.uint16)
    updates = np.empty(shape, dtype=np.uint16)
    stats = []
    options = config["execution"]
    strides = (options["correct_diagnostic_stride"], options["wrong_diagnostic_stride"],
               options["nonconverged_diagnostic_stride"])
    for shot, syndrome, truth in sample_rows(start, stop):
        row = shot - start
        for col, name in enumerate(ARMS[family]):
            result = decode(syndrome, col)
            correction, converged, sweeps, info = result
            if not 1 <= sweeps <= 18080 or (not converged and sweeps != 18080):
                raise ValueError("Invalid native stopping sweep")
            verdict, wrong = classify(correction, converged, syndrome, truth, h, o)
            iterations[row, col] = sweeps
            executed_sweeps[row, col] = info.get("executed_sweeps", sweeps)
            outcome[row, col] = verdict
            logical_error[row, col] = wrong
            if converged:
                leg[row, col] = 1 if sweeps <= 80 else 2 + (sweeps - 81) // 60
            updates[row, col] = number_of_updates(sweeps, A_INTERVALS[col]) if family == "A" else sweeps
            if shot % strides[verdict] == 0:
                replay = decode(syndrome, col, True)
                if not same_result(result, replay):
                    raise ValueError("Diagnostic pass changed correction, convergence, or stopping time")
                stats.append({"shot_id": shot, "decoder": name, "outcome": verdict,
                              **replay[3]})
    return {
        "shot_id": np.arange(start, stop, dtype=np.uint64), "iterations": iterations,
        "executed_sweeps": executed_sweeps, "outcome": outcome, "logical_error": logical_error,
        "converged": outcome < 2, "convergence_leg": leg, "bias_updates": updates,
        "diagnostics_json": np.asarray(json.dumps(stats, separators=(",", ":"), allow_nan=False)),
    }


def pending_chunks(directory, start, stop, size, n_decoders):
    for low in range(start, stop, size):
        high = min(low + size, stop)
        path = directory / f"{low:08d}-{high:08d}.npz"
        if not path.exists():
            yield low, high, path
            continue
        with np.load(path, allow_pickle=False) as record:
            if not np.array_equal(record["shot_id"], np.arange(low, high, dtype=np.uint64)):
                raise ValueError(f"Invalid checkpoint coverage at {path}")
            for key in ("iterations", "outcome", "convergence_leg", "executed_sweeps", "bias_updates"):
                if record[key].shape != (high - low, n_decoders):
                    raise ValueError(f"Invalid checkpoint data shape at {path}")


def run_shard(pool, directory, low, high, chunk, workers, n_decoders):
    directory.mkdir(parents=True, exist_ok=True)
    completed = 0
    with lock(directory / ".writer.lock"):
        tasks = iter(pending_chunks(directory, low, high, chunk, n_decoders))
        pending = {}
        while True:
            for start, stop, path in tasks:
                pending[pool.submit(compute, start, stop)] = start, stop, path
                if len(pending) >= 2 * workers:
                    break
            if not pending:
                break
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for result in done:
                start, stop, path = pending.pop(result)
                batch = result.result()
                if not np.array_equal(batch["shot_id"], np.arange(start, stop, dtype=np.uint64)):
                    raise ValueError("Worker returned an unexpected shot range")
                atomic_write(path, lambda stream: np.savez_compressed(stream, **batch))
                completed += stop - start
            if completed % (32 * chunk) < len(done) * chunk:
                emit("checkpoint", shard=directory.name, new_shots=completed)
    emit("shard_complete", shard=directory.name, shots=high - low, new_shots=completed)


def execute(previous, build, family, run, workers, rank, nodes):
    manifest = open_run(previous, build, family, run)
    if workers < 1 or not 1 <= nodes <= 3 or not 0 <= rank < nodes:
        raise ValueError("Invalid node, rank or worker count")
    n_shards = manifest["config"]["execution"]["shards"]
    size = manifest["checkpoint_shots"]
    blocks = (manifest["shots"] + size - 1) // size
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork"),
                             initializer=initialize_worker, initargs=(previous, build, manifest)) as pool:
        for shard in range(rank, n_shards, nodes):
            start = min(manifest["shots"], (shard * blocks // n_shards) * size)
            stop = min(manifest["shots"], ((shard + 1) * blocks // n_shards) * size)
            if start < stop:
                run_shard(pool, run / "shards" / f"{shard:02d}", start, stop, size, workers, len(ARMS[family]))
    emit("rank_complete", family=family, rank=rank, nodes=nodes,
         worker_peak_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)


def time_standalone(previous, build, family, run, limit):
    if limit < 1:
        raise ValueError("Timing subset must be positive")
    manifest = open_run(previous, build, family, run)
    with lock(run / ".timing.lock"):
        target = run / "timing.npz"
        if target.exists():
            raise FileExistsError(target)
        initialize_worker(previous, build, manifest)
        ids = np.linspace(0, manifest["shots"] - 1, min(limit, manifest["shots"]), dtype=np.int64)
        dims = len(ids), len(ARMS[family]) + 1
        iterations = np.empty(dims, dtype=np.uint16)
        elapsed = np.empty(dims, dtype=np.int64)
        for _, syndrome, _ in sample_rows(0, min(4, manifest["shots"])):
            for col in range(dims[1]):
                decode(syndrome, col, timing=True)
        for row, shot in enumerate(ids):
            _, syndrome, _ = next(sample_rows(int(shot), int(shot) + 1))
            for col in np.roll(np.arange(dims[1]), row % dims[1]):
                before = time.thread_time_ns()
                output = decode(syndrome, int(col), timing=True)
                elapsed[row, col] = time.thread_time_ns() - before
                iterations[row, col] = output[2]
        atomic_write(target, lambda stream: np.savez_compressed(
            stream, shot_id=ids, cpu_ns=elapsed, iterations=iterations,
        ))
    emit("timing_complete", family=family, shots=len(ids),
         main_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def difficult_probes(previous, build, family, run):
    """Replay the first few matched difficult shots with bounded scalar traces."""
    manifest = open_run(previous, build, family, run)
    initialize_worker(previous, build, manifest)
    _, _, _, hold, quant, _, _ = STATE
    with np.load(run / "baseline.npz", allow_pickle=False) as data:
        iterations = data["iterations"]
    hard = np.flatnonzero(iterations > 140)
    if hard.size > 4:
        hard = hard[np.linspace(0, hard.size - 1, 4, dtype=np.int64)]
    records = []
    for index in hard:
        shot, syndrome, _ = next(sample_rows(int(index), int(index) + 1))
        for col, arm in enumerate((*ARMS[family], "Relay-BP-1")):
            if arm == "Relay-BP-1":
                trajectory = hold.trajectory(syndrome, 0, 240)
            elif family == "A":
                trajectory = hold.trajectory(syndrome, col + 1, 240)
            elif arm == "GAMMA-Q6":
                trajectory = hold.trajectory(syndrome, 5, 240)
            elif hasattr(quant, "probe"):
                trajectory = quant.probe(syndrome, col, 240)
            else:
                traced = decode(syndrome, col, True)
                records.append({"shot_id": shot, "decoder": arm, "iterations": traced[2],
                                "trajectory": [], "integer_diagnostics": traced[3]})
                continue
            records.append({"shot_id": shot, "decoder": arm, "trajectory": trajectory})
    atomic_write(run / "probes.jsonl", lambda stream: stream.writelines(
        (json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n").encode()
        for record in records
    ))
    emit("matched_probes", family=family, shots=len(hard), records=len(records))


def cli():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("init", "run", "time", "probes"))
    parser.add_argument("family", choices=("A", "B"))
    for arg in ("previous", "build", "run"):
        parser.add_argument(arg, type=lambda path: Path(path).resolve())
    parser.add_argument("--baseline-dir", type=lambda path: Path(path).resolve())
    parser.add_argument("--shots", type=int)
    parser.add_argument("--checkpoint-shots", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--nodes", type=int, default=1)
    parser.add_argument("--timing-shots", type=int)
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text())
    scope = args.previous, args.build, args.family, args.run
    if args.action == "init":
        if args.baseline_dir is None:
            parser.error("--baseline-dir is required for initialization")
        init_run(*scope, args.shots or config["shots"],
                 args.checkpoint_shots or config["execution"]["checkpoint_shots"], args.baseline_dir)
    elif args.action == "run":
        execute(*scope, args.workers, args.rank, args.nodes)
    elif args.action == "time":
        time_standalone(*scope, args.timing_shots or config["execution"]["timing_shots"])
    else:
        difficult_probes(*scope)


if __name__ == "__main__":
    cli()
