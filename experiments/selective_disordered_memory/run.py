"""Run deterministic matched BB144 shots on bounded, independently resumable shards."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
import fcntl
import hashlib
from importlib import import_module, metadata
import json
import multiprocessing
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

import numpy as np
from scipy.sparse import csr_matrix
from qec_decoder_sim.benchmark.models import SamplingIdentity
from qec_decoder_sim.benchmark.sampling import DemSampler, unpack_detectors
from relay_bp import RelayDecoderF64

from prepare import CONFIG, digest


ARMS = ("DENSE-U", "DENSE-B", "PRONE-U", "PRONE-B", "COMP-U", "COMP-B", "Relay-BP-1")
MODES = ("dense", "prone", "comp")
STATE = None


def emit(event, **fields):
    print(json.dumps({"event": event, **fields}, sort_keys=True), flush=True)


def atomic_write(path, writer):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".partial-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
            fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path, value):
    atomic_write(path, lambda stream: stream.write((json.dumps(value, sort_keys=True, indent=2) + "\n").encode()))


@contextmanager
def lock(path):
    with path.open("ab") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def prepared_inputs(prepared):
    provenance = json.loads((prepared / "provenance.json").read_text())
    dem = (prepared / "raw.dem").read_bytes()
    matrix_path = prepared / "model.npz"
    if digest(dem) != provenance["raw_dem_sha256"]:
        raise ValueError("Prepared DEM SHA-256 mismatch")
    if digest(matrix_path.read_bytes()) != provenance["matrix_file_sha256"]:
        raise ValueError("Prepared matrix SHA-256 mismatch")
    detectors, variables = provenance["matrix_shape"]
    with np.load(matrix_path, allow_pickle=False) as data:
        priors = data["probabilities"]
        h = csr_matrix(
            (np.ones(len(data["h_indices"]), dtype=np.uint8), data["h_indices"], data["h_indptr"]),
            shape=(detectors, variables),
        )
        o = csr_matrix(
            (np.ones(len(data["o_indices"]), dtype=np.uint8), data["o_indices"], data["o_indptr"]),
            shape=(provenance["observables"], variables),
        )
    return provenance, dem.decode(), h, o, priors


def make_manifest(prepared, build, shots, checkpoint_shots):
    if not 1 <= shots <= json.loads(CONFIG.read_text())["shots"]:
        raise ValueError("Shot count is outside the configured cohort")
    provenance, _, _, _, _ = prepared_inputs(prepared)
    config = json.loads(CONFIG.read_text())
    if digest(CONFIG.read_bytes()) != provenance["config_sha256"]:
        raise ValueError("Prepared model used a different configuration")
    stem, = build.glob("_selective_memory*.so")
    config_exec = config["execution"]
    if checkpoint_shots is None:
        checkpoint_shots = config_exec["checkpoint_shots"]
    if checkpoint_shots < 1:
        raise ValueError("checkpoint_shots must be positive")
    return {
        "schema": 1, "shots": shots, "decoders": list(ARMS),
        "physical_error_rate": config["physical_error_rate"],
        "config": config,
        "checkpoint_shots": checkpoint_shots,
        "model": provenance, "native_sha256": digest(stem.read_bytes()),
        "experiment_revision": subprocess.check_output(
            ["git", "-C", str(CONFIG.parent), "rev-parse", "HEAD"], text=True,
        ).strip(),
        "runtime_packages": {
            name: metadata.version(name) for name in ("numpy", "scipy", "stim", "relay-bp")
        },
        "memory_seed_policy": "BLAKE2b-64(LE64(memory_root_seed)||LE64(shot_id),person=bb144-memory-v1)",
        "outcomes": ["correct_convergence", "wrong_logical_convergence", "non_convergence"],
    }


def init_run(prepared, build, run, shots, checkpoint_shots=None):
    manifest = make_manifest(prepared, build, shots, checkpoint_shots)
    run.mkdir(parents=True, exist_ok=True)
    with lock(run / ".manifest.lock"):
        path = run / "manifest.json"
        if path.exists():
            if json.loads(path.read_text()) != manifest:
                raise ValueError(f"Run identity changed at {path}")
        else:
            write_json(path, manifest)


def initialize_worker(prepared, build, manifest):
    global STATE
    provenance, dem, h, o, priors = prepared_inputs(prepared)
    if provenance != manifest["model"]:
        raise ValueError("Run manifest differs from prepared inputs")
    sys.path.insert(0, str(build))
    native = import_module("_selective_memory")
    config = manifest["config"]
    llr = np.log1p(-priors) - np.log(priors)
    decoders = [
        native.Decoder(
            np.asarray(h.indptr, dtype=np.int64), np.asarray(h.indices, dtype=np.int64),
            llr, mode, bounded, config["decoder"]["maximum_total_iterations"],
        )
        for mode in MODES for bounded in (False, True)
    ]
    relay_options = dict(config["relay_bp_1"])
    relay_options["gamma_dist_interval"] = tuple(relay_options["gamma_dist_interval"])
    decoders.append(RelayDecoderF64(h, priors, **relay_options))
    sampler = DemSampler(dem, SamplingIdentity(**provenance["sampling_identity"]), manifest["shots"])
    if sampler.sample_set_id != provenance["sample_set_id"]:
        raise ValueError("Sampler identity differs from prepared provenance")
    STATE = sampler, h, o, decoders, config


def field_seed(shot_id, root_seed):
    material = root_seed.to_bytes(8, "little") + shot_id.to_bytes(8, "little")
    return int.from_bytes(
        hashlib.blake2b(material, digest_size=8, person=b"bb144-memory-v1").digest(), "little",
    )


def sample_rows(start, stop):
    sampler, h, _, _, _ = STATE
    for block, slc in sampler.spans(start, stop):
        detectors = unpack_detectors(block.packed_detectors[slc], h.shape[0]).astype(np.uint8)
        for shot, syndrome, truth in zip(
            range(block.shot_start + slc.start, block.shot_start + slc.stop),
            detectors, block.actual_obs_value[slc], strict=True,
        ):
            yield shot, syndrome, truth


def relay_decode(decoder, syndrome):
    result = decoder.decode_detailed(syndrome)
    return np.asarray(result.decoding, dtype=np.uint8), bool(result.success), int(result.iterations), {}


def evaluate(decoder, baseline, syndrome, truth, seed):
    _, h, o, _, config = STATE
    result = relay_decode(decoder, syndrome) if baseline else decoder.decode(syndrome, seed)
    correction, converged, iterations, _ = result
    if correction.shape != (h.shape[1],) or not (0 <= iterations <= config["decoder"]["maximum_total_iterations"]):
        raise ValueError("Decoder returned invalid dimensions or iteration count")
    valid = bool(np.array_equal((h @ correction) & 1, syndrome))
    if valid != converged:
        raise ValueError("Convergence flag disagrees with original detector parity")
    logical_error = bool(np.any(((o @ correction) & 1) != truth))
    return correction, valid, iterations, logical_error


def compute_chunk(start, stop):
    _, _, _, decoders, config = STATE
    options = config["execution"]
    shape = stop - start, len(ARMS)
    iterations = np.empty(shape, dtype=np.uint16)
    outcome = np.empty(shape, dtype=np.uint8)
    logical_error = np.empty(shape, dtype=np.bool_)
    records = []
    for shot, syndrome, truth in sample_rows(start, stop):
        row = shot - start
        seed = field_seed(shot, config["memory_root_seed"])
        for index, decoder in enumerate(decoders):
            baseline = index == len(ARMS) - 1
            correction, converged, count, wrong = evaluate(decoder, baseline, syndrome, truth, seed)
            category = int(wrong) if converged else 2
            iterations[row, index] = count
            outcome[row, index] = category
            logical_error[row, index] = wrong
            stride = options["correct_diagnostic_stride"] if category == 0 else options["failure_diagnostic_stride"]
            if not baseline and count > config["decoder"]["initial_iterations"] and shot % stride == 0:
                repeat, repeat_conv, repeat_iters, diagnostic = decoder.decode(syndrome, seed, True)
                if (repeat_conv, repeat_iters) != (converged, count) or not np.array_equal(repeat, correction):
                    raise ValueError("Diagnostic pass changed the decoder trajectory")
                records.append({"shot_id": shot, "decoder": ARMS[index], "outcome": category, **diagnostic})
    return {
        "shot_id": np.arange(start, stop, dtype=np.uint64),
        "iterations": iterations, "outcome": outcome,
        "converged": outcome != 2, "logical_error": logical_error,
        "diagnostics_json": np.asarray(json.dumps(records, separators=(",", ":"), allow_nan=False)),
    }


def checkpoint(path, start, stop, value):
    if not np.array_equal(value["shot_id"], np.arange(start, stop, dtype=np.uint64)):
        raise ValueError("Worker returned an unexpected shot range")
    atomic_write(path, lambda stream: np.savez_compressed(stream, **value))


def pending_chunks(directory, start, stop, size):
    for low in range(start, stop, size):
        high = min(low + size, stop)
        path = directory / f"{low:08d}-{high:08d}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as chunk:
                if not np.array_equal(chunk["shot_id"], np.arange(low, high, dtype=np.uint64)):
                    raise ValueError(f"Invalid checkpoint coverage at {path}")
                expected = (high - low, len(ARMS))
                outcome, iterations = chunk["outcome"], chunk["iterations"]
                if outcome.shape != expected or iterations.shape != expected or np.any(outcome > 2):
                    raise ValueError(f"Invalid checkpoint results at {path}")
            continue
        yield low, high, path


def run_shard(executor, directory, start, stop, chunk_size, workers):
    directory.mkdir(parents=True, exist_ok=True)
    submitted = committed = 0
    with lock(directory / ".writer.lock"):
        tasks = iter(pending_chunks(directory, start, stop, chunk_size))
        pending = {}
        while True:
            for low, high, path in tasks:
                pending[executor.submit(compute_chunk, low, high)] = low, high, path
                submitted += high - low
                if len(pending) >= 2 * workers:
                    break
            if not pending:
                break
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for result in done:
                low, high, path = pending.pop(result)
                checkpoint(path, low, high, result.result())
                committed += high - low
            if committed % (16 * chunk_size) < len(done) * chunk_size:
                emit("checkpoint", shard=directory.name, new_shots=committed)
    emit("shard_complete", shard=directory.name, shots=stop - start, new_shots=committed, submitted=submitted)


def open_run(prepared, build, run):
    manifest = json.loads((run / "manifest.json").read_text())
    expected = make_manifest(prepared, build, manifest["shots"], manifest["checkpoint_shots"])
    if manifest != expected:
        raise ValueError("Run manifest differs from the active environment")
    return manifest


def execute(prepared, build, run, workers, rank, nodes):
    manifest = open_run(prepared, build, run)
    if not 1 <= nodes <= 3 or not 0 <= rank < nodes or workers < 1:
        raise ValueError("Invalid node index, number of nodes, or worker count")
    specs = manifest["config"]["execution"]
    n_shards = specs["shards"]
    chunk_size = manifest["checkpoint_shots"]
    n_blocks = (manifest["shots"] + chunk_size - 1) // chunk_size
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("fork"),
        initializer=initialize_worker, initargs=(prepared, build, manifest),
    ) as executor:
        for shard in range(rank, n_shards, nodes):
            start = min(manifest["shots"], (shard * n_blocks // n_shards) * chunk_size)
            stop = min(manifest["shots"], ((shard + 1) * n_blocks // n_shards) * chunk_size)
            if start < stop:
                run_shard(executor, run / "shards" / f"{shard:02d}", start, stop, chunk_size, workers)
    emit("rank_complete", rank=rank, nodes=nodes, worker_peak_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)


def timing(prepared, build, run, limit):
    with lock(run / ".timing.lock"):
        measure_timing(prepared, build, run, limit)


def measure_timing(prepared, build, run, limit):
    if limit < 1:
        raise ValueError("Timing sample size must be positive")
    if (run / "timing.npz").exists():
        raise FileExistsError("timing.npz already exists")
    manifest = open_run(prepared, build, run)
    initialize_worker(prepared, build, manifest)
    _, _, _, decoders, config = STATE
    count = min(limit, manifest["shots"])
    ids = np.linspace(0, manifest["shots"] - 1, count, dtype=np.int64)
    shape = count, len(ARMS)
    cpu = np.empty(shape, dtype=np.int64)
    iterations = np.empty(shape, dtype=np.uint16)
    selection = np.full(shape, np.nan)
    update = np.full(shape, np.nan)
    workspace = np.array([decoder.workspace_bytes for decoder in decoders[:-1]] + [np.nan])
    for shot, syndrome, _ in sample_rows(0, min(8, manifest["shots"])):
        seed = field_seed(shot, config["memory_root_seed"])
        for decoder in decoders[:-1]:
            decoder.decode(syndrome, seed)
        relay_decode(decoders[-1], syndrome)
    for row, shot in enumerate(ids):
        shot, syndrome, _ = next(sample_rows(int(shot), int(shot) + 1))
        seed = field_seed(shot, config["memory_root_seed"])
        for col in np.roll(np.arange(len(ARMS)), row % len(ARMS)):
            decoder = decoders[col]
            baseline = col == len(ARMS) - 1
            begin = time.process_time_ns()
            result = relay_decode(decoder, syndrome) if baseline else decoder.decode(syndrome, seed)
            cpu[row, col] = time.process_time_ns() - begin
            iterations[row, col] = result[2]
            if not baseline and result[2] > config["decoder"]["initial_iterations"]:
                measured = decoder.decode(syndrome, seed, False, True)
                if measured[1:3] != result[1:3] or not np.array_equal(measured[0], result[0]):
                    raise ValueError("Timing instrumentation changed decoder results")
                selection[row, col] = measured[3]["selection_cpu_ns"]
                update[row, col] = measured[3]["variable_update_cpu_ns"]
    atomic_write(run / "timing.npz", lambda stream: np.savez_compressed(
        stream, shot_id=ids, cpu_ns=cpu, iterations=iterations,
        selection_cpu_ns=selection, variable_update_cpu_ns=update, workspace_bytes=workspace,
    ))
    emit("timing_complete", shots=count, workspace_bytes=workspace[:-1].tolist(),
         main_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["init", "run", "time"])
    parser.add_argument("prepared", type=lambda path: Path(path).resolve())
    parser.add_argument("build", type=lambda path: Path(path).resolve())
    parser.add_argument("run", type=lambda path: Path(path).resolve())
    parser.add_argument("--shots", type=int)
    parser.add_argument("--checkpoint-shots", type=int, help="Use smaller chunks for smoke replay tests")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--nodes", type=int, default=1)
    parser.add_argument("--timing-shots", type=int)
    args = parser.parse_args()
    if args.action == "init":
        shots = args.shots or json.loads(CONFIG.read_text())["shots"]
        init_run(args.prepared, args.build, args.run, shots, args.checkpoint_shots)
    elif args.action == "run":
        execute(args.prepared, args.build, args.run, args.workers, args.rank, args.nodes)
    else:
        count = args.timing_shots or json.loads(CONFIG.read_text())["execution"]["timing_shots"]
        timing(args.prepared, args.build, args.run, count)


if __name__ == "__main__":
    cli()
