"""Replay the matched BB144 cohort and checkpoint shared-prefix decoder results."""
from argparse import ArgumentParser
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import hashlib
from importlib import import_module, metadata
import json
import multiprocessing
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
sys.path.append(str(HERE.parent / "selective_disordered_memory"))
from run import atomic_write, emit, lock, prepared_inputs, write_json  # noqa: E402

MODES = ("F", "GL", "GS", "LL", "LS", "LL-LS")
ARMS = tuple(f"{memory}-{mode}" for memory in ("MS", "PDM") for mode in MODES) + ("PDM-INIT-LL-LS",)
LOCAL_ARMS = (3, 4, 5, 9, 10, 11, 12)
STATE = None


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def reference_manifest(previous, config):
    manifest_path = previous / "production" / "manifest.json"
    previous_manifest = json.loads(manifest_path.read_text())
    previous_model = previous_manifest["model"]
    model = json.loads((previous / "prepared" / "provenance.json").read_text())
    expected = config["reference"]
    if (
        previous_manifest["experiment_revision"] != expected["experiment_revision"]
        or previous_manifest["physical_error_rate"] != config["physical_error_rate"]
        or previous_manifest["shots"] != config["shots"]
        or previous_model != model
    ):
        raise ValueError("Previous production point/commit does not match the intended reference")
    for key in ("sample_set_id", "matrix_model_hash", "raw_dem_sha256"):
        if model[key] != expected[key]:
            raise ValueError(f"Reference cohort identity mismatch for {key}")
    if model["matrix_shape"] != [936, 8784] or model["observables"] != 12:
        raise ValueError("Reference is not the exact BB144 Tanner model")
    fingerprint = sha256(manifest_path)
    if fingerprint != expected["production_manifest_sha256"]:
        raise ValueError("Reference result manifest failed SHA-256 verification")
    return previous_manifest, model, fingerprint


def extract_reference(previous, run, shots, previous_manifest):
    """Materialize only the baseline outcomes and iterations, keyed by global shot ID."""
    iteration = np.zeros(shots, dtype=np.uint16)
    outcome = np.full(shots, 255, dtype=np.uint8)
    baseline = previous_manifest["decoders"].index("Relay-BP-1")
    for path in sorted((previous / "production" / "shards").glob("*/*.npz")):
        first = int(path.stem.split("-")[0])
        if first >= shots:
            continue
        with np.load(path, allow_pickle=False) as data:
            ids = data["shot_id"]
            last = int(path.stem.split("-")[1])
            if not np.array_equal(ids, np.arange(first, last, dtype=np.uint64)):
                raise ValueError(f"Invalid reference checkpoint coverage at {path}")
            ids = ids[ids < shots]
            iters = data["iterations"][:len(ids), baseline]
            labels = data["outcome"][:len(ids), baseline]
            if (
                np.any(outcome[ids] != 255) or np.any(labels > 2)
                or np.any(iters < 1) or np.any(iters > 18080)
            ):
                raise ValueError(f"Invalid or repeated reference results at {path}")
            outcome[ids] = labels
            iteration[ids] = iters
    if np.any(outcome == 255):
        raise ValueError("Previous Relay-BP-1 results do not cover the requested shot range")
    expected = json.loads(CONFIG.read_text())
    if shots == expected["shots"] and np.bincount(outcome, minlength=3).tolist() != expected["reference"]["baseline_counts"]:
        raise ValueError("Previous Relay-BP-1 checkpoint counts do not match its accepted analysis")
    atomic_write(run / "baseline.npz", lambda stream: np.savez_compressed(
        stream, shot_id=np.arange(shots, dtype=np.uint64), iterations=iteration, outcome=outcome,
    ))


def current_identity(previous, build, shots, chunk_size):
    config = json.loads(CONFIG.read_text())
    if not 1 <= shots <= config["shots"] or chunk_size < 1:
        raise ValueError("Invalid shot budget or checkpoint size")
    reference, model, reference_sha = reference_manifest(previous, config)
    binary, = build.glob("_adaptive_local_bp*.so")
    identity = {
        "schema": 1, "shots": shots, "decoders": list(ARMS), "config": config,
        "physical_error_rate": config["physical_error_rate"], "checks": 936, "variables": 8784,
        "checkpoint_shots": chunk_size, "model": model, "native_sha256": sha256(binary),
        "reference_manifest_sha256": reference_sha, "baseline": "Relay-BP-1",
        "experiment_revision": subprocess.check_output(
            ["git", "-C", str(HERE), "rev-parse", "HEAD"], text=True,
        ).strip(),
        "packages": {
            name: metadata.version(name)
            for name in ("numpy", "scipy", "stim", "qec-decoder-sim")
        },
        "shot_rng_policy": "BLAKE2b-192 over little-endian root seed and shot ID, personalized BB144-local-v1",
        "outcomes": ["correct_convergence", "wrong_logical_convergence", "non_convergence"],
        "convergence_stage": "0=unconverged, 1=initial, 2..28=20-sweep continuation stages",
    }
    for package, version in identity["packages"].items():
        if package in model["packages"] and version != model["packages"][package]:
            raise ValueError(f"Runtime package differs from reference for {package}")
    return identity, reference


def init_run(previous, build, run, shots, chunk_size):
    manifest, reference = current_identity(previous, build, shots, chunk_size)
    run.mkdir(parents=True, exist_ok=True)
    base = run / "baseline.npz"
    lock_path = run / "manifest.json"
    with lock(run / ".init.lock"):
        if lock_path.exists():
            existing = read_run(previous, build, run)
            if (existing["shots"], existing["checkpoint_shots"]) != (shots, chunk_size):
                raise ValueError("Existing run has a different shot or checkpoint count")
            return
        extract_reference(previous, run, shots, reference)
        manifest["baseline_sha256"] = sha256(base)
        write_json(lock_path, manifest)
    emit("run_initialized", shots=shots, sample_set_id=manifest["model"]["sample_set_id"],
         baseline_sha256=manifest["baseline_sha256"])


def read_run(previous, build, run):
    saved = json.loads((run / "manifest.json").read_text())
    expected, _ = current_identity(previous, build, saved["shots"], saved["checkpoint_shots"])
    expected["baseline_sha256"] = sha256(run / "baseline.npz")
    if saved != expected:
        raise ValueError("Resume rejected because the benchmark source, revision, or runtime changed")
    return saved


def initialize_worker(previous, build, manifest):
    global STATE
    provenance, dem, h, o, priors = prepared_inputs(previous / "prepared")
    if provenance != manifest["model"]:
        raise ValueError("Prepared model identity differs from the verified prior run")
    sys.path.insert(0, str(build))
    native = import_module("_adaptive_local_bp")
    llr = np.log1p(-priors) - np.log(priors)
    decoder = native.Decoder(np.asarray(h.indptr, dtype=np.int64), np.asarray(h.indices, dtype=np.int64),
                             llr, manifest["config"]["decoder"]["maximum_total_iterations"])
    sampler = DemSampler(dem, SamplingIdentity(**provenance["sampling_identity"]), manifest["shots"])
    if sampler.sample_set_id != provenance["sample_set_id"]:
        raise ValueError("Sample set identity differs from previous production")
    STATE = sampler, h, o, decoder, manifest["config"]


def seeds(shot, root):
    material = root.to_bytes(8, "little") + shot.to_bytes(8, "little")
    key = hashlib.blake2b(material, digest_size=24, person=b"BB144-local-v1").digest()
    return tuple(int.from_bytes(key[i:i + 8], "little") for i in (0, 8, 16))


def sample_rows(start, stop):
    sampler, h, _, _, _ = STATE
    for block, segment in sampler.spans(start, stop):
        syndromes = unpack_detectors(block.packed_detectors[segment], h.shape[0]).astype(np.uint8)
        for shot, syndrome, truth in zip(
            range(block.shot_start + segment.start, block.shot_start + segment.stop),
            syndromes, block.actual_obs_value[segment], strict=True,
        ):
            yield shot, syndrome, truth


def classify(correction, converged, syndrome, truth, h, o):
    if correction.shape != (h.shape[1],):
        raise ValueError("Invalid correction size")
    valid = bool(np.array_equal((h @ correction) & 1, syndrome))
    if valid != converged:
        raise ValueError("Decoder flag disagrees with original detector parity")
    wrong = bool(np.any(((o @ correction) & 1) != truth))
    return int(wrong) if valid else 2, wrong


def same_result(a, b):
    return a is b or (a[1:4] == b[1:4] and np.array_equal(a[0], b[0]))


def compute_chunk(start, stop):
    _, h, o, decoder, config = STATE
    policy = config["execution"]
    protocol = config["decoder"]
    size = stop - start, len(ARMS)
    iterations = np.empty(size, dtype=np.uint16)
    depth = np.empty(size, dtype=np.uint32)
    outcome = np.empty(size, dtype=np.uint8)
    logical_error = np.empty(size, dtype=np.bool_)
    convergence_stage = np.zeros(size, dtype=np.uint8)
    diagnostics = []
    for shot, syndrome, truth in sample_rows(start, stop):
        rng = seeds(shot, protocol["rng_root_seed"])
        is_sample = shot % policy["correct_diagnostic_stride"] == 0
        results = decoder.decode_group(syndrome, *rng, is_sample)
        if len(results) != len(ARMS):
            raise ValueError("Grouped decoder returned an unexpected arm count")
        row = shot - start
        prefixes = {}
        for col, result in enumerate(results):
            correction, converged, count, groups, info = result
            if not 1 <= count <= protocol["maximum_total_iterations"] or not count <= groups <= count * h.shape[0]:
                raise ValueError("Decoder returned invalid sweep or dependency depth")
            family = col >= len(MODES)
            if converged and count <= protocol["initial_iterations"] and family in prefixes:
                previous_result, category, wrong = prefixes[family]
                if not same_result(previous_result, result):
                    raise ValueError("Grouped early-stop trajectories disagree within the same prefix")
            else:
                category, wrong = classify(correction, converged, syndrome, truth, h, o)
                if converged and count <= protocol["initial_iterations"]:
                    prefixes[family] = (result, category, wrong)
            iterations[row, col] = count
            depth[row, col] = groups
            outcome[row, col] = category
            logical_error[row, col] = wrong
            initial = protocol["initial_iterations"]
            interval = protocol["iterations_per_stage"]
            if converged:
                convergence_stage[row, col] = 1 if count <= initial else 2 + (count - initial - 1) // interval
            failure_sample = category != 0 and shot % policy["failure_diagnostic_stride"] == 0
            if col in LOCAL_ARMS and count > initial and (is_sample or failure_sample):
                if not is_sample:
                    replay = decoder.decode(syndrome, *rng, col, True)
                    if not same_result(result, replay):
                        raise ValueError("Diagnostics replay changed a native decode result")
                    info = replay[4]
                diagnostics.append({"shot_id": shot, "decoder": ARMS[col], "outcome": category,
                                    "stages": info["stages"]})
    return {
        "shot_id": np.arange(start, stop, dtype=np.uint64),
        "iterations": iterations, "depth": depth, "outcome": outcome, "logical_error": logical_error,
        "converged": outcome != 2, "convergence_stage": convergence_stage,
        "diagnostics_json": np.asarray(json.dumps(diagnostics, separators=(",", ":"), allow_nan=False)),
    }


def pending_chunks(directory, start, stop, size):
    for low in range(start, stop, size):
        high = min(low + size, stop)
        path = directory / f"{low:08d}-{high:08d}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                expected = (high - low, len(ARMS))
                if not np.array_equal(data["shot_id"], np.arange(low, high, dtype=np.uint64)):
                    raise ValueError(f"Invalid checkpoint coverage at {path}")
                if any(data[key].shape != expected for key in ("iterations", "depth", "outcome", "convergence_stage")):
                    raise ValueError(f"Invalid checkpoint data shape at {path}")
            continue
        yield low, high, path


def run_shard(executor, directory, start, stop, chunk_size, workers):
    directory.mkdir(parents=True, exist_ok=True)
    committed = 0
    with lock(directory / ".writer.lock"):
        work = iter(pending_chunks(directory, start, stop, chunk_size))
        pending = {}
        while True:
            for low, high, path in work:
                pending[executor.submit(compute_chunk, low, high)] = low, high, path
                if len(pending) >= 2 * workers:
                    break
            if not pending:
                break
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                low, high, path = pending.pop(future)
                batch = future.result()
                if not np.array_equal(batch["shot_id"], np.arange(low, high, dtype=np.uint64)):
                    raise ValueError("Worker completed an unexpected shot range")
                atomic_write(path, lambda stream: np.savez_compressed(stream, **batch))
                committed += high - low
            if committed % (32 * chunk_size) < len(done) * chunk_size:
                emit("checkpoint", shard=directory.name, new_shots=committed)
    emit("shard_complete", shard=directory.name, shots=stop - start, new_shots=committed)


def execute(previous, build, run, workers, rank, nodes):
    manifest = read_run(previous, build, run)
    if not 1 <= nodes <= 3 or not 0 <= rank < nodes or workers < 1:
        raise ValueError("Invalid rank, node or worker count")
    n_shards = manifest["config"]["execution"]["shards"]
    size = manifest["checkpoint_shots"]
    n_blocks = (manifest["shots"] + size - 1) // size
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork"),
                             initializer=initialize_worker, initargs=(previous, build, manifest)) as pool:
        for shard in range(rank, n_shards, nodes):
            start = min(manifest["shots"], (shard * n_blocks // n_shards) * size)
            stop = min(manifest["shots"], ((shard + 1) * n_blocks // n_shards) * size)
            if start < stop:
                run_shard(pool, run / "shards" / f"{shard:02d}", start, stop, size, workers)
    emit("rank_complete", rank=rank, nodes=nodes, worker_peak_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)


def time_standalone(previous, build, run, limit):
    if limit < 1:
        raise ValueError("Timing sample size must be positive")
    manifest = read_run(previous, build, run)
    with lock(run / ".timing.lock"):
        path = run / "timing.npz"
        if path.exists():
            raise FileExistsError(path)
        initialize_worker(previous, build, manifest)
        _, _, _, decoder, config = STATE
        rng_root = config["decoder"]["rng_root_seed"]
        count = min(limit, manifest["shots"])
        ids = np.linspace(0, manifest["shots"] - 1, count, dtype=np.int64)
        dims = count, len(ARMS)
        cpu_ns = np.empty(dims, dtype=np.int64)
        iterations = np.empty(dims, dtype=np.uint16)
        phase_ns = np.zeros(dims, dtype=np.int64)
        for shot, syndrome, _ in sample_rows(0, min(8, manifest["shots"])):
            rng = seeds(shot, rng_root)
            for col in range(len(ARMS)):
                decoder.decode(syndrome, *rng, col)
        for row, shot in enumerate(ids):
            shot, syndrome, _ = next(sample_rows(int(shot), int(shot) + 1))
            rng = seeds(shot, rng_root)
            # Rotate the timed execution order, and instrument only after timing all arms.
            results = [None] * len(ARMS)
            for col in np.roll(np.arange(len(ARMS)), row % len(ARMS)):
                begin = time.process_time_ns()
                result = decoder.decode(syndrome, *rng, int(col))
                cpu_ns[row, col] = time.process_time_ns() - begin
                iterations[row, col] = result[2]
                results[col] = result
            for col, result in enumerate(results):
                if result[2] > 60 and col not in (0, 6):
                    repeat = decoder.decode(syndrome, *rng, col, False, True)
                    if not same_result(result, repeat):
                        raise ValueError("Instrumented single-decoder timing changed the result")
                    phase_ns[row, col] = repeat[4]["schedule_cpu_ns"]
        atomic_write(path, lambda stream: np.savez_compressed(
            stream, shot_id=ids, iterations=iterations, cpu_ns=cpu_ns, schedule_cpu_ns=phase_ns,
        ))
    emit("timing_complete", shots=count, main_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def cli():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["init", "run", "time"])
    for dest in ("previous", "build", "run"):
        parser.add_argument(dest, type=lambda name: Path(name).resolve())
    parser.add_argument("--shots", type=int)
    parser.add_argument("--checkpoint-shots", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--nodes", type=int, default=1)
    parser.add_argument("--timing-shots", type=int)
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text())
    if args.action == "init":
        init_run(args.previous, args.build, args.run, args.shots or config["shots"],
                 args.checkpoint_shots or config["execution"]["checkpoint_shots"])
    elif args.action == "run":
        execute(args.previous, args.build, args.run, args.workers, args.rank, args.nodes)
    else:
        time_standalone(args.previous, args.build, args.run, args.timing_shots or config["execution"]["timing_shots"])


if __name__ == "__main__":
    cli()
