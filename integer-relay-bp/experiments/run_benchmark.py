"""Decode matched offline physical samples and publish restartable point records."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import fcntl
from importlib import import_module, metadata
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import tempfile
import time

from campaign import EXECUTION, PACKAGE, RELAY, decoder_options
from prepare_dataset import acquire, digest

WORKER = None
CHECKPOINT_FIELDS = ("shot_id", "iterations", "leg", "unsatisfied", "outcome", "logical_xor")


def atomic_write(path, write):
    fd, tmp = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
        dir_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    finally:
        Path(tmp).unlink(missing_ok=True)


def write_json(path, data):
    atomic_write(path, lambda file: file.write(
        (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode(),
    ))


@contextmanager
def lease(path, start=0, length=0, nonblocking=False):
    with path.open("ab") as handle:
        operation = fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblocking else 0)
        fcntl.lockf(handle, operation, length, start, os.SEEK_SET)
        yield


def environment(options):
    if options["arithmetic"] == "existing":
        module = import_module("relay_bp")
        package = metadata.distribution("relay-bp")
        binaries = sorted(
            str(entry) for entry in package.files or () if str(entry).endswith((".so", ".pyd"))
        )
        implementation = {
            "package": "relay-bp",
            "version": package.version,
            "origin": str(Path(module.__file__).resolve()),
            "binary_sha256": {
                name: digest(Path(package.locate_file(name)).read_bytes()) for name in binaries
            },
        }
    else:
        module = import_module("_integer_relay_bp")
        binary = Path(module.__file__).resolve()
        implementation = {
            "package": "_integer_relay_bp", "origin": str(binary),
            "binary_sha256": digest(binary.read_bytes()),
        }
    return {
        "source_revision": subprocess.check_output(
            ["git", "-C", str(PACKAGE), "rev-parse", "HEAD"], text=True,
        ).strip(),
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "packages": {name: metadata.version(name) for name in ("numpy", "scipy", "stim", "qec-decoder-sim")},
        "implementation": implementation,
    }


def point_manifest(point, dataset, p, name, fmt, stage, lo, hi, checkpoint, packed):
    from prepare_dataset import verify

    model = verify(dataset, p)
    provenance = {
        key: model[key] for key in (
            "sample_set_id", "sampling_identity", "circuit_sha256", "raw_dem_sha256",
            "matrix_model_hash", "matrix_file_sha256", "source_recipe",
            "parent_circuit_sha256", "noise_substitution_witness_sha256",
            "raw_logical_only_mechanisms", "terminal_readout", "parameters",
        )
    }
    provenance["offline_sampling"] = "packed" if packed else "replay"
    provenance["sample_witness_sha256"] = model.get("sample_witness_sha256")
    quantization = prior_stats(dataset, fmt)
    families = fmt["families"]
    expected = {
        "schema": 1, "physical_error_rate": p, "configuration": name,
        "stage": stage, "family": families[0], "families": families,
        "format": {key: value for key, value in fmt.items() if key not in ("families", "aliases")},
        "aliases": fmt.get("aliases", []),
        "start": lo, "shots": hi - lo, "stop": hi, "checkpoint_shots": checkpoint,
        "n_observables": model["n_observables"], "graph": {
            key: model[key] for key in (
                "n_variables", "n_checks", "n_edges", "max_variable_degree", "max_check_degree",
                "raw_dem_sha256",
            )
        },
        "dataset": provenance, "environment": environment(fmt),
        "relay": RELAY, "maximum_total_iterations": RELAY["maximum_total_iterations"],
        "seed": RELAY["existing_relay_seed"] if fmt["arithmetic"] == "existing" else RELAY["integer_memory_seed"],
        "diagnostic_seed": EXECUTION["diagnostic_seed"], "prior_quantization": quantization,
    }
    point.mkdir(parents=True, exist_ok=True)
    path = point / "manifest.json"
    with lease(point / ".manifest.lock"):
        if path.exists():
            if json.loads(path.read_text()) != expected:
                raise ValueError(f"Existing run identity differs at {path}")
        else:
            write_json(path, expected)
    return expected


def prior_stats(dataset, options):
    if options["arithmetic"] != "integer":
        return None
    import numpy as np

    with np.load(dataset / "model.npz", allow_pickle=False) as model:
        probabilities = model["probabilities"]
    qmax = (1 << options["magnitude_bits"]) - 1
    llr = np.log((1 - probabilities) / probabilities)
    rounded = np.floor(options["llr_scale"] * llr + 0.5)
    quantized = np.minimum(qmax, rounded).astype(np.int64)
    before, after = len(np.unique(llr)), len(np.unique(quantized))
    return {
        "variables": len(llr), "original_distinct": before, "quantized_distinct": after,
        "distinctions_lost_fraction": (before - after) / before,
        "prior_clipped_count": int((rounded > qmax).sum()),
        "prior_at_qmax_count": int((quantized == qmax).sum()),
        "prior_occupancy": np.bincount(quantized, minlength=qmax + 1).tolist(),
    }


class Worker:
    def __init__(self, dataset, sample, fmt, budget):
        import numpy as np
        from scipy.sparse import csr_matrix
        from packed_samples import PackedSamples, sampler

        with np.load(dataset / "model.npz", allow_pickle=False) as model:
            priors = model["probabilities"]
            matrices = [
                csr_matrix(
                    (np.ones(len(model[f"{name}_indices"]), dtype=np.uint8),
                     model[f"{name}_indices"], model[f"{name}_indptr"]),
                    shape=(len(model[f"{name}_indptr"]) - 1, len(priors)),
                )
                for name in ("h", "o")
            ]
        self.h, self.o = matrices
        self.packed = sample["offline_sampling"] == "packed"
        self.sampler = (PackedSamples(dataset, sample, self.h.shape[0], self.o.shape[0], budget)
                        if self.packed else sampler(dataset, sample, budget))
        self.existing = fmt["arithmetic"] == "existing"
        if self.existing:
            self.decoder = import_module("relay_bp").RelayDecoderF64(
                self.h, priors, alpha=1.0, gamma0=RELAY["initial_memory_strength"],
                pre_iter=RELAY["initial_leg_iterations"], set_max_iter=RELAY["subsequent_leg_iterations"],
                num_sets=RELAY["maximum_subsequent_legs"], stop_nconv=RELAY["solutions_requested"],
                gamma_dist_interval=tuple(RELAY["continuous_gamma_interval"]),
                seed=RELAY["existing_relay_seed"],
            )
        else:
            self.decoder = import_module("_integer_relay_bp").Decoder(
                self.h.indptr.astype(np.int64), self.h.indices.astype(np.int64),
                priors, decoder_options(fmt),
            )

    def samples(self, start, stop):
        import numpy as np
        from qec_decoder_sim.benchmark.sampling import unpack_detectors

        if self.packed:
            yield from self.sampler.spans(start, stop)
            return
        for block, portion in self.sampler.spans(start, stop):
            syndromes = unpack_detectors(
                block.packed_detectors[portion], self.h.shape[0],
            ).astype(np.uint8)
            yield syndromes, block.actual_obs_value[portion]

    def decode(self, syndromes, ids, timing=False):
        import numpy as np

        if not self.existing:
            if timing:
                return self.decoder.decode_batch_timed(syndromes, ids)
            return self.decoder.decode_batch(syndromes, ids)
        elapsed, records = [], []
        for syndrome in syndromes:
            if timing:
                start = time.process_time_ns()
            decoded = self.decoder.decode_detailed(syndrome)
            if timing:
                elapsed.append(time.process_time_ns() - start)
            records.append(decoded)
        correction = np.stack([row.decoding for row in records], dtype=np.uint8)
        iterations = np.array([row.iterations for row in records], dtype=np.uint16)
        if any(row.success != np.array_equal(row.decoded_detectors, s) for row, s in zip(records, syndromes)):
            raise ValueError("Historical decoder success disagrees with its reported detector prediction")
        unsatisfied = np.array([
            np.count_nonzero(row.decoded_detectors != s) for row, s in zip(records, syndromes)
        ], dtype=np.uint16)
        leg = np.where(iterations <= 80, 1, 2 + (np.maximum(iterations, 81) - 81) // 60)
        result = correction, iterations, leg, unsatisfied
        if timing:
            return (*result, np.asarray(elapsed, dtype=np.uint64), iterations)
        return result

    def evaluate(self, syndromes, truth, decoded):
        import numpy as np

        correction, iterations, leg, reported_unsatisfied = map(np.asarray, decoded)
        if correction.shape != (len(syndromes), self.h.shape[1]) or np.any(correction > 1):
            raise ValueError("Decoder returned an invalid binary fault vector")
        cap = RELAY["maximum_total_iterations"]
        agreement = (self.h @ correction.T & 1).T == syndromes
        unsatisfied = np.count_nonzero(~agreement, axis=1).astype(np.uint16)
        if not np.array_equal(reported_unsatisfied, unsatisfied):
            raise ValueError("Native unsatisfied check count disagrees with original H")
        if np.any((iterations < 1) | (iterations > cap)) or np.any((unsatisfied != 0) & (iterations != cap)):
            raise ValueError("Decoder returned an invalid stopping iteration")
        canonical_leg = np.where(iterations <= 80, 1, 2 + (np.maximum(iterations, 81) - 81) // 60)
        if np.any((canonical_leg != leg) & (unsatisfied == 0)):
            raise ValueError("Decoder returned an invalid first-convergence leg")
        mismatches = (self.o @ correction.T & 1).T != truth
        bits = np.left_shift(np.uint16(1), np.arange(self.o.shape[0], dtype=np.uint16))
        logical_xor = mismatches.astype(np.uint16) @ bits
        logical_xor[unsatisfied != 0] = 0
        return {
            "iterations": iterations.astype(np.uint16),
            "leg": np.where(unsatisfied == 0, canonical_leg, 0).astype(np.uint16),
            "unsatisfied": unsatisfied, "logical_xor": logical_xor,
            "outcome": np.where(unsatisfied != 0, 2, logical_xor != 0).astype(np.uint8),
        }


def initialize(*args):
    global WORKER
    WORKER = Worker(*args)


def compute(task):
    import numpy as np

    start, stop = task
    collected = []
    for syndromes, truth in WORKER.samples(start, stop):
        ids = np.arange(start, start + len(syndromes), dtype=np.uint64)
        result = WORKER.evaluate(syndromes, truth, WORKER.decode(syndromes, ids))
        collected.append({"shot_id": ids, **result})
        start += len(ids)
    return {field: np.concatenate([item[field] for item in collected]) for field in CHECKPOINT_FIELDS}


def checkpoint_valid(path, start, stop):
    import numpy as np

    with np.load(path, allow_pickle=False) as saved:
        if not np.array_equal(saved["shot_id"], np.arange(start, stop, dtype=np.uint64)):
            raise ValueError(f"Invalid checkpoint coverage: {path}")
        for key in CHECKPOINT_FIELDS:
            if saved[key].shape != (stop - start,):
                raise ValueError(f"Invalid checkpoint field {key}: {path}")


def compatible_prefix(reuse, manifest):
    if reuse is None:
        return 0
    saved = json.loads((reuse / "manifest.json").read_text())
    keys = (
        "physical_error_rate", "configuration", "start", "checkpoint_shots",
        "format", "dataset", "environment", "relay", "seed",
    )
    if saved["stage"] != "pilot" or any(saved[key] != manifest[key] for key in keys):
        raise ValueError(f"Pilot checkpoint identity differs at {reuse}")
    return saved["stop"]


def run(root, dataset_root, stage, p, name, fmt, lo, hi, start, stop, workers, checkpoint,
        reuse_root=None, packed=False):
    import numpy as np

    if not lo <= start < stop <= hi or (start - lo) % checkpoint or (
        stop != hi and (stop - lo) % checkpoint
    ):
        raise ValueError("Requested range is outside the stage or splits a checkpoint")
    acquire(dataset_root, p)
    dataset = dataset_root / str(p)
    point = root / "points" / str(p) / name
    manifest = point_manifest(point, dataset, p, name, fmt, stage, lo, hi, checkpoint, packed)
    args = dataset, manifest["dataset"], fmt, hi
    step = EXECUTION["task_shots"]
    t0 = time.monotonic()
    new_shots, reused_shots = 0, 0
    result_cpu = resource.getrusage(resource.RUSAGE_CHILDREN)
    process_cpu = time.process_time()
    if reuse_root is not None and stage != "primary":
        raise ValueError("Compatible pilot data can only supply the primary prefix")
    reuse = reuse_root / "points" / str(p) / name if reuse_root is not None else None
    prefix_end = compatible_prefix(reuse, manifest)
    with lease(point / ".run.lock", start, stop - start, nonblocking=True):
        ranges = []
        for lower in range(start, stop, checkpoint):
            upper = min(stop, lower + checkpoint)
            path = point / f"chunk-{lower:012}.npz"
            if path.exists():
                checkpoint_valid(path, lower, upper)
            elif upper <= prefix_end:
                source = reuse / path.name
                checkpoint_valid(source, lower, upper)
                os.link(source, path)
                reused_shots += upper - lower
            else:
                ranges.append((lower, upper, path))
        if ranges:
            if workers == 1:
                initialize(*args)
                execute = map
                pool = None
            else:
                pool = ProcessPoolExecutor(max_workers=workers, initializer=initialize, initargs=args)
                execute = pool.map
            try:
                for idx in range(0, len(ranges), 2):
                    window = ranges[idx:idx + 2]
                    tasks = [
                        (cursor, min(cursor + step, upper))
                        for lower, upper, _ in window for cursor in range(lower, upper, step)
                    ]
                    results = iter(execute(compute, tasks))
                    for lower, upper, path in window:
                        records = [next(results) for _ in range(lower, upper, step)]
                        row = {
                            field: np.concatenate([item[field] for item in records])
                            for field in CHECKPOINT_FIELDS
                        }
                        atomic_write(path, lambda out: np.savez_compressed(out, **row))
                        new_shots += upper - lower
                        print(json.dumps({"event": "checkpoint", "configuration": name,
                                          "p": p, "start": lower, "stop": upper}), flush=True)
            finally:
                if pool is not None:
                    pool.shutdown(cancel_futures=True)
    resources = resource.getrusage(resource.RUSAGE_CHILDREN)
    seconds = time.process_time() - process_cpu + (
        resources.ru_utime + resources.ru_stime - result_cpu.ru_utime - result_cpu.ru_stime
    )
    receipt = {"event": "range_complete", "configuration": name, "p": p, "start": start,
               "stop": stop, "new_shots": new_shots, "reused_pilot_shots": reused_shots,
               "decoder_cpu_seconds": seconds,
               "seconds": time.monotonic() - t0, "workers": workers,
               "peak_worker_rss_kib": max(resources.ru_maxrss, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)}
    print(json.dumps(receipt), flush=True)
    return receipt


def timing(root, datasets, p, name, fmt, hi, count=EXECUTION["timing_shots"]):
    import numpy as np

    path = root / "points" / str(p) / name
    manifest = json.loads((path / "manifest.json").read_text())
    worker = Worker(datasets / str(p), manifest["dataset"], fmt, hi)
    parts = []
    start = 0
    for syndromes, _ in worker.samples(0, min(count, hi)):
        ids = np.arange(start, start + len(syndromes), dtype=np.uint64)
        if start == 0:
            worker.decode(syndromes[:1], ids[:1])
        _, iterations, _, _, elapsed, *executed = worker.decode(syndromes, ids, timing=True)
        parts.append((ids, iterations, np.asarray(elapsed) * 1e-9,
                      executed[0] if executed else iterations))
        start += len(syndromes)
    names = ("shot_id", "iterations", "seconds", "executed_iterations")
    data = dict(zip(names, map(np.concatenate, zip(*parts))))
    details = {
        "architecture": platform.machine(),
        "cpu": next((x.split(":", 1)[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines()
                     if x.startswith("model name")), platform.processor()),
        "native": manifest["environment"]["implementation"],
        "clock": "process CPU around Rust binding" if worker.existing else "native monotonic decode-only",
    }
    data["timing_environment"] = np.asarray(json.dumps(details, sort_keys=True))
    atomic_write(path / "timing.npz", lambda stream: np.savez_compressed(stream, **data))
