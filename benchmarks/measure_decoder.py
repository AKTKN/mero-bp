"""Measure one installed MERO-BP decoder or one bounded native pilot in a fresh process."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import statistics
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter, sleep
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
MIB = 1024**2


def _rss(process):
    return {
        "rss_bytes": process.memory_info().rss,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if sys.platform == "darwin" else 1024),
        "threads": process.num_threads(),
    }


def _digest(*arrays):
    hasher = hashlib.sha256()
    for array in arrays:
        hasher.update(array.tobytes(order="C"))
    return hasher.hexdigest()


def _wheel_hash(path, package_dir):
    if path is None:
        return None
    with ZipFile(path) as wheel:
        members = [Path(info.filename) for info in wheel.infolist()
                   if not info.is_dir() and Path(info.filename).parts[0] == "mero_bp"]
        if not any(member.name.startswith("_core.") for member in members):
            raise ValueError("Expected a MERO-BP binary wheel")
        for member in members:
            installed = package_dir.joinpath(*member.parts[1:])
            if installed.read_bytes() != wheel.read(member.as_posix()):
                raise ValueError(f"Loaded package does not match candidate wheel at {member}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _spec(args):
    from qec_decoder_sim.benchmark import ExperimentSpec

    config = args.config or ROOT / "configs" / (
        f"cluster_{args.family}.yaml" if args.view == "z_only"
        else f"smoke_{args.family}_minimal.yaml"
    )
    original = ExperimentSpec.from_yaml(config)
    case, = (case for case in original.cases if case.mode == args.view)
    point = max(original.points, key=lambda point: point.p)
    return replace(original, points=(point,), cases=(case,), sampling=replace(
        original.sampling, shots_per_point=args.shots,
    ))


def _timing(samples, work):
    median = statistics.median(samples)
    return {
        "seconds": samples,
        "median_seconds": median,
        "seconds_range": [min(samples), max(samples)],
        "shots_per_second_at_median": work / median,
    }


def _constructor(args, process):
    from qec_decoder_sim.benchmark.adapters import create_decoder
    from qec_decoder_sim.benchmark.prepare import prepare_point

    spec = _spec(args)
    point, = spec.points
    case, = spec.cases
    before = perf_counter()
    view = prepare_point(point, spec.cases).views[case.mode]
    preparation_seconds = perf_counter() - before
    before_construct = _rss(process)
    before = perf_counter()
    native = create_decoder(case, view)
    elapsed = perf_counter() - before
    return {
        "preparation_seconds": preparation_seconds,
        "constructor_seconds": elapsed,
        "before_constructor": before_construct,
        "after_constructor": _rss(process),
        "owned_workspace_bytes": native.decoder.working_memory_bytes(),
        "parameters_sha256": native.decoder.parameters_sha256,
        "weight_artifact": native.weight_artifact,
        "weight_model_hash": native.descriptor.correction_weight.model_hash,
    }


def _decoder(args, process):
    import numpy as np
    from scipy.sparse import csr_matrix

    from mero_bp import MeroBPDecoder
    from mero_bp.decoder import _derive_ids
    from qec_decoder_sim.benchmark.dem import dem_matrices
    from qec_decoder_sim.benchmark.prepare import prepare_point
    from qec_decoder_sim.benchmark.sampling import DemSampler, unpack_detectors
    from qec_decoder_sim.benchmark.serial import PointPlan

    sampling_seconds = hashing_seconds = 0.0
    input_identity = {}
    if args.family == "bb144":
        before = perf_counter()
        fixtures = ROOT / "tests" / "fixtures"
        with np.load(fixtures / "bb144_graph.npz") as graph:
            m, n, k = (int(graph[f"num_{key}"]) for key in ("checks", "variables", "observables"))
            h = csr_matrix((np.ones(len(graph["check_indices"]), dtype=np.uint8),
                            graph["check_indices"], graph["check_indptr"]), shape=(m, n))
            o = csr_matrix((np.ones(len(graph["observable_indices"]), dtype=np.uint8),
                            graph["observable_indices"], graph["observable_indptr"]), shape=(k, n))
            prior = graph["prior_llr"]
        with np.load(fixtures / "bb144_shots.npz") as samples:
            selected = slice(None) if args.history == "all" else slice(0, 1)
            detectors = samples["syndromes_packed"][selected]
            ids = samples["shot_ids"][selected]
            expected = (
                samples["expected_predictions_packed"][selected],
                samples["expected_iterations"][selected],
                samples["expected_converged"][selected],
            )
        format = "llr"
        packed = True
        graph_seconds = perf_counter() - before
        input_identity = {"archive": "bb144", "physical_shot_ids": ids.tolist()}
    else:
        before = perf_counter()
        spec = _spec(args)
        point, = spec.points
        case, = spec.cases
        prepared = prepare_point(point, spec.cases)
        view = prepared.views[case.mode]
        matrices = dem_matrices(view.raw_dem)
        h, o, prior = matrices.H, matrices.O, matrices.priors
        graph_seconds = perf_counter() - before
        plan = PointPlan(prepared, spec.sampling, spec.cases)

        before = perf_counter()
        sampler = DemSampler(prepared.sampling_model.raw_dem, plan.sampling_identity, args.shots)
        detectors = np.concatenate([
            np.take(unpack_detectors(block.packed_detectors[selection],
                                     prepared.sampling_model.num_detectors),
                    view.detector_map, axis=1)
            for block, selection in sampler.spans(0, args.shots)
        ])
        sampling_seconds = perf_counter() - before
        before = perf_counter()
        ids = _derive_ids(detectors, h.shape[0], False)
        hashing_seconds = perf_counter() - before
        format = "probability"
        packed = False
        input_identity = {
            "point": point.to_dict(),
            "view": case.mode,
            "view_model_hash": view.model_hash,
            "sample_set_id": plan.sample_set_id,
            "sampling_identity": asdict(plan.sampling_identity),
        }

    before_construct = _rss(process)
    before = perf_counter()
    decoder = MeroBPDecoder(h, o, prior, prior_format=format)
    constructor_seconds = perf_counter() - before
    after_construct = _rss(process)
    private = decoder._core

    def public_call():
        return decoder.decode_batch(detectors, shot_ids=ids if packed else None,
                                    bit_packed=packed, output_bit_packed=packed)

    def native_call():
        return private.decode_batch(detectors, ids, packed, packed, False)

    public_result = public_call()
    reference = native_call()
    for public, native in zip((public_result.estimated_observables, public_result.correction_weight,
                               public_result.iterations, public_result.converged), reference[:4]):
        np.testing.assert_array_equal(public, native)
    if packed:
        for value, golden in zip((reference[0], reference[2], reference[3]), expected):
            np.testing.assert_array_equal(value, golden)

    public_times, native_times, rss = [], [], []
    for _ in range(args.repeats):
        before = perf_counter()
        public_call()
        public_times.append(perf_counter() - before)
        before = perf_counter()
        native_call()
        native_times.append(perf_counter() - before)
        rss.append(_rss(process))
    return {
        "input_identity": input_identity,
        "input_sha256": _digest(detectors, ids),
        "output_sha256": _digest(*reference[:4]),
        "dimensions": {"M": h.shape[0], "N": h.shape[1], "E": h.nnz, "K": o.shape[0], "F": o.nnz},
        "parameters_sha256": decoder.parameters_sha256,
        "batch_shots": len(detectors),
        "repeats": args.repeats,
        "completed_iterations_per_batch": int(np.sum(reference[2], dtype=np.uint64)),
        "iterations_histogram": dict(Counter(map(int, reference[2]))),
        "nonconverged": int(np.count_nonzero(~reference[3])),
        "graph_preparation_seconds": graph_seconds,
        "constructor_seconds": constructor_seconds,
        "sampling_projection_seconds": sampling_seconds,
        "content_hashing_seconds": hashing_seconds,
        "public_batch": _timing(public_times, len(detectors)),
        "cpp_batch_with_numpy_boundary": _timing(native_times, len(detectors)),
        "owned_workspace_bytes": decoder.working_memory_bytes(),
        "owned_memory_breakdown": decoder.memory_breakdown(),
        "before_constructor": before_construct,
        "after_constructor": after_construct,
        "after_timed_pairs": rss,
    }


def _native(args, process):
    from mero_bp.benchmark.run import _workspace_cap, measurement_identity, resolved_scratch
    from mero_bp.integrations.qec_decoder_sim import CONVERGED, ITERATIONS
    from qec_decoder_sim.benchmark import run
    from qec_decoder_sim.benchmark.runtime.resources import discover_resources
    from qec_decoder_sim.benchmark.statistics import count_batch

    initial = _spec(args)
    resources = discover_resources()
    if args.cpus > resources.cpu_limit:
        raise ValueError(
            f"Pilot requests {args.cpus} CPUs but only {resources.cpu_limit} are available"
        )
    spec = replace(initial, execution=replace(
        initial.execution, cpus=args.cpus,
        memory_limit=min(initial.execution.memory_limit or 1536 * MIB, resources.memory_limit),
        tuning=replace(
            initial.execution.tuning, task_shots=args.task_shots,
            decoder_microbatch_shots=args.microbatch, max_in_flight_tasks=args.in_flight,
        ),
    ), storage=replace(initial.storage, path=args.run_dir.resolve(), compaction=False))
    if args.run_dir.exists():
        raise FileExistsError(f"Choose a new bounded pilot path. {args.run_dir} exists")

    worker_peaks = {}
    measurements = Counter()
    commits = []
    preflight = {}

    def observe(event):
        kind = event["event"]
        if kind == "preflight":
            preflight.update(event)
        if kind in {"submitted", "completed"}:
            for key in ("reserved_bytes", "in_flight"):
                measurements[f"peak_{key}"] = max(measurements[f"peak_{key}"], event[key])
        if kind == "completed":
            pid = event["worker_pid"]
            worker_peaks[pid] = max(worker_peaks.get(pid, 0), event["peak_rss_bytes"])
            for key in ("sampling_seconds", "writer_seconds", "setup_seconds"):
                measurements[key] += event[key]
            measurements["decoder_seconds"] += sum(event["decoder_seconds"].values())
            measurements["completed_tasks"] += 1
        if kind == "commit":
            fields = ("elapsed_seconds", "decoder_rows", "generation")
            commits.append({key: event[key] for key in fields})
        if kind in {"point_end", "run_checkpointed"}:
            measurements["peak_writer_buffered_bytes"] = max(
                measurements["peak_writer_buffered_bytes"], event["writer_peak_buffered_bytes"],
            )

    with resolved_scratch(spec, args.scratch_base) as resolved, _workspace_cap(64 * MIB):
        before = perf_counter()
        result = run(resolved, revision=args.revision, on_progress=observe)
        elapsed = perf_counter() - before
        coordinator = _rss(process)
        summary = result.summary
        if not summary["complete"] or summary["decoder_rows"] != args.shots:
            raise ValueError("Native pilot did not commit the requested coverage")
        observation = json.loads((result.path / "runtime_observations.json").read_text())
        plan = json.loads((result.path / "runtime_plan.json").read_text())
        files = [file for file in result.path.rglob("*") if file.is_file()]
        durable_bytes = sum(file.stat().st_size for file in files)

        counts = Counter()
        iterations = Counter()
        keyed_hash_sum = 0
        before_io = process.io_counters()
        before = perf_counter()
        for batch in result.iter_batches(decoder="mero_bp"):
            addition = count_batch(batch)
            decoded = batch.decoder
            complete = decoded.metadata[CONVERGED]
            steps = decoded.metadata[ITERATIONS]
            counts.update(shots=addition.n, errors=addition.k, nonconverged=int((~complete).sum()))
            iterations.update(map(int, steps))
            fields = (batch.actual_obs_value, decoded.estimated_obs_value,
                      decoded.correction_weight, steps, complete)
            for index, values in enumerate(zip(*fields), start=batch.shot_start):
                row_hash = hashlib.sha256(index.to_bytes(8, "little"))
                for value in values:
                    row_hash.update(value.tobytes(order="C"))
                keyed_hash_sum += int.from_bytes(row_hash.digest(), "big")
                keyed_hash_sum %= 1 << 256
        scan_seconds = perf_counter() - before
        after_io = process.io_counters()
        completed_on_reopen = 0

        def observe_reopen(event):
            nonlocal completed_on_reopen
            completed_on_reopen += event["event"] == "completed"

        before = perf_counter()
        resumed = run(resolved, revision=args.revision, on_progress=observe_reopen)
        reopen_seconds = perf_counter() - before
        if completed_on_reopen or resumed.summary != summary:
            raise ValueError("Completed-run reopen changed counts or re-executed shots")
        identity = measurement_identity(resolved)

    return {
        "resolved_config": spec.to_dict(),
        "run_id": result.manifest["run_id"],
        "sample_set_id": result.manifest["points"][0]["sample_set_id"],
        "measurement_identity": identity,
        "native_preflight": preflight,
        "native_plan": plan,
        "native_runtime_observations": observation,
        "elapsed_seconds": elapsed,
        "end_to_end_shots_per_second": args.shots / elapsed,
        "coordinator_after_run": coordinator,
        "worker_peak_rss_bytes_by_pid": worker_peaks,
        "native_events": dict(measurements),
        "commits": commits,
        "durable_files": len(files),
        "durable_bytes": durable_bytes,
        "parquet_bytes_per_row": observation["durable_parquet_bytes"] / args.shots,
        "analysis_scan_seconds": scan_seconds,
        "analysis_scan_kernel_read_bytes": after_io.read_bytes - before_io.read_bytes,
        "analysis_scan_logical_read_bytes": after_io.read_chars - before_io.read_chars,
        "completed_reopen_seconds": reopen_seconds,
        "counts": dict(counts),
        "iterations_histogram": dict(iterations),
        "shot_keyed_row_sha256_sum": f"{keyed_hash_sum:064x}",
    }


def _child(args):
    import psutil

    import mero_bp

    process = psutil.Process()
    wheel_hash = _wheel_hash(args.wheel, Path(mero_bp.__file__).parent)
    marker = args.child_report.with_suffix(".measuring")
    marker.touch()
    try:
        measure = {"constructor": _constructor, "decoder": _decoder, "native": _native}[args.mode]
        report = measure(args, process)
    finally:
        marker.unlink()

    from mero_bp.benchmark.run import _cpu_model, installed_identity
    from qec_decoder_sim.benchmark.runtime.resources import discover_resources

    return {
        "mode": args.mode,
        "family": args.family,
        "wheel_sha256": wheel_hash,
        "package_path": mero_bp.__file__,
        "installed_identity": installed_identity(),
        "cpu_model": _cpu_model(),
        "resource_discovery": asdict(discover_resources()),
        "measurement": report,
    }


def _isolated(args):
    import psutil

    env = {**os.environ, **dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                        "MKL_NUM_THREADS", "BLIS_NUM_THREADS"), "1")}
    with tempfile.TemporaryDirectory(prefix="mero-profile-") as tmp:
        report_path = Path(tmp) / "report.json"
        marker = report_path.with_suffix(".measuring")
        command = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:],
                   "--child-report", str(report_path)]
        worker = subprocess.Popen(command, env=env)
        peaks = Counter()
        try:
            process = psutil.Process(worker.pid)
            while worker.poll() is None:
                try:
                    with process.oneshot():
                        peaks["samples"] += 1
                        threads = process.num_threads()
                        rss = process.memory_info().rss
                        peaks["peak_target_threads"] = max(peaks["peak_target_threads"], threads)
                        peaks["peak_target_rss_bytes"] = max(peaks["peak_target_rss_bytes"], rss)
                        if marker.exists():
                            peaks["measurement_samples"] += 1
                            thread_key = "peak_measurement_threads"
                            rss_key = "peak_measurement_rss_bytes"
                            peaks[thread_key] = max(peaks[thread_key], threads)
                            peaks[rss_key] = max(peaks[rss_key], rss)
                except (psutil.NoSuchProcess, psutil.ZombieProcess):
                    break
                sleep(0.01)
        finally:
            if worker.wait() != 0:
                raise subprocess.CalledProcessError(worker.returncode, command)
        report = json.loads(report_path.read_text(encoding="utf-8"))
    report["external_target_observations"] = dict(peaks)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
                           encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("constructor", "decoder", "native"))
    parser.add_argument("family", choices=("surface", "bb72", "bb144"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--view", choices=("z_only", "xyz"), default="z_only")
    parser.add_argument("--shots", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--history", choices=("early", "all"), default="early")
    parser.add_argument("--cpus", type=int, default=2)
    parser.add_argument("--task-shots", type=int, default=16)
    parser.add_argument("--microbatch", type=int, default=16)
    parser.add_argument("--in-flight", type=int, default=2)
    parser.add_argument("--scratch-base", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--revision")
    parser.add_argument("--child-report", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 1 <= args.shots <= 1024 or not 1 <= args.repeats <= 25:
        parser.error("Choose 1–1024 shots and 1–25 repeats")
    if not 1 <= args.microbatch <= args.task_shots <= 256 or not 1 <= args.in_flight <= 8:
        parser.error("Choose 1–256 task shots, a microbatch up to task shots, and 1–8 in flight")
    if not 1 <= args.cpus <= 8:
        parser.error("Choose 1–8 CPUs for the bounded pilot")
    if args.mode == "native" and (args.family == "bb144" or args.run_dir is None):
        parser.error("Native pilots require a standard code family and a new --run-dir")
    if args.mode == "constructor" and args.family == "bb144":
        parser.error("Native constructor measurement requires a standard code family")
    if args.child_report:
        args.child_report.write_text(json.dumps(_child(args), allow_nan=False), encoding="utf-8")
    else:
        _isolated(args)


if __name__ == "__main__":
    main()
