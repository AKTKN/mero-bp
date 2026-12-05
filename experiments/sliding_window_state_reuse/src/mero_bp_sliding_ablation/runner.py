"""Bounded local execution and deterministic commits of paired physical blocks."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import math
import multiprocessing as mp
import os
import resource
import shutil
import signal
import sys
import tempfile
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from time import monotonic, process_time

import numpy as np
import psutil
import yaml

from . import _sliding_native as native
from .circuit_profile import prepare_profile

BLOCK = 256
FAMILIES = ("standard", "prior_tilt", "relay")
PRIMARY_MODES = ("cold", "messages", "messages_global_clock", "full_state")
DIAGNOSTIC_MODES = ("marginal_seed", "full_state_boundary_reset", "full_state_active")
PERSISTENT = frozenset(PRIMARY_MODES[2:] + DIAGNOSTIC_MODES[1:])
ENDPOINT = "shot_metrics.parquet"
HISTOGRAM = "window_iteration_histograms.parquet"


@dataclass(frozen=True)
class Setting:
    window: int
    stride: int
    cap: int

    @property
    def id(self):
        return f"W{self.window}_F{self.stride}_B{self.cap}"

    def record(self):
        return {"id": self.id, **asdict(self)}


@dataclass(frozen=True)
class Arm:
    configuration: str
    decoder_family: str
    transfer_mode: str
    clock_policy: str

    @property
    def key(self):
        return f"{self.configuration}/{self.decoder_family}/{self.transfer_mode}"


def arm(setting, family, mode):
    clock = "persistent" if family != "standard" and mode in PERSISTENT else "window_local"
    return Arm(setting.id, family, mode, clock)


def primary(setting):
    return tuple(arm(setting, family, mode) for family in FAMILIES
                 for mode in (PRIMARY_MODES[:2] if family == "standard" else PRIMARY_MODES))


def extra(setting):
    return tuple(arm(setting, family, mode) for family in FAMILIES for mode in DIAGNOSTIC_MODES
                 if (family, mode) != ("standard", "full_state_boundary_reset"))


def specifications(root, stage):
    raw = yaml.safe_load((root / "configs/main_bb144.yaml").read_bytes())
    sensitivity = yaml.safe_load((root / "configs/diagnostics.yaml").read_bytes())
    central = Setting(raw["window"], raw["stride"], raw["cap"])
    if stage == "smoke":
        return raw, 256, 2026120605, (central,), primary(central) + extra(central)
    if stage == "pilot":
        return raw, raw["pilot_shots"], raw["pilot_seed"], (central,), primary(central)
    if stage == "main":
        return raw, raw["shots"], raw["main_seed"], (central,), primary(central)
    if stage == "diagnostics":
        small = tuple(Setting(w, sensitivity["stride"], b) for w, b in sensitivity["window_cap"])
        return (raw, sensitivity["main_prefix_shots"], raw["main_seed"], (central,) + small,
                extra(central) + tuple(case for setting in small for case in primary(setting)))
    raise ValueError(f"Unknown stage {stage!r}")


def file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_bytes())


def sync_dir(path):
    handle = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(handle)
    finally:
        os.close(handle)


def write_json(path, obj):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".", delete=False) as stream:
        tmp = Path(stream.name)
        stream.write((json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    sync_dir(path.parent)


def bit_words(bit_rows):
    bit_rows = np.asarray(bit_rows, dtype=np.uint64)
    return bit_rows @ (np.uint64(1) << np.arange(bit_rows.shape[-1], dtype=np.uint64))


def native_topology(profile):
    obs = np.zeros(profile.O.shape[1], dtype=np.uint64)
    for j in range(profile.O.shape[0]):
        first, stop = profile.O.indptr[j:j + 2]
        obs[profile.O.indices[first:stop]] |= np.uint64(1) << np.uint64(j)
    llr = np.fromiter(
        (math.log((1.0 - p) / p) for p in map(float, profile.priors)),
        dtype=np.float64, count=len(profile.priors),
    )
    topology = native.Topology(
        np.asarray(profile.H.indptr, dtype=np.uint32),
        np.asarray(profile.H.indices, dtype=np.uint32),
        np.asarray(profile.detector_map, dtype=np.uint32), np.asarray(profile.blocks, dtype=np.uint32),
        llr, obs, profile.O.shape[0],
    )
    return topology, hashlib.sha256(llr.tobytes()).hexdigest()


@dataclass
class WorkerStudy:
    profile: object
    samplers: object
    decoders: tuple
    sample_id: str
    microbatch: int


_worker = None


def set_worker(study, log_threads=True):
    global _worker
    _worker = study
    if log_threads:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=1)


def histogram(stats, plan, cap):
    n, nw, width = stats.shape
    if width != 3 or nw != len(plan):
        raise ValueError("Native window result shape changed")
    it, invalid, valid = (stats[:, :, i] for i in range(3))
    ids = (
        (np.arange(nw, dtype=np.int64) * (cap + 1) + it) * 4
        + 2 * (valid != 0) + (invalid > 0)
    ).ravel()
    max_key = nw * (cap + 1) * 4
    count = np.bincount(ids, minlength=max_key)
    errors = np.bincount(ids, weights=invalid.ravel(), minlength=max_key)
    used = np.flatnonzero(count)
    win, iteration = used // (4 * (cap + 1)), (used // 4) % (cap + 1)
    valid = (used & 2) != 0
    bad = (used & 1) != 0
    return {
        "window_index": win,
        "window_class": ["initial" if x == 0 else "terminal" if x == nw - 1 else "interior" for x in win],
        "commit_blocks": [plan[x]["commit_blocks"] for x in win],
        "retiring_checks": [plan[x]["retiring_checks"] for x in win],
        "iterations": iteration, "full_success": valid, "cap_hit": iteration == cap,
        "commit_valid": ~bad, "frequency": count[used], "invalid_checks_sum": errors[used].astype(np.int64),
    }


def endpoint_stats(values, ids, truth):
    native_rows = dict(zip(native.SHOT_FIELDS, values.T, strict=True))
    disagreement = native_rows["predicted_mask"] ^ truth
    e = disagreement != 0
    u = native_rows["invalid_commits"] != 0
    return {
        "shot_id": ids, "truth_mask": truth, "mismatch_mask": disagreement, "E": e, "U": u,
        "W": e & ~u, "F": e | u, **native_rows,
    }


def calculate_block(block_id):
    study = _worker
    started, cpu = monotonic(), process_time()
    sampled = study.samplers.block(block_id)
    ids = np.arange(sampled.shot_start, sampled.shot_stop, dtype=np.uint64)
    truth, det = bit_words(sampled.actual_obs_value), study.profile.project_packed(sampled.packed_detectors)
    det = det.view(np.uint8)
    endpoint_tables, histogram_tables, times = [], [], {}
    workspace = 0
    for case, decoder, cap, windows in study.decoders:
        arm_start = monotonic()
        output, per_window = [], []
        for j in range(0, len(ids), study.microbatch):
            end = j + study.microbatch
            e, w, footprint = decoder.decode_batch(det[j:end], ids[j:end])
            output.append(e)
            per_window.append(w)
            workspace = max(workspace, footprint)
        measures = endpoint_stats(np.concatenate(output), ids, truth)
        bins = histogram(np.concatenate(per_window), windows, cap)
        identity = {"sample_set_id": study.sample_id, **asdict(case)}
        endpoint_tables.append((identity, measures))
        histogram_tables.append((identity, bins))
        times[case.key] = monotonic() - arm_start
    receipt = {
        "start": int(ids[0]), "stop": int(ids[-1]) + 1,
        "wall_seconds": monotonic() - started, "cpu_seconds": process_time() - cpu,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "arm_decode_seconds": times, "native_workspace_bytes": workspace, "worker_pid": os.getpid(),
    }
    return endpoint_tables, histogram_tables, receipt


def stage_models(root, stage, microbatch):
    raw, shots, seed, settings, arms = specifications(root, stage)
    profile = prepare_profile(raw["distance"], raw["p"], raw["repetitions"])
    topology, llr_digest = native_topology(profile)
    geometries = dict.fromkeys((s.window, s.stride) for s in settings)
    plans = {geometry: native.WindowPlan(topology, *geometry) for geometry in geometries}
    by_id = {s.id: s for s in settings}
    decoders = []
    for case in arms:
        s = by_id[case.configuration]
        plan = plans[s.window, s.stride]
        decoder = native.SlidingDecoder(plan, getattr(native.Family, case.decoder_family),
                                       getattr(native.Mode, case.transfer_mode), s.cap, raw["intervention_seed"])
        decoders.append((case, decoder, s.cap, plan.manifest()))
    if raw["repetitions"] == 48 and (6, 1) in plans:
        primary_plan = plans[6, 1].manifest()
        if len(primary_plan) != 44 or [x["commit_blocks"] for x in primary_plan] != [1] * 43 + [6]:
            raise ValueError("Frozen BB144 plan lacks its 49-block terminal closure")
    sampler = profile.make_sampler(seed, shots)
    settings_records = [
        {**s.record(), "windows": plans[s.window, s.stride].manifest()} for s in settings
    ]
    software = {
        name: version(name) for name in ("mero-bp-sliding-ablation", "qec-decoder-sim", "stim",
                                         "numpy", "scipy", "pyarrow", "rsmf")
    }
    identity = {
        "profile": profile.manifest, "sampling_seed": seed, "source_block_size": BLOCK,
        "intervention_seed": raw["intervention_seed"], "physical_llr_sha256": llr_digest,
        "prepared_native_bytes_upper_bound": sum(p.prepared_bytes() for p in plans.values()),
        "native_sha256": file_digest(native.__file__), "software": software,
        "runner_sha256": file_digest(__file__), "circuit_profile_sha256":
        file_digest(Path(__file__).with_name("circuit_profile.py")),
        "source_manifest_sha256": file_digest(root / "SOURCE_MANIFEST.json"),
        "rng": "sliding-splitmix64-counter-v1",
    }
    doc = {"schema_version": 1, "stage": stage, "target_shots": shots,
           "repetitions": raw["repetitions"], "sample_set_id": sampler.sample_set_id,
           "identity": identity, "configurations": settings_records, "arms": [asdict(a) for a in arms],
           "planned_decoder_streams": shots * len(arms),
           "endpoint_columns": [*native.SHOT_FIELDS, "shot_id", "truth_mask", "mismatch_mask",
                                "E", "U", "W", "F", "sample_set_id", "configuration",
                                "decoder_family", "transfer_mode", "clock_policy"]}
    return doc, WorkerStudy(profile, sampler, tuple(decoders), sampler.sample_set_id, microbatch)


def committed_shards(shards, manifest):
    """Check durable intervals and byte hashes before resuming execution."""
    used = {}
    for path in sorted(shards.iterdir()):
        if path.name.startswith("."):
            continue
        if not path.is_dir() or len(path.name) != 9 or not path.name.isdigit():
            raise ValueError(f"Unexpected shard at {path}")
        row = read_json(path / "receipt.json")
        start, stop = row["start"], row["stop"]
        if (f"{start:09d}" != path.name or start % BLOCK != 0
                or stop != min(start + BLOCK, manifest["target_shots"]) or start >= stop
                or row["sample_set_id"] != manifest["sample_set_id"]):
            raise ValueError(f"Invalid stage interval in {path}")
        for filename in (ENDPOINT, HISTOGRAM):
            if file_digest(path / filename) != row["sha256"][filename]:
                raise ValueError(f"Shard content changed: {path / filename}")
        used[start // BLOCK] = row
    return used


def checkpoint(shards, manifest, output):
    import pyarrow as pa
    import pyarrow.parquet as pq

    endpoints, histograms, receipt = output
    start, stop = receipt["start"], receipt["stop"]
    if start % BLOCK or stop != min(start + BLOCK, manifest["target_shots"]):
        raise ValueError("Worker returned an invalid source-block range")
    if [ident for ident, _ in endpoints] != [
        {"sample_set_id": manifest["sample_set_id"], **case} for case in manifest["arms"]
    ]:
        raise ValueError("Worker arm identities do not match the manifest")
    dest = shards / f"{start:09d}"
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=shards, prefix=".pending-") as temporary:
        staged = Path(temporary) / "block"
        staged.mkdir()
        for filename, partitions in ((ENDPOINT, endpoints), (HISTOGRAM, histograms)):
            tables = []
            for ident, columns in partitions:
                n = len(next(iter(columns.values())))
                tables.append(pa.table({**{key: [value] * n for key, value in ident.items()}, **columns}))
            pq.write_table(pa.concat_tables(tables), staged / filename, compression="zstd")
            with (staged / filename).open("rb") as f:
                os.fsync(f.fileno())
        complete = {**receipt, "sample_set_id": manifest["sample_set_id"],
                    "sha256": {f: file_digest(staged / f) for f in (ENDPOINT, HISTOGRAM)}}
        write_json(staged / "receipt.json", complete)
        os.replace(staged, dest)
        sync_dir(shards)
    return complete


def choose_cpus(cpus):
    if not 1 <= cpus <= 8:
        raise ValueError("Expected 1–8 CPU slots")
    allowed = sorted(os.sched_getaffinity(0))
    if len(allowed) < cpus:
        raise ValueError(f"Only {len(allowed)} CPU slots are accessible")
    by_core = {}
    for cpu in allowed:
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        try:
            key = tuple((topology / name).read_bytes() for name in ("physical_package_id", "core_id"))
        except FileNotFoundError:
            key = (cpu,)
        by_core.setdefault(key, cpu)
    distinct = list(by_core.values())
    selected = (distinct + [c for c in allowed if c not in distinct])[:cpus]
    os.sched_setaffinity(0, selected)
    return selected


def observation_memory():
    process = psutil.Process()
    total = process.memory_info().rss
    for child in process.children(recursive=True):
        with contextlib.suppress(psutil.NoSuchProcess):
            total += child.memory_info().rss
    return total


def resources(stage, used, manifest, tree_rss, affinity, workers, microbatch, budget, wall):
    rows = sorted(used.values(), key=lambda r: r["start"])
    common = total = 0
    for row in rows:
        if row["start"] == common:
            common = row["stop"]
        total += row["stop"] - row["start"]
    arms = len(manifest["arms"])
    write_json(stage / "completion_ledger.json", {
        "ranges": [[r["start"], r["stop"]] for r in rows], "common_prefix": common,
        "completed_shots": total, "target_shots": manifest["target_shots"],
        "completed_decoder_streams": total * arms,
    })
    totals = {
        "scope": "duration of this invocation; CPU/RSS from completed shard receipts plus observed process tree",
        "wall_seconds": wall, "worker_cpu_seconds": sum(r["cpu_seconds"] for r in rows),
        "tree_peak_rss_bytes": tree_rss, "worker_peak_rss_bytes":
        max((r["peak_rss_bytes"] for r in rows), default=0), "native_workspace_bytes":
        max((r["native_workspace_bytes"] for r in rows), default=0),
        "affinity": affinity, "workers": workers, "microbatch": microbatch, "memory_budget_bytes": budget,
    }
    write_json(stage / "resource_summary.json", totals)
    return common


def run(root, run_root, name, *, cpus=8, microbatch=32, ram_gib=None, wall_seconds=None,
        max_new_blocks=None, requested_workers=None):
    """Run or resume one fixed stage and leave a validated prefix on interruption."""
    if not 1 <= microbatch <= BLOCK:
        raise ValueError("microbatch must be in [1,256]")
    if not (run_root / "validation_gate.json").is_file():
        raise RuntimeError("Native/reference validation gate missing; run 'validate' before experiments")
    gates = read_json(run_root / "validation_gate.json")
    if not gates.get("passed") or gates.get("native_sha256") != file_digest(native.__file__):
        raise RuntimeError("Validation gate differs from installed native extension")
    stage = run_root / name
    stage.mkdir(parents=True, exist_ok=True)
    shards = stage / "shards"
    shards.mkdir(exist_ok=True)
    with (run_root / ".writer.lock").open("ab") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest, study = stage_models(root, name, microbatch)
        manifest_path = stage / "manifest.json"
        if manifest_path.is_file():
            if read_json(manifest_path) != manifest:
                raise ValueError("Cannot resume a stage with a different scientific or implementation identity")
        else:
            write_json(manifest_path, manifest)
        used = committed_shards(shards, manifest)
        pending = deque(i for i in range((manifest["target_shots"] + BLOCK - 1) // BLOCK) if i not in used)
        if max_new_blocks is not None:
            pending = deque(list(pending)[:max_new_blocks])
        affinity = choose_cpus(cpus)
        budget = min(4 * 2**30, psutil.virtual_memory().available // 2)
        if ram_gib is not None:
            if ram_gib <= 0:
                raise ValueError("ram-gib must be positive")
            budget = min(budget, int(ram_gib * 2**30))
        overhead = observation_memory()
        # In fork mode immutable topology is COW. Charge its full size anyway
        # along with worker runtime and bounded result/queue buffers.
        per_worker = overhead + 64 * 2**20 + manifest["identity"]["prepared_native_bytes_upper_bound"]
        wanted = max(1, cpus - 1) if requested_workers is None else requested_workers
        if not 1 <= wanted <= cpus:
            raise ValueError("Worker count must fit within CPU affinity")
        workers = min(wanted, max(1, len(pending)), (budget - overhead) // per_worker)
        if workers < 1:
            raise MemoryError(f"Estimated one-worker peaks exceed budget of {budget} bytes")
        if shutil.disk_usage(stage).free < 128 * 2**20:
            raise OSError("Less than 128 MiB available in the output filesystem")
        started, peak, stop = monotonic(), overhead, False

        def stop_handler(_signal, _frame):
            nonlocal stop
            stop = True

        previous = {s: signal.signal(s, stop_handler) for s in (signal.SIGINT, signal.SIGTERM)}
        try:
            if pending:
                print(f"{name}: {len(pending)} of {math.ceil(manifest['target_shots']/BLOCK)} source blocks "
                      f"pending, {workers} workers, native microbatch {microbatch}", flush=True)
                with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork"),
                                         initializer=set_worker, initargs=(study,)) as pool:
                    active = {}
                    while active or (pending and not stop):
                        if wall_seconds is not None and monotonic() - started >= wall_seconds:
                            stop = True
                        while pending and not stop and len(active) < 2 * workers:
                            index = pending.popleft()
                            active[pool.submit(calculate_block, index)] = index
                        if not active:
                            break
                        ready, _ = wait(active, timeout=2.0, return_when=FIRST_COMPLETED)
                        peak = max(peak, observation_memory())
                        # Already running blocks are drained; queued blocks are cancelled.
                        if stop:
                            for future in [f for f in active if f.cancel()]:
                                active.pop(future)
                        if peak > budget:
                            stop = True
                        for done in ready:
                            if done not in active:
                                continue
                            index = active.pop(done)
                            receipt = checkpoint(shards, manifest, done.result())
                            if receipt["start"] != index * BLOCK:
                                raise RuntimeError("Worker returned a different source block")
                            used[index] = receipt
                            prefix = resources(stage, used, manifest, peak, affinity, workers, microbatch,
                                               budget, monotonic() - started)
                            print(f"{name}: committed [{receipt['start']},{receipt['stop']}); "
                                  f"common prefix {prefix}", flush=True)
        finally:
            prefix = resources(stage, used, manifest, peak, affinity, workers, microbatch, budget,
                               monotonic() - started)
            for s, handler in previous.items():
                signal.signal(s, handler)
        if peak > budget:
            raise MemoryError(f"Observed process tree exceeded memory budget: {peak} > {budget}")
    return prefix
