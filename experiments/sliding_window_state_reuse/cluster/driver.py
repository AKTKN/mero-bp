"""PBS scheduling for the original, manifest-locked sliding-window worker."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import importlib
import math
import multiprocessing as mp
import os
import shutil
import signal
import tarfile
import tempfile
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from time import monotonic

MAX_MAIN_SHOTS = 2_000_000
SUMMARY_INTERVAL_SECONDS = 30

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import psutil
import qec_decoder_sim
import stim

from mero_bp_sliding_ablation import _sliding_native as native
from mero_bp_sliding_ablation import runner


def digest_bytes(values):
    return hashlib.sha256(values.tobytes(order="C")).hexdigest()


def sim_source_digest():
    package = Path(qec_decoder_sim.__file__).parent
    fingerprint = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        fingerprint.update(path.relative_to(package).as_posix().encode() + b"\0")
        fingerprint.update(bytes.fromhex(runner.file_digest(path)))
    return fingerprint.hexdigest()


def stim_identity():
    module = importlib.import_module(stim.Circuit.__module__)
    return {"module": module.__name__, "version": stim.__version__,
            "sha256": runner.file_digest(module.__file__)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def allocate_cpus(cpus, workers, allocation):
    require(1 <= workers <= cpus <= min(96, allocation), "requested CPUs exceed the PBS allocation")
    visible = sorted(os.sched_getaffinity(0))
    require(len(visible) >= cpus, "container affinity cannot provide the planned CPU slots")
    physical = {}
    for cpu in visible:
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        try:
            key = tuple((topology / file).read_text().strip()
                        for file in ("physical_package_id", "core_id"))
        except OSError:
            key = (cpu,)
        physical.setdefault(key, cpu)
    first = list(physical.values())
    bound = (first + [cpu for cpu in visible if cpu not in first])[:cpus]
    os.sched_setaffinity(0, bound)
    return bound


def restore(inputs, outputs, package):
    marker = outputs / "checkpoint_origin.json"
    if outputs.exists():
        require(marker.is_file() and runner.read_json(marker) == package["checkpoint"],
                "the existing output directory belongs to a different checkpoint")
        return
    archive = inputs / "checkpoint.tar"
    require(runner.file_digest(archive) == package["checkpoint"]["sha256"], "checkpoint archive digest differs")
    with tempfile.TemporaryDirectory(prefix=".restore-", dir=outputs.parent) as tmp:
        target = Path(tmp) / "data"
        target.mkdir()
        with tarfile.open(archive, mode="r:") as tar:
            for member in tar:
                require(member.isfile() or member.isdir(), "checkpoint must contain regular files and directories")
                tar.extract(member, target, filter="data")
        for name in ("main/manifest.json", "main/completion_ledger.json", "validation_gate.json"):
            require((target / name).is_file(), f"checkpoint lacks {name}")
        original = runner.read_json(target / "main/completion_ledger.json")
        require(original["common_prefix"] == package["checkpoint"]["common_prefix"] and
                original["ranges"] == package["checkpoint"]["ranges"], "checkpoint range receipt differs")
        require(runner.file_digest(target / "main/manifest.json") == package["checkpoint"]["manifest_sha256"],
                "paused main manifest differs")
        shutil.copyfile(target / "main/manifest.json", target / "checkpoint_main_manifest.json")
        with (target / "checkpoint_main_manifest.json").open("rb") as handle:
            os.fsync(handle.fileno())
        runner.write_json(target / "checkpoint_origin.json", package["checkpoint"])
        target.rename(outputs)
        runner.sync_dir(outputs.parent)


def checkpoint_manifest(outputs, package):
    reference = outputs / "checkpoint_main_manifest.json"
    if not reference.is_file():
        # Accept a restore completed by the original preflight script.
        original = outputs / "main/manifest.json"
        require(runner.file_digest(original) == package["checkpoint"]["manifest_sha256"],
                "the saved checkpoint manifest is unavailable")
        runner.write_json(reference, runner.read_json(original))
    require(runner.file_digest(reference) == package["checkpoint"]["manifest_sha256"],
            "the saved checkpoint manifest differs")
    return runner.read_json(reference)


def select_portable_llrs(doc, study, stored):
    """Supply the original binary64 L values if the compute-node libm rounds differently."""
    expected = digest_bytes(stored)
    if doc["identity"]["physical_llr_sha256"] == expected:
        return None
    previous = doc["identity"]["physical_llr_sha256"]
    profile = study.profile
    require(stored.dtype == np.float64 and stored.shape == profile.priors.shape and np.isfinite(stored).all(),
            "frozen channel prior payload has an unexpected shape or dtype")
    obs = np.zeros(profile.O.shape[1], dtype=np.uint64)
    for row in range(profile.O.shape[0]):
        a, b = profile.O.indptr[row : row + 2]
        obs[profile.O.indices[a:b]] |= np.uint64(1) << np.uint64(row)
    topology = native.Topology(
        np.asarray(profile.H.indptr, dtype=np.uint32), np.asarray(profile.H.indices, dtype=np.uint32),
        np.asarray(profile.detector_map, dtype=np.uint32), np.asarray(profile.blocks, dtype=np.uint32),
        np.ascontiguousarray(stored), obs, profile.O.shape[0],
    )
    configurations = {c["id"]: c for c in doc["configurations"]}
    geometries = dict.fromkeys((c["window"], c["stride"]) for c in configurations.values())
    plans = {key: native.WindowPlan(topology, *key) for key in geometries}

    def rebuild(case):
        c = configurations[case.configuration]
        plan = plans[c["window"], c["stride"]]
        decoder = native.SlidingDecoder(
            plan, getattr(native.Family, case.decoder_family), getattr(native.Mode, case.transfer_mode),
            c["cap"], doc["identity"]["intervention_seed"],
        )
        require(plan.manifest() == c["windows"], f"frozen LLR changed plan {case.configuration}")
        return case, decoder, c["cap"], c["windows"]

    study.decoders = tuple(rebuild(case) for case, *_ in study.decoders)
    doc["identity"]["physical_llr_sha256"] = expected
    return previous


def prepare(root, stage, source, inputs, microbatch):
    doc, study = runner.stage_models(root, stage, microbatch)
    expected_main = source["identity"]
    require(doc["identity"]["profile"] == expected_main["profile"], "physical model or temporal map changed")
    llr = np.load(inputs / "frozen_llr.npy", allow_pickle=False)
    require(digest_bytes(llr) == expected_main["physical_llr_sha256"], "frozen channel-prior digest differs")
    fallback = select_portable_llrs(doc, study, llr)
    require(doc["sample_set_id"] == source["sample_set_id"], "main/diagnostic physical sampling identity changed")
    if stage == "main":
        differences = [key for key in source if source[key] != doc.get(key)]
        differences += [f"identity.{key}" for key in source["identity"]
                        if key != "profile" and doc["identity"].get(key) != source["identity"][key]]
        require(not differences and doc == source, "immutable main manifest mismatch: " + ", ".join(differences))
    return doc, study, fallback


def admission(study, witnesses):
    sample_blocks = {}
    for entry in witnesses["sample_blocks"]:
        block = study.samplers.block(entry["block"])
        require([block.shot_start, block.shot_stop] == entry["range"], "sample range changed")
        require(digest_bytes(block.packed_detectors) == entry["detector_sha256"] and
                digest_bytes(block.actual_obs_value) == entry["truth_sha256"], "bitwise Stim sample witness differs")
        sample_blocks[entry["block"]] = block
    for entry in witnesses["endpoint_shots"]:
        shot = entry["shot_id"]
        block = sample_blocks[shot // runner.BLOCK]
        pos = shot - block.shot_start
        bits = study.profile.project_packed(block.packed_detectors[pos : pos + 1]).view(np.uint8)
        ids = np.array([shot], dtype=np.uint64)
        for case, decoder, *_ in study.decoders:
            actual, _, _ = decoder.decode_batch(bits, ids)
            require(actual[0].tolist() == entry["native_fields"][case.key],
                    f"cross-host native replay differs for {case.key} at physical shot {shot}")
    return {"bitwise_sample_blocks": len(sample_blocks), "exact_shot_replays": len(witnesses["endpoint_shots"]),
            "replayed_decoder_streams": len(witnesses["endpoint_shots"]) * len(study.decoders)}


def extend_main(source, study, target, witnesses):
    require(source["target_shots"] <= target <= MAX_MAIN_SHOTS,
            "main shot target must be between the original target and 2,000,000")
    if target == source["target_shots"]:
        return source
    sampler = study.profile.make_sampler(source["identity"]["sampling_seed"], target)
    require(sampler.sample_set_id == source["sample_set_id"], "an extended target changed sampling identity")
    for entry in witnesses["sample_blocks"]:
        block = sampler.block(entry["block"])
        first, stop = entry["range"]
        count = stop - first
        require(block.shot_start == first and block.shot_stop >= stop
                and digest_bytes(block.packed_detectors[:count]) == entry["detector_sha256"]
                and digest_bytes(block.actual_obs_value[:count]) == entry["truth_sha256"],
                "the extended sampler changed a saved detector or truth witness")
    study.samplers = sampler
    return {**source, "target_shots": target, "planned_decoder_streams": target * len(source["arms"])}


def execute_stage(outputs, doc, study, args, affinity, memory, deadline, stopped, *, used=None):
    path = outputs / doc["stage"]
    path.mkdir(exist_ok=True)
    shards = path / "shards"
    shards.mkdir(exist_ok=True)
    manifest = path / "manifest.json"
    if manifest.exists():
        require(runner.read_json(manifest) == doc, f"existing {doc['stage']} manifest differs")
    else:
        runner.write_json(manifest, doc)
    if used is None:
        used = runner.committed_shards(shards, doc)
    pending = deque(i for i in range(math.ceil(doc["target_shots"] / runner.BLOCK)) if i not in used)
    baseline = runner.observation_memory()
    per_worker = baseline + 64 * 2**20 + doc["identity"]["prepared_native_bytes_upper_bound"]
    workers = min(args.workers, max(1, len(pending)), (memory - baseline) // per_worker)
    require(workers >= 1, "modeled process RSS exceeds the application memory budget")
    started, peak = monotonic(), baseline

    def period_end():
        return stopped[0] or (deadline is not None and monotonic() >= deadline) or peak >= memory

    def publish():
        return runner.resources(path, used, doc, peak, affinity, workers, args.microbatch,
                                memory, monotonic() - started)

    print(f"{doc['stage']}: {len(pending)} remaining source blocks, {workers} workers", flush=True)
    prefix = publish()
    last_summary = monotonic()
    try:
        if pending and not period_end():
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork"),
                                     initializer=runner.set_worker, initargs=(study,)) as pool:
                running = {}
                while running or (pending and not period_end()):
                    while pending and len(running) < workers and not period_end():
                        block = pending.popleft()
                        running[pool.submit(runner.calculate_block, block)] = block
                    if not running:
                        break
                    ready, _ = wait(running, timeout=5, return_when=FIRST_COMPLETED)
                    peak = max(peak, runner.observation_memory())
                    for done in ready:
                        block = running.pop(done)
                        result = done.result()
                        require(result[2]["start"] == block * runner.BLOCK, "unexpected worker range")
                        used[block] = runner.checkpoint(shards, doc, result)
                        while prefix < doc["target_shots"] and prefix // runner.BLOCK in used:
                            prefix = used[prefix // runner.BLOCK]["stop"]
                        print(f"{doc['stage']}: committed block {block}; common prefix {prefix}", flush=True)
                    if ready and monotonic() - last_summary >= SUMMARY_INTERVAL_SECONDS:
                        publish()
                        last_summary = monotonic()
                # Shard publication is durable before the periodic summary is refreshed.
                # In-flight blocks drain into the same store after a stop request.
    finally:
        prefix = publish()
    require(peak < memory, f"observed RSS surpassed application cap: {peak} >= {memory}")
    if prefix < doc["target_shots"] or stopped[0]:
        print(f"{doc['stage']}: checkpointed {prefix}/{doc['target_shots']}; restart with this job script", flush=True)
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "inputs", "outputs"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in ("cpus", "workers", "memory-gib", "allocation-cpus", "allocation-bytes", "walltime-seconds"):
        parser.add_argument(f"--{key}", type=int, required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--microbatch", type=int, default=32)
    parser.add_argument("--main-shots", type=int, default=MAX_MAIN_SHOTS)
    parser.add_argument("--mode", choices=("preflight", "run"), default="run")
    args = parser.parse_args()
    require(1 <= args.microbatch <= runner.BLOCK and args.walltime_seconds >= 0, "invalid batching or walltime")
    require(0 < args.main_shots <= MAX_MAIN_SHOTS, "invalid main shot target")
    require(args.job_id and Path(args.job_id).name == args.job_id and not args.job_id.startswith("."),
            "a safe, actual PBS job ID is required")
    deadline = monotonic() + args.walltime_seconds if args.walltime_seconds else None
    affinity = allocate_cpus(args.cpus, args.workers, args.allocation_cpus)
    memory = args.memory_gib * 2**30
    require(0 < memory < args.allocation_bytes, "application memory must leave PBS allocation headroom")
    require(psutil.virtual_memory().available >= memory, "available memory is less than the configured application limit")
    minimum_free = max(512 * 2**20, args.main_shots * 1024) if args.mode == "run" else 512 * 2**20
    require(shutil.disk_usage(args.outputs.parent).free >= minimum_free, "insufficient durable output space")
    stopped = [False]

    def request_stop(_sig, _frame):
        stopped[0] = True

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, request_stop)
    with (args.outputs.parent / ".sliding-pbs.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        package = runner.read_json(args.inputs / "stage_manifest.json")
        require(runner.file_digest(native.__file__) == package["native_sha256"], "CPU native wheel differs")
        require(sim_source_digest() == package["simulator_source_sha256"], "qec-decoder-sim source bytes differ")
        require(stim_identity() == package["stim"], "loaded Stim binary/backend differs from WSL")
        require(runner.file_digest(args.inputs / "frozen_llr.npy") == package["frozen_llr_file_sha256"],
                "channel prior artifact was changed")
        restore(args.inputs, args.outputs, package)
        source = checkpoint_manifest(args.outputs, package)
        gate = runner.read_json(args.outputs / "validation_gate.json")
        require(gate.get("passed") and gate.get("native_sha256") == package["native_sha256"] and
                runner.file_digest(args.outputs / "validation_gate.json") == package["validation_gate_sha256"],
                "portable scientific validation gate differs")
        run_record = args.outputs / "pbs_receipts" / args.job_id
        run_record.mkdir(parents=True, exist_ok=True)
        with (args.outputs / ".writer.lock").open("ab") as writer:
            fcntl.flock(writer, fcntl.LOCK_EX | fcntl.LOCK_NB)
            doc, study, fallback = prepare(args.root, "main", source, args.inputs, args.microbatch)
            witness = admission(study, package)
            doc = extend_main(doc, study, args.main_shots, package)
            manifest = args.outputs / "main/manifest.json"
            active = runner.read_json(manifest)
            require(active == source or active == doc, "the existing main run has a different shot target or identity")
            prior = runner.committed_shards(args.outputs / "main/shards", active)
            require(all(row["stop"] == min(row["start"] + runner.BLOCK, args.main_shots)
                        for row in prior.values()), "the extended target conflicts with an existing partial block")
            old = package["checkpoint"]["ranges"]
            require(all(int(first) // runner.BLOCK in prior and
                        prior[int(first) // runner.BLOCK]["stop"] == last for first, last in old),
                    "restored store lost original saved ranges")
            runner.write_json(run_record / "admission.json", {
                **witness, "job_id": args.job_id, "mode": args.mode, "affinity": affinity,
                "application_memory_bytes": memory, "native_sha256": package["native_sha256"],
                "checkpoint_main_manifest_sha256": package["checkpoint"]["manifest_sha256"],
                "existing_main_manifest_sha256": runner.file_digest(manifest),
                "checkpoint_main_target_shots": source["target_shots"],
                "requested_main_target_shots": args.main_shots,
                "extended_sampler_bitwise_blocks": len(package["sample_blocks"]) if doc != source else 0,
                "application_walltime_seconds": args.walltime_seconds or None,
                "runner_driver_sha256": runner.file_digest(__file__),
                "portable_llr_superseded_host_sha256": fallback,
                "restored_decoder_streams": sum(row["stop"]-row["start"] for row in prior.values()) * len(doc["arms"]),
            })
            print(f"PBS admission passed: {witness}", flush=True)
            if args.mode == "preflight":
                return 0
            if active != doc:
                runner.write_json(manifest, doc)
            if not execute_stage(args.outputs, doc, study, args, affinity, memory, deadline, stopped, used=prior):
                return 130
            del study
            doc, study, _ = prepare(args.root, "diagnostics", source, args.inputs, args.microbatch)
            return 0 if execute_stage(args.outputs, doc, study, args, affinity, memory, deadline, stopped) else 130


if __name__ == "__main__":
    raise SystemExit(main())
