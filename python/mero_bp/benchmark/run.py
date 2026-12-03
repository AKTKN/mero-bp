"""Run the native benchmark with bounded pilots or measured production admission."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import multiprocessing
import os
import platform
import re
import shutil
import signal
import sys
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from qec_decoder_sim.benchmark import ExperimentSpec, run
from qec_decoder_sim.benchmark.adapters import create_decoder
from qec_decoder_sim.benchmark.api import preflight
from qec_decoder_sim.benchmark.prepare import prepare_point
from qec_decoder_sim.benchmark.runtime.resources import discover_resources
from qec_decoder_sim.benchmark.runtime.scratch import pbs_scratch

from mero_bp.integrations.qec_decoder_sim import WORKSPACE_ENV

SIMULATOR_COMMIT = "ab548e71034f02f7458d0dd035e20768a6c8b319"
SIMULATOR_PACKAGE_SHA256 = "947cf3e63514a266154f7f6ae4af58a4a81ed8bc174ee0e70f86b8ffac36bf2e"
ADAPTER = "mero_bp.integrations.qec_decoder_sim:create_decoder"
MIB = 1024**2


def _digest(value: object) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _package_digest(package: str) -> str:
    location = importlib.util.find_spec(package)
    if location is None or location.origin is None:
        raise ValueError(f"Unable to identify installed package {package!r}")
    directory = Path(location.origin).resolve().parent
    files = {
        file.relative_to(directory).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
        for file in sorted(directory.rglob("*"))
        if file.is_file() and file.suffix in (".py", ".so", ".pyd")
    }
    if package == "mero_bp":
        extension = importlib.util.find_spec("mero_bp._core")
        if extension is None or extension.origin is None:
            raise ValueError("Unable to identify the installed MERO extension")
        binary = Path(extension.origin)
        files[binary.name] = hashlib.sha256(binary.read_bytes()).hexdigest()
    return _digest(files)


def installed_identity() -> dict:
    """Return installed scientific package identities for a receipt or resource profile."""
    simulator = _package_digest("qec_decoder_sim")
    if simulator != SIMULATOR_PACKAGE_SHA256:
        raise ValueError(f"Installed qec-decoder-sim package differs from {SIMULATOR_COMMIT}")
    names = (
        "mero-bp",
        "qec-decoder-sim",
        "stim",
        "numpy",
        "scipy",
        "pyarrow",
        "psutil",
        "threadpoolctl",
    )
    versions = {name: importlib.metadata.version(name) for name in names}
    if versions["stim"] != "1.16.0":
        raise ValueError("Native MERO runs require the pinned Stim 1.16.0 sampler")
    return {
        "simulator_commit": SIMULATOR_COMMIT,
        "simulator_package_sha256": simulator,
        "mero_package_sha256": _package_digest("mero_bp"),
        "python": platform.python_version(),
        "python_abi": sys.implementation.cache_tag,
        "platform": platform.system(),
        "machine": platform.machine(),
        "versions": versions,
    }


def _verify_receipt(receipt: dict, installed: dict) -> None:
    if type(receipt.get("schema_version")) is not int or receipt["schema_version"] != 1:
        raise ValueError("Expected deployment receipt schema_version 1")
    for key in ("simulator_commit", "simulator_package_sha256", "mero_package_sha256"):
        if receipt.get(key) != installed[key]:
            raise ValueError(f"Deployment receipt differs from the installed package at {key}")
    for key in ("mero_wheel_sha256", "simulator_wheel_sha256"):
        value = receipt.get(key)
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError(f"Missing SHA-256 value in deployment receipt for {key}")


def _single_case(spec: ExperimentSpec):
    if len(spec.points) != 1 or len(spec.cases) != 1 or spec.cases[0].adapter != ADAPTER:
        raise ValueError("Production requires one physical point and one MERO decoder/view")
    return spec.points[0], spec.cases[0]


def _cpu_model() -> str:
    try:
        with Path("/proc/cpuinfo").open(encoding="utf-8") as source:
            for line in source:
                if line.startswith("model name"):
                    return line.partition(":")[2].strip()
    except FileNotFoundError:
        pass
    return platform.processor()


def measurement_identity(spec: ExperimentSpec) -> dict:
    """Identify a measured model and execution configuration across independent replicas."""
    point, case = _single_case(spec)
    view = prepare_point(point, spec.cases).views[case.mode]
    native = create_decoder(case, view)
    decoder = native.decoder
    artifact = native.weight_artifact
    return {
        "installed": installed_identity(),
        "cpu_model": _cpu_model(),
        "point_id": point.id,
        "view": case.mode,
        "parameters_sha256": decoder.parameters_sha256,
        "view_model_hash": view.model_hash,
        "weight_model_hash": native.descriptor.correction_weight.model_hash,
        "dimensions": {
            "M": artifact["num_detectors"],
            "N": artifact["num_mechanisms"],
            "E": artifact["check_nonzeros"],
            "K": artifact["num_observables"],
            "F": artifact["observable_nonzeros"],
        },
        "owned_workspace_bytes": decoder.working_memory_bytes(),
        "memory_breakdown": dict(decoder.memory_breakdown()),
        "io_policy": asdict(decoder.io_policy),
        "execution": asdict(spec.execution),
        "storage_tuning": asdict(spec.storage.tuning),
        "checkpoint_seconds": spec.storage.checkpoint_interval,
        "compaction": spec.storage.compaction,
    }


def _integer(record: dict, key: str, minimum: int = 1) -> int:
    value = record.get(key)
    if type(value) is not int or not minimum <= value <= sys.maxsize:
        raise ValueError(f"{key} must be an integer in [{minimum}, {sys.maxsize}]")
    return value


def _existing_parent(path: Path) -> Path:
    while not path.exists():
        path = path.parent
    return path


def _space(path: Path, required_bytes: int, required_files: int) -> None:
    directory = _existing_parent(path)
    free = shutil.disk_usage(directory).free
    if required_bytes > free:
        raise ValueError(
            f"{directory} requires {required_bytes} bytes, only {free} bytes available"
        )
    if hasattr(os, "statvfs"):
        stat = os.statvfs(directory)
        if stat.f_files and required_files > stat.f_favail:
            raise ValueError(
                f"{directory} requires {required_files} free inodes, only {stat.f_favail} available"
            )


def _filesystem(path: Path) -> str:
    import psutil

    directory = _existing_parent(path).resolve()
    matches = [
        entry
        for entry in psutil.disk_partitions(all=True)
        if directory.is_relative_to(entry.mountpoint)
    ]
    return max(matches, key=lambda entry: len(entry.mountpoint)).fstype if matches else "unknown"


def _admit(spec: ExperimentSpec, profile: dict) -> dict:
    _single_case(spec)
    if type(profile.get("schema_version")) is not int or profile["schema_version"] != 1:
        raise ValueError("Expected resource-profile schema_version 1")
    if profile.get("memory_measured") is not True or not isinstance(
        profile.get("measurement_identity"), dict
    ):
        raise ValueError("Production requires measured memory and a matching profile identity")
    if profile.get("headroom_fraction") != 0.2:
        raise ValueError("Production resource profiles require 20 percent allocation headroom")
    allocation = _integer(profile, "allocation_bytes")
    cpus = _integer(profile, "requested_cpus")
    source = discover_resources()
    if cpus != spec.execution.cpus or cpus > source.cpu_limit:
        raise ValueError(
            f"Requested {cpus} CPUs, config requests {spec.execution.cpus}, allocation has {source.cpu_limit}"
        )
    if allocation > source.memory_limit:
        raise ValueError(
            f"Requested {allocation} bytes, discovered {source.memory_limit} bytes available"
        )
    if spec.execution.memory_limit is None or spec.execution.memory_limit > allocation:
        raise ValueError("Production execution.memory_limit must fit the declared job allocation")
    writer = _integer(profile, "writer_buffer_bytes")
    pool = _integer(profile, "native_result_pool_bytes")
    segment = _integer(profile, "segment_bytes")
    row_group = _integer(profile, "row_group_bytes")
    shots = _integer(profile, "shots_per_run")
    row = _integer(profile, "estimated_writer_row_bytes")
    task = _integer(profile, "task_shots")
    microbatch = _integer(profile, "decoder_microbatch_shots")
    inflight = _integer(profile, "max_in_flight_tasks")
    k = _integer(profile, "num_observables")
    cap = _integer(profile, "max_workspace_bytes")
    if (task, microbatch, inflight) != (
        spec.execution.tuning.task_shots,
        spec.execution.tuning.decoder_microbatch_shots,
        spec.execution.tuning.max_in_flight_tasks,
    ) or (writer, row_group, segment) != (
        spec.storage.tuning.writer_buffer_bytes,
        spec.storage.tuning.row_group_bytes,
        spec.storage.tuning.segment_bytes,
    ):
        raise ValueError(
            "Task, microbatch, inflight, writer and segment controls must match the resource profile"
        )
    if (
        type(profile.get("compaction")) is not bool
        or profile["compaction"] != spec.storage.compaction
    ):
        raise ValueError("Production requires a compaction setting matching the resource profile")
    if spec.sampling.shots_per_point > shots:
        raise ValueError(
            f"Replica requests {spec.sampling.shots_per_point} shots, profile allows {shots}"
        )
    if 5120 + 6 * task * (13 + 2 * k) > pool:
        raise ValueError("One native task exceeds the profiled result pool")
    if 1024 + task * (13 + 2 * k + 2 * row) > writer:
        raise ValueError("One native task exceeds the profiled writer budget")
    staging = spec.storage.scratch_directory or spec.storage.path
    staging_bytes = 2 * segment + row_group
    scratch_ram = _integer(profile, "tmpfs_reserve_bytes", 0)
    scratch_fs = _filesystem(staging)
    if scratch_fs in ("tmpfs", "ramfs") and scratch_ram < staging_bytes:
        raise ValueError(
            f"Memory-backed scratch requires a reserve of at least {staging_bytes} bytes"
        )
    _space(staging, staging_bytes, 8)
    output_fs = _filesystem(spec.storage.path)
    if output_fs in ("tmpfs", "ramfs"):
        raise ValueError("The durable run directory must use persistent storage")
    # Uncompressed row budget also covers pilots with few rows per file.
    output_bytes = shots * row * (2 if spec.storage.compaction else 1) + staging_bytes
    output_bytes += _integer(profile, "artifact_and_log_reserve_bytes", 0)
    _space(spec.storage.path, output_bytes, shots + 128)
    coordinator = _integer(profile, "coordinator_peak_bytes")
    worker = max(
        _integer(profile, "constructor_peak_bytes"), _integer(profile, "worker_peak_bytes")
    )
    workers = cpus - 1
    envelope = coordinator + max(1, workers) * worker + pool + 2 * writer + scratch_ram
    envelope += _integer(profile, "other_reserve_bytes", 0)
    ceiling = allocation * 4 // 5
    if envelope > ceiling:
        raise ValueError(
            f"Resident envelope requires {envelope} bytes, budget with reserve is {ceiling}"
        )
    return {
        "allocated_bytes": allocation,
        "usable_bytes": ceiling,
        "resident_envelope_bytes": envelope,
        "output_bytes": output_bytes,
        "output_filesystem": output_fs,
        "scratch_bytes": staging_bytes,
        "scratch_filesystem": scratch_fs,
        "workspace_cap_bytes": cap,
    }


@contextmanager
def _workspace_cap(value: int):
    before = os.environ.get(WORKSPACE_ENV)
    os.environ[WORKSPACE_ENV] = str(value)
    try:
        yield
    finally:
        if before is None:
            os.environ.pop(WORKSPACE_ENV, None)
        else:
            os.environ[WORKSPACE_ENV] = before


@contextmanager
def resolved_scratch(spec: ExperimentSpec, explicit_base: Path | None = None):
    """Keep staging private and restore temporary paths at exit."""
    base = explicit_base
    if (
        base is None
        and spec.storage.scratch_directory is None
        and os.environ.get("SLURM_JOB_ID")
        and not os.environ.get("PBS_JOBID")
    ):
        tmp = os.environ.get("TMPDIR")
        if tmp and Path(tmp).is_absolute() and Path(tmp).is_dir():
            base = Path(tmp)
    if base is not None:
        base = base.resolve(strict=True)
        if spec.storage.path.resolve().is_relative_to(base):
            raise ValueError("Durable output must be outside the private scratch base")
        with TemporaryDirectory(prefix="mero-parquet-", dir=base) as scratch:
            yield replace(spec, storage=replace(spec.storage, scratch_directory=Path(scratch)))
    else:
        with pbs_scratch(spec, os.environ) as resolved:
            yield resolved


def _prepare_native(configuration: dict, revision: str | None, identify: bool, pipe) -> None:
    try:
        # The native config is frozen and uses mappingproxy, so pass the input path and overrides.
        spec = ExperimentSpec.from_yaml(configuration["config"])
        spec = replace(
            spec,
            storage=replace(
                spec.storage,
                scratch_directory=configuration["scratch"],
                path=configuration["output"],
            ),
        )
        if spec.to_dict() != configuration["resolved"]:
            raise ValueError("Native YAML changed between admission and preflight")
        report = preflight(spec, revision=revision)
        if identify:
            report["measurement_identity"] = measurement_identity(spec)
        pipe.send((report, None))
    except Exception as error:  # noqa: BLE001 - report any native subprocess preparation failure.
        pipe.send((None, f"{type(error).__name__}: {error}"))
    finally:
        pipe.close()


def _disposable_preflight(config: Path, spec: ExperimentSpec, revision: str | None, identify: bool):
    ctx = multiprocessing.get_context("spawn")
    receiver, sender = ctx.Pipe(duplex=False)
    settings = {
        "config": config,
        "resolved": spec.to_dict(),
        "scratch": spec.storage.scratch_directory,
        "output": spec.storage.path,
    }
    process = ctx.Process(target=_prepare_native, args=(settings, revision, identify, sender))
    process.start()
    sender.close()
    try:
        report, error = receiver.recv()
    except EOFError as error:
        raise RuntimeError("Native preflight process exited before publishing a report") from error
    finally:
        receiver.close()
        process.join()
    if error is not None or process.exitcode:
        raise RuntimeError(f"Native preflight failed ({process.exitcode})\n{error}")
    return report


def _verify_preflight(report: dict, profile: dict) -> None:
    identity = report["measurement_identity"]
    if identity != profile["measurement_identity"]:
        keys = sorted(set(identity) | set(profile["measurement_identity"]))
        mismatches = [
            key for key in keys if identity.get(key) != profile["measurement_identity"].get(key)
        ]
        raise ValueError(f"Native preflight differs from measured profile: {', '.join(mismatches)}")
    if identity["owned_workspace_bytes"] > profile["max_workspace_bytes"]:
        raise ValueError("Measured native owned memory exceeds the declared workspace cap")
    if identity["dimensions"]["K"] != profile["num_observables"]:
        raise ValueError("Observable count disagrees with the resource profile")
    (policy,) = report["point_policies"].values()
    if policy["workers"] != profile["requested_cpus"] - 1:
        raise ValueError("Native preflight could not admit the profiled worker count")
    if policy["result_bytes"] > profile["native_result_pool_bytes"]:
        raise ValueError("Native preflight result pool exceeds the measured allowance")
    (case,) = policy["task_profiles"]
    if case["writer_row_bytes"] > profile["estimated_writer_row_bytes"]:
        raise ValueError("Native preflight writer rows exceed the measured allowance")


def _bounded_pilot(spec: ExperimentSpec) -> None:
    shots = spec.sampling.shots_per_point
    if shots > 1024 or shots * len(spec.points) * len(spec.cases) > 8192:
        raise ValueError("Pilot limits are 1024 shots/point and 8192 decoder rows")
    if spec.execution.cpus is None or spec.execution.cpus > min(8, discover_resources().cpu_limit):
        raise ValueError(
            "Pilot execution.cpus must be explicit and fit the eight-core development limit"
        )
    if any(case.adapter != ADAPTER for case in spec.cases):
        raise ValueError("MERO pilots must use the MERO raw DEM adapter")


def _load(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON mapping in {path}")
    return value


def _report(record: dict, path: Path | None = None) -> None:
    text = json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if path is None:
        print(text, end="", flush=True)
    else:
        path.write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--profile", type=Path, help="measured one-point production resource profile")
    mode.add_argument(
        "--pilot", action="store_true", help="run a bounded pilot without a production profile"
    )
    parser.add_argument("--receipt", type=Path, help="MERO offline deployment identity receipt")
    parser.add_argument(
        "--preflight", action="store_true", help="prepare and report without running shots"
    )
    parser.add_argument(
        "--report", type=Path, help="save the native preflight and admission record"
    )
    parser.add_argument(
        "--scratch-base", type=Path, help="create private scratch below this directory"
    )
    parser.add_argument(
        "--revision", help="MERO-BP implementation revision for native run metadata"
    )
    options = parser.parse_args(argv)
    if options.profile and not options.receipt:
        parser.error("--profile requires a deployment --receipt")

    stopped = False
    last_commit = float("-inf")

    def request_stop(_signal, _frame):
        nonlocal stopped
        stopped = True

    def progress(event: dict):
        nonlocal last_commit
        event_type = event["event"]
        if event_type == "commit":
            now = monotonic()
            if now - last_commit < 5.0:
                return
            last_commit = now
        if event_type in ("point_start", "commit", "point_end", "run_checkpointed"):
            print(json.dumps(event, sort_keys=True), flush=True)

    old_handlers = {
        name: signal.signal(name, request_stop) for name in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        spec = ExperimentSpec.from_yaml(options.config)
        installed = installed_identity()
        receipt = _load(options.receipt) if options.receipt else None
        if receipt is not None:
            _verify_receipt(receipt, installed)
        if options.pilot:
            _bounded_pilot(spec)
        with resolved_scratch(spec, options.scratch_base) as resolved:
            profile = _load(options.profile) if options.profile else None
            if profile is not None:
                for key in ("mero_wheel_sha256", "simulator_wheel_sha256"):
                    if profile.get(key) != receipt[key]:
                        raise ValueError(
                            f"Resource profile differs from deployment receipt at {key}"
                        )
            admission = _admit(resolved, profile) if profile is not None else None
            cap = admission["workspace_cap_bytes"] if admission else 64 * MIB
            with _workspace_cap(cap):
                report = _disposable_preflight(
                    options.config.resolve(),
                    resolved,
                    options.revision,
                    identify=profile is not None or len(spec.points) == len(spec.cases) == 1,
                )
                if profile is not None:
                    _verify_preflight(report, profile)
                _report(
                    {"installed": installed, "admission": admission, "native": report},
                    options.report,
                )
                if options.preflight or stopped:
                    return 130 if stopped else 0
                result = run(
                    resolved,
                    revision=options.revision,
                    on_progress=progress,
                    stop_requested=lambda: stopped,
                )
                print(result.path, flush=True)
    finally:
        for name, handler in old_handlers.items():
            signal.signal(name, handler)
    return 130 if stopped else 0


if __name__ == "__main__":
    raise SystemExit(main())
