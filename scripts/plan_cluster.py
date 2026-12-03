#!/usr/bin/env python3
"""Reviewable resource arithmetic; does not measure memory or launch a simulation."""

from __future__ import annotations

import argparse
import json
import math
from fractions import Fraction
from pathlib import Path


def integer(data: dict, key: str, minimum: int = 1) -> int:
    value = data[key]
    if type(value) is not int or value < minimum or value > 2**63 - 1:
        raise ValueError(f"{key} must be an integer in [{minimum}, 2**63-1]")
    return value


def calculate(data: dict) -> dict:
    if type(data.get("schema_version")) is not int or data["schema_version"] != 1:
        raise ValueError("Expected resource-profile schema_version 1")
    allocation = integer(data, "allocation_bytes")
    cpus = integer(data, "requested_cpus")
    parent = integer(data, "coordinator_peak_bytes")
    worker = integer(data, "worker_peak_bytes")
    writer = integer(data, "writer_buffer_bytes")
    pool = integer(data, "native_result_pool_bytes")
    scratch = integer(data, "tmpfs_reserve_bytes", 0)
    other = integer(data, "other_reserve_bytes", 0)
    task = integer(data, "task_shots")
    micro = integer(data, "decoder_microbatch_shots")
    inflight = integer(data, "max_in_flight_tasks")
    k = integer(data, "num_observables")
    shots = integer(data, "shots_per_run")
    row = integer(data, "estimated_writer_row_bytes")
    segment = integer(data, "segment_bytes")
    row_group = integer(data, "row_group_bytes")
    artifacts = integer(data, "artifact_and_log_reserve_bytes", 0)
    fraction = data.get("headroom_fraction", 0.2)
    if type(fraction) not in (int, float) or not math.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError("headroom_fraction must be finite and strictly between zero and one")
    if micro > min(256, task):
        raise ValueError("microbatch must fit the native 256-shot block and task size")
    if row_group > min(segment, writer):
        raise ValueError("row group must fit segment and writer budget")
    for flag in ("memory_measured", "disk_row_size_measured", "compaction"):
        if type(data.get(flag)) is not bool:
            raise ValueError(f"{flag} must be a boolean")

    # One case and two scalar metadata fields: exact formula at the pinned main.
    result_per_task = 5120 + 6 * task * (13 + 2 * k)
    max_requested_reservations = inflight * result_per_task
    usable = int(allocation * (1 - Fraction(str(fraction))))
    # Full worker peak includes imports, sampler, model and exercised microbatch.
    # IPC pool and writer reserves deliberately coexist with that peak.
    fixed = parent + 2 * writer + pool + scratch + other
    workers = max(0, cpus - 1)
    # For serial execution this duplicates some process baseline conservatively.
    native_instances = max(1, workers)
    requested_peak = fixed + native_instances * worker
    safe_workers = max(0, (usable - fixed) // worker)

    disk_row = data.get("parquet_bytes_per_row")
    if data["disk_row_size_measured"]:
        if type(disk_row) not in (int, float) or not math.isfinite(disk_row) or disk_row <= 0:
            raise ValueError("Measured disk planning requires positive finite parquet_bytes_per_row")
        payload = math.ceil(shots * Fraction(str(disk_row)))
    else:
        if disk_row is not None:
            raise ValueError("Set disk_row_size_measured when supplying parquet_bytes_per_row")
        payload = shots * row
    disk = payload * (2 if data["compaction"] else 1) + artifacts + 2 * segment + row_group
    reasons = []
    if requested_peak > usable:
        reasons.append("requested resident envelope exceeds the headroom-adjusted allocation")
    if result_per_task > pool:
        reasons.append("one task does not fit the native result admission pool")
    writer_per_task = 1024 + task * (13 + 2 * k + 2 * row)
    if writer_per_task > writer:
        reasons.append("one task does not fit the native writer admission budget")
    # If all desired tasks do not fit, native byte admission reduces concurrency;
    # this is reported rather than misrepresented as simultaneous allocation.
    free_output = data.get("available_output_bytes")
    if free_output is not None:
        if type(free_output) is not int or free_output < 0:
            raise ValueError("available_output_bytes must be nonnegative integer or null")
        if disk > free_output:
            reasons.append("planned durable disk envelope exceeds available output bytes")
    measured = data["memory_measured"]
    return {
        "scope": "one physical point, one view and one MERO case; planning arithmetic only",
        "assessment": "REJECT" if reasons else "FITS_DECLARED_ENVELOPE",
        "production_status": "MEASUREMENT_REQUIRED" if not measured else "NATIVE_PREFLIGHT_AND_PROFILE_IDENTITY_CHECK_REQUIRED",
        "reasons": reasons,
        "requested_cpus_including_coordinator": cpus,
        "requested_workers": workers,
        "usable_bytes_after_headroom": usable,
        "fixed_reserve_bytes": fixed,
        "requested_resident_envelope_bytes": requested_peak,
        "max_workers_by_declared_memory": safe_workers,
        "one_task_reserved_result_bytes": result_per_task,
        "one_task_writer_admission_bytes": writer_per_task,
        "desired_inflight_result_bytes": max_requested_reservations,
        "native_result_pool_bytes": pool,
        "inflight_tasks_fitting_result_pool": min(inflight, pool // result_per_task),
        "estimated_row_payload_bytes": payload,
        "native_writer_bytes_per_row": row,
        "durable_disk_envelope_bytes": disk,
        "disk_estimate_kind": "measured bytes/row" if data["disk_row_size_measured"] else "uncompressed conservative row estimate",
        "task_submit_complete_log_lines_approx": 2 * ((shots + task - 1) // task),
        "declared_measurement_identity": data.get("measurement_identity"),
        "limitations": [
            "No runtime limit is enforced by this calculator.",
            "Actual native preflight can select fewer workers and must still pass.",
            "File count also depends on checkpoint timing, schemas and compression; it is not ceil(payload/segment).",
            "The disk estimate is not a hard upper bound; Parquet footers and small checkpoint files need measured allowance.",
            "Filesystem quota, concurrent jobs, allocator peaks and profile identity need separate validation.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = calculate(json.loads(args.profile.read_text()))
    text = json.dumps(result, indent=2) + "\n"
    print(text, end="")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    return 1 if result["assessment"] == "REJECT" else 0


if __name__ == "__main__":
    raise SystemExit(main())
