"""Audit committed data and render the paired sliding-window study."""

from __future__ import annotations

import csv
import json
from collections import Counter
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .analysis_reader import KNOWN_STAGES, StageData, StageManifest, read_json, sha256
from .analysis_stats import (
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    exact_interval,
    histogram_p99,
    nearest_rank_p99,
    paired_binary,
    paired_stream_means,
    per_round,
)

MAIN_CONFIGURATION = "W6_F1_B256"
DEFAULT_MAIN_TARGET = 2_000_000
DIAGNOSTIC_SHOTS = 10_000
DIAGNOSTIC_ARM_COUNT = 48
FAMILIES = ("standard", "prior_tilt", "relay")
WORK_FIELDS = ("total_iterations", "edge_outputs")
POLICY_ROLES = {
    "cold": "window start from priors",
    "messages": "window-local clock with copied messages",
    "messages_global_clock": "persistent clock with copied messages and reset histories",
    "full_state": "persistent clock with copied messages and surviving histories",
}


def write_json(path, data):
    target = path.with_name(path.name + ".tmp")
    target.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    target.replace(path)


def write_csv(path, rows, fields=()):
    rows = iter(rows)
    first = next(rows, None)
    if first is None and not fields:
        return False
    target = path.with_name(path.name + ".tmp")
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or tuple(first), lineterminator="\n")
        writer.writeheader()
        if first is not None:
            writer.writerows(chain((first,), rows))
    target.replace(path)
    return True


def outcomes(values):
    e = (values & 1) != 0
    u = values >= 2
    return {"E": e, "U": u, "W": e & ~u, "F": e | u}


def arm_row(data):
    n = data.prefix
    m = data.manifest.repetitions
    tally = data.rollup
    edge = data.shots["c2v"] + data.shots["v2c"]
    histogram = Counter()
    for (_, sweeps, _, _, _), count in data.hist.items():
        histogram[sweeps] += count
    shots = data.shots
    row = {
        **data.identity,
        "N": n,
        "first_shot_id": 0,
        "exclusive_last_shot_id": n,
        "target_shots": data.manifest.target_shots,
        **{key: int(value.sum()) for key, value in outcomes(shots["outcome"]).items()},
        "E_and_U": int(np.count_nonzero(shots["outcome"] == 3)),
        "U_and_not_E": int(np.count_nonzero(shots["outcome"] == 2)),
        "valid_correct": int(np.count_nonzero(shots["outcome"] == 0)),
        "windows": tally["total_windows"],
        "committed_detector_blocks_per_stream": sum(w[1] for w in data.win_identity.values()),
        "terminal_commit_blocks": data.win_identity[max(data.win_identity)][1],
        "mean_window_sweeps": tally["total_iterations"] / tally["total_windows"],
        "p99_window_sweeps": histogram_p99(
            np.asarray(list(histogram)), np.asarray(list(histogram.values()))
        ),
        "total_sweeps": tally["total_iterations"],
        "mean_shot_sweeps": tally["total_iterations"] / n,
        "p99_shot_sweeps": nearest_rank_p99(shots["sweeps"]),
        "mean_shot_sweeps_per_extraction_round": tally["total_iterations"] / (n * m),
        "mean_max_window_sweeps": float(shots["max_window_sweeps"].mean()),
        "p99_max_window_sweeps": nearest_rank_p99(shots["max_window_sweeps"]),
        "worst_max_window_sweeps": int(shots["max_window_sweeps"].max()),
        "full_window_successes": sum(
            count for (_, key), count in data.windows.items() if key == "full_success"
        ),
        "early_successes": sum(
            count for (_, key), count in data.windows.items() if key == "early_success"
        ),
        "cap_hits": sum(count for (_, key), count in data.windows.items() if key == "cap_hits"),
        "invalid_commits": tally["invalid_commits"],
        "retired_checks": tally["retired_checks"],
        "invalid_checks": tally["invalid_checks"],
        "c2v_outputs_total": tally["c2v_outputs"],
        "v2c_outputs_total": tally["v2c_outputs"],
        "edge_outputs_total": tally["c2v_outputs"] + tally["v2c_outputs"],
        "virtual_dense_edge_outputs_total": tally.get("virtual_dense_edge_outputs"),
        "mean_c2v_outputs_per_stream": tally["c2v_outputs"] / n,
        "mean_v2c_outputs_per_stream": tally["v2c_outputs"] / n,
        "mean_edge_outputs_per_stream": (tally["c2v_outputs"] + tally["v2c_outputs"]) / n,
        "p99_edge_outputs_per_stream": nearest_rank_p99(edge),
        "mean_edge_outputs_per_extraction_round": (tally["c2v_outputs"] + tally["v2c_outputs"])
        / (n * m),
        "p99_edge_outputs_per_extraction_round": nearest_rank_p99(edge) / m,
        "marginal_updates": tally["marginal_updates"],
        "copied_state_bytes": tally["copied_bytes"],
    }
    n_windows = row["windows"]
    row.update(
        full_window_success_rate=row["full_window_successes"] / n_windows,
        early_success_rate=row["early_successes"] / n_windows,
        cap_hit_rate=row["cap_hits"] / n_windows,
        invalid_commit_event_rate=row["invalid_commits"] / n_windows,
        retiring_check_inconsistency_rate=(
            row["invalid_checks"] / row["retired_checks"] if row["retired_checks"] else None
        ),
    )
    for name in ("E", "U", "W", "F"):
        rate = row[name] / n
        low, high = exact_interval(row[name], n)
        row.update(
            {
                name + "_rate": rate,
                name + "_block_ci_low": low,
                name + "_block_ci_high": high,
            }
        )
        if name in {"E", "F"}:
            row.update(
                {
                    name + "_per_round": per_round(rate, m),
                    name + "_per_round_ci_low": per_round(low, m),
                    name + "_per_round_ci_high": per_round(high, m),
                }
            )
    if row["W"] != row["E"] - row["E_and_U"] or row["F"] != row["W"] + row["U"]:
        raise ValueError("E/U/W/F recount failed the outcome identities")
    return row


def window_positions(data):
    for index, (cls, blocks, checks) in sorted(data.win_identity.items()):
        count = data.windows[index, "windows"]
        if not count:
            continue
        u = data.windows[index, "invalid_commits"]
        bits = data.windows[index, "invalid_checks"]
        yield {
            **data.identity,
            "window_index": index,
            "window_class": cls,
            "commit_blocks": blocks,
            "retiring_checks_per_window": checks,
            "window_count": count,
            "invalid_commit_count": u,
            "invalid_retiring_check_count": bits,
            "invalid_commit_event_rate": u / count,
            "retiring_check_inconsistency_rate": bits / (checks * count) if checks else None,
            "cap_hit_rate": data.windows[index, "cap_hits"] / count,
            "full_window_success_rate": data.windows[index, "full_success"] / count,
        }


def histogram_rows(data):
    for bucket, count in sorted(data.hist.items()):
        index, iterations, full, capped, valid = bucket
        cls, size, checks = data.win_identity[index]
        yield {
            **data.identity,
            "window_index": index,
            "window_class": cls,
            "commit_blocks": size,
            "retiring_checks": checks,
            "iterations": iterations,
            "full_success": full,
            "cap_hit": capped,
            "commit_valid": valid,
            "frequency": count,
            "invalid_checks_sum": data.hist_invalid_checks[bucket],
        }


def write_histogram(path, stages):
    writer = None
    target = path.with_name(path.name + ".tmp")
    try:
        for stage in stages:
            for data in stage.arms.values():
                if not data.prefix:
                    continue
                table = pa.Table.from_pylist(list(histogram_rows(data)))
                if writer is None:
                    writer = pq.ParquetWriter(target, table.schema, compression="zstd")
                writer.write_table(table)
    finally:
        if writer is not None:
            writer.close()
    if writer is None:
        return False
    target.replace(path)
    return True


def exposure(data):
    tally = data.rollup
    total_real = tally["real_history_samples"]
    total_padded = tally["padded_history_samples"]
    relay_initial = (
        (data.prefix if data.arm.clock_policy == "persistent" else tally["total_windows"])
        if data.arm.decoder_family == "relay"
        else 0
    )
    return {
        **data.identity,
        "N": data.prefix,
        "priortilt_pulses": tally["pulses"],
        "priortilt_modified_rounds_entered": tally["pulses"],
        "relay_initial_segments_entered": relay_initial,
        "relay_legs_entered": relay_initial + tally["relay_resets"],
        "priortilt_pulses_per_stream": tally["pulses"] / data.prefix,
        "relay_leg_resets": tally["relay_resets"],
        "relay_leg_resets_per_stream": tally["relay_resets"] / data.prefix,
        "real_history_samples": total_real,
        "padded_history_samples": total_padded,
        "padded_history_fraction": total_padded / (total_real + total_padded)
        if total_real + total_padded
        else None,
        "total_completed_sweeps": tally["total_iterations"],
        "copied_state_bytes": tally["copied_bytes"],
    }


def resource_summary(run_root, stages):
    result = {}
    for stage in stages:
        name = stage.manifest.name
        receipts = [shard.receipt for shard in stage.shards]
        ready_shots = sum(r[1] - r[0] for r in stage.all_ranges)
        receipt_path = stage.manifest.directory / "resource_summary.json"
        arm_seconds = Counter()
        for receipt in receipts:
            arm_seconds.update(receipt.get("arm_decode_seconds", {}))
        result[name] = {
            "target_shots": stage.manifest.target_shots,
            "common_prefix_shots": stage.prefix,
            "ready_shots_including_out_of_prefix": ready_shots,
            "ready_decoder_streams": ready_shots * len(stage.arms),
            "manifest_path": str(stage.manifest.directory / "manifest.json"),
            "manifest_sha256": stage.manifest.sha256,
            "ranges": stage.all_ranges,
            "shards": len(stage.shards),
            "worker_task_wall_seconds_summed": sum(r["wall_seconds"] for r in receipts),
            "worker_task_cpu_seconds_summed": sum(r["cpu_seconds"] for r in receipts),
            "arm_decode_seconds_summed": dict(arm_seconds),
            "largest_worker_task_peak_rss_bytes": max(
                (r["peak_rss_bytes"] for r in receipts),
                default=None,
            ),
            "parquet_bytes": sum(
                (shard.path / component).stat().st_size
                for shard in stage.shards
                for component in ("shot_metrics.parquet", "window_iteration_histograms.parquet")
            ),
            "runtime_record": read_json(receipt_path) if receipt_path.is_file() else None,
        }
    global_receipt = run_root / "resource_summary.json"
    return {
        "stages": result,
        "runner_record": read_json(global_receipt) if global_receipt.is_file() else None,
        "notes": "Worker-task wall times may overlap. Summed task wall time is not whole-job wall time.",
    }


def by_family(stage, configuration=MAIN_CONFIGURATION):
    indexed = {}
    if stage is not None:
        for arm, data in stage.arms.items():
            if arm.configuration == configuration:
                indexed.setdefault(arm.decoder_family, {})[arm.transfer_mode] = data
    return indexed


def contrast_plan(stages):
    main = stages.get("main")
    diagnostics = stages.get("diagnostics")
    pilot = stages.get("pilot")
    basics = (
        ("message_reuse", "messages", "cold"),
        ("clock_continuation", "messages_global_clock", "messages"),
        ("history_transport", "full_state", "messages_global_clock"),
        ("full_policy_vs_cold", "full_state", "cold"),
    )
    for label, stage in (("main", main), ("pilot", pilot)):
        for modes in by_family(stage).values():
            for kind, left, right in basics:
                if {left, right} <= modes.keys():
                    yield label, kind, modes[left], modes[right]
    if not main or not diagnostics:
        return
    parent = by_family(main)
    diagnostic_modes = by_family(diagnostics)
    for family, modes in diagnostic_modes.items():
        base = parent.get(family, {})
        dense = "messages" if family == "standard" else "full_state"
        for kind, left, right in (
            ("marginal_seed_vs_cold", "marginal_seed", "cold"),
            ("marginal_seed_vs_messages", "marginal_seed", "messages"),
            ("boundary_history_reset", "full_state_boundary_reset", "full_state"),
            ("active_skipping", "full_state_active", dense),
        ):
            if left in modes and right in base:
                yield "diagnostics", kind, modes[left], base[right]
    for arm, data in diagnostics.arms.items():
        if arm.configuration != MAIN_CONFIGURATION:
            base = parent.get(arm.decoder_family, {})
            if arm.transfer_mode in base:
                yield "diagnostics", "window_cap_sensitivity", data, base[arm.transfer_mode]
    for configuration in diagnostics.manifest.configurations:
        if configuration != MAIN_CONFIGURATION:
            for modes in by_family(diagnostics, configuration).values():
                for kind, left, right in basics:
                    if {left, right} <= modes.keys():
                        yield "diagnostics", f"sensitivity_{kind}", modes[left], modes[right]
    for modes in parent.values():
        for kind, left, right in basics:
            if {left, right} <= modes.keys():
                yield "diagnostics", f"sensitivity_{kind}", modes[left], modes[right]


def _work_array(shots):
    return np.column_stack((shots["sweeps"], shots["c2v"] + shots["v2c"]))


def comparison(label, kind, left, right, *, bootstrap_replicates, diagnostic_prefix):
    if left.manifest.sample_set_id != right.manifest.sample_set_id:
        raise ValueError("Paired comparison uses different physical source sets")
    n = min(left.prefix, right.prefix)
    if label == "diagnostics":
        n = min(n, DIAGNOSTIC_SHOTS, diagnostic_prefix)
    if n == 0:
        return
    a, b = left.shots[:n], right.shots[:n]
    if not np.array_equal(a["truth"], b["truth"]):
        raise ValueError("Paired physical IDs across stages disagree in their observable truth")
    controls = {
        "stage": label,
        "contrast": kind,
        "sample_set_id": left.manifest.sample_set_id,
        "decoder_family": left.arm.decoder_family,
        "left_configuration": left.arm.configuration,
        "right_configuration": right.arm.configuration,
        "left_transfer_mode": left.arm.transfer_mode,
        "right_transfer_mode": right.arm.transfer_mode,
        "N": n,
        "first_shot_id": 0,
        "exclusive_last_shot_id": n,
    }
    if kind == "active_skipping" and any(
        not np.array_equal(a[field], b[field])
        for field in (
            "outcome",
            "prediction",
            "sweeps",
            "max_window_sweeps",
            "invalid_commits",
            "invalid_checks",
            "pulses",
            "relay_resets",
            "real_history_samples",
            "padded_history_samples",
        )
    ):
        raise ValueError(
            "Active skipping changed the dense parent's observable/commit outcomes or clock"
        )
    source = outcomes(a["outcome"])
    target = outcomes(b["outcome"])
    key = tuple(controls.values())
    for metric in ("E", "U", "W", "F"):
        yield {
            **controls,
            "metric": metric,
            **paired_binary(
                source[metric], target[metric], key=(key, metric), replicates=bootstrap_replicates
            ),
        }
    work = paired_stream_means(
        _work_array(a),
        _work_array(b),
        key=(key, "work"),
        replicates=bootstrap_replicates,
    )
    for metric, stats in zip(WORK_FIELDS, work, strict=True):
        yield {**controls, "metric": metric, **stats}


def paired_fields(pairs):
    return tuple(dict.fromkeys(field for pair in pairs for field in pair))


def check_stage_identity(stages):
    by_name = {s.manifest.name: s.manifest for s in stages}
    pilot = by_name.get("pilot")
    main = by_name.get("main")
    diagnostics = by_name.get("diagnostics")
    if pilot and main and pilot.sample_set_id == main.sample_set_id:
        raise ValueError("Pilot and primary science must use independent physical samples")
    if main and diagnostics and main.sample_set_id != diagnostics.sample_set_id:
        raise ValueError("Diagnostics and W/B checks must reuse the main physical source prefix")
    physical = [s.document["identity"].get("profile") for s in by_name.values()]
    if physical and any(value != physical[0] for value in physical):
        raise ValueError("Measured stages do not use one shared prepared physical profile")
    if physical and physical[0]:
        source = physical[0]
        params = source["physical"]
        resolved = (
            params["provider"],
            params["n"],
            params["k"],
            params["distance"],
            params["p"],
            params["rounds"],
            params["noise_profile"],
            params["parameters"]["memory_basis"],
            source["view"],
            source["full_detectors"],
            source["selected_detectors"],
            source["observables"],
        )
        if resolved != (
            "builtin.gong_bb_memory",
            144,
            12,
            12,
            0.003,
            48,
            "gong.ibm_circuit_noise.v1",
            "Z",
            "z_only",
            6912,
            3528,
            12,
        ):
            raise ValueError(f"Stage physical manifest differs from the frozen point: {resolved}")
    expected = {
        (MAIN_CONFIGURATION, family, mode)
        for family in FAMILIES
        for mode in (("cold", "messages") if family == "standard" else tuple(POLICY_ROLES))
    }
    for primary in (pilot, main):
        roster = (
            {(a.configuration, a.decoder_family, a.transfer_mode) for a in primary.arms}
            if primary
            else None
        )
        if primary and roster != expected:
            raise ValueError(f"{primary.name} does not declare all ten frozen primary arms")


def stage_complete(stage):
    """A reported stage is complete only when its own target prefix was audited."""
    return bool(stage and 0 < stage.prefix == stage.manifest.target_shots)


def study_plan(run_root, index):
    plan = {}
    for name, fallback_target, fallback_arm_count in (
        ("main", DEFAULT_MAIN_TARGET, 10),
        ("diagnostics", DIAGNOSTIC_SHOTS, DIAGNOSTIC_ARM_COUNT),
    ):
        directory = run_root / name
        manifest = index[name].manifest if name in index else None
        if manifest is None and (directory / "manifest.json").is_file():
            # A selective analysis can display the planned workload without loading its shards.
            manifest = StageManifest.load(directory)
        target = fallback_target if manifest is None else manifest.target_shots
        arm_count = fallback_arm_count if manifest is None else len(manifest.arms)
        planned_rows = target * arm_count
        if (
            manifest is not None
            and manifest.document.get("planned_decoder_streams", planned_rows) != planned_rows
        ):
            raise ValueError(
                f"{name} manifest workload does not equal target shots times arm count"
            )
        plan[name] = {
            "target_shots": target,
            "arm_count": arm_count,
            "planned_decoder_streams": planned_rows,
            "from_manifest": manifest is not None,
        }
    return plan


def checkpoint_amendment(run_root, plan):
    """Identify an extended study inheriting a previously observed checkpoint."""
    if not plan["from_manifest"]:
        return None
    sources = {}
    for filename in ("checkpoint_main_manifest.json", "checkpoint_origin.json"):
        for directory in (run_root, run_root / "main"):
            path = directory / filename
            if path.is_file():
                sources[filename] = path
                break
    original_path = sources.get("checkpoint_main_manifest.json")
    if original_path is None:
        return None
    original = read_json(original_path)
    original_target = original["target_shots"]
    if plan["target_shots"] == original_target:
        return None
    current = read_json(run_root / "main/manifest.json")
    if original["sample_set_id"] != current["sample_set_id"]:
        raise ValueError("Target amendment uses a different checkpoint sample set")
    origin = (
        read_json(sources["checkpoint_origin.json"]) if "checkpoint_origin.json" in sources else {}
    )
    receipts = {
        name: {"path": path.relative_to(run_root).as_posix(), "sha256": sha256(path)}
        for name, path in sources.items()
    }
    expected_original_sha = origin.get("manifest_sha256")
    if (
        expected_original_sha is not None
        and expected_original_sha != receipts["checkpoint_main_manifest.json"]["sha256"]
    ):
        raise ValueError("Previous main manifest differs from the checkpoint origin receipt")
    prefix = origin.get("common_prefix")
    if prefix is not None and (type(prefix) is not int or not 0 <= prefix <= original_target):
        raise ValueError("The inherited common prefix is outside the former main target")
    return {
        "previous_target_shots": original_target,
        "amended_target_shots": plan["target_shots"],
        "inherited_common_prefix_shots": prefix,
        "inherited_completed_shots": origin.get("completed_shots"),
        "inherited_decoder_streams": origin.get("completed_decoder_streams"),
        "sample_set_id": current["sample_set_id"],
        "receipts": receipts,
    }


def analyze(
    run_root,
    output=None,
    *,
    figures=True,
    stages=KNOWN_STAGES,
    bootstrap_replicates=BOOTSTRAP_REPLICATES,
):
    """Audit a snapshot of ready shards and publish estimates on their exact common prefix."""
    if bootstrap_replicates < 100:
        raise ValueError("At least 100 whole-stream bootstrap replicates are required")
    run_root = Path(run_root).resolve()
    output = Path(output or (run_root / "report")).resolve()
    if any(output.is_relative_to(run_root / name) for name in KNOWN_STAGES):
        raise ValueError("Analysis output cannot be placed in a native stage directory")
    output.mkdir(parents=True, exist_ok=True)
    available = [
        run_root / name
        for name in KNOWN_STAGES
        if name in stages and (run_root / name / "manifest.json").is_file()
    ]
    with TemporaryDirectory(prefix=".analysis-", dir=output) as scratch:
        loaded = [StageData.load(stage, Path(scratch)) for stage in available]
        check_stage_identity(loaded)
        index = {s.manifest.name: s for s in loaded}
        plan = study_plan(run_root, index)
        amendment = checkpoint_amendment(run_root, plan["main"])
        arms = [arm for stage in loaded for arm in stage.arms.values() if arm.prefix]
        diagnostic_prefix = index["diagnostics"].prefix if "diagnostics" in index else 0
        paired = [
            row
            for label, kind, original, control in contrast_plan(index)
            for row in comparison(
                label,
                kind,
                original,
                control,
                bootstrap_replicates=bootstrap_replicates,
                diagnostic_prefix=diagnostic_prefix,
            )
        ]
        points = [arm_row(arm) for arm in arms]
        positions = [row for arm in arms for row in window_positions(arm)]
        phases = [exposure(arm) for arm in arms]
        products = []
        tables = (
            ("point_summary.csv", points, ()),
            ("paired_comparisons.csv", paired, paired_fields(paired)),
            ("commit_position.csv", positions, ()),
            ("phase_exposure.csv", phases, ()),
        )
        for filename, records, fields in tables:
            if write_csv(output / filename, records, fields):
                products.append(filename)
        if write_histogram(output / "window_iteration_histograms.parquet", loaded):
            products.append("window_iteration_histograms.parquet")
        resources = resource_summary(run_root, loaded)
        write_json(output / "resource_summary.json", resources)
        products.append("resource_summary.json")
        report_data = {
            "schema_version": 1,
            "run_root": str(run_root),
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_replicates": bootstrap_replicates,
            "stages": resources["stages"],
            "study_plan": plan,
            "checkpoint_amendment": amendment,
            "primary_complete": stage_complete(index.get("main")),
            "diagnostics_complete": (
                stage_complete(index.get("diagnostics"))
                and plan["diagnostics"]["arm_count"] == DIAGNOSTIC_ARM_COUNT
            ),
            "physical_id_join": "(sample_set_id, shot_id), with truth equality checked",
            "products": products,
            "figures": [],
        }
        if figures and arms:
            from .analysis_plot import plot_study

            report_data["figures"] = plot_study(
                output / "figures",
                index,
                points,
                positions,
                paired,
            )
        from .analysis_report import write_report

        report = write_report(output, run_root, index, points, phases, paired, report_data)
        report_data["sha256"] = {
            path: sha256(output / path)
            for path in (*products, *report_data["figures"], report.name)
        }
        write_json(output / "analysis_manifest.json", report_data)
    return report_data


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stage", choices=KNOWN_STAGES, action="append")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    report = analyze(
        args.run_root, args.output, figures=not args.no_figures, stages=args.stage or KNOWN_STAGES
    )
    print(
        json.dumps(
            {"stages": report["stages"], "primary_complete": report["primary_complete"]}, indent=2
        )
    )
