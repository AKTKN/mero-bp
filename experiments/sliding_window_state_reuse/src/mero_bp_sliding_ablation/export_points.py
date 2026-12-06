"""Exact compact point, iteration, work and window summaries from audited prefixes."""

from __future__ import annotations

import csv
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .analysis_reader import OBSERVABLES, ROWS, read_json
from .analysis_stats import exact_interval, per_round

OUTCOMES = ("neither", "E_only", "U_only", "both")
PERCENTILES = (
    ("median", 1, 2),
    ("p90", 9, 10),
    ("p95", 19, 20),
    ("p99", 99, 100),
    ("p99_9", 999, 1000),
)
STAT_KEYS = ("count", "sum", "mean", "stddev", *(name for name, _, _ in PERCENTILES), "max")
METRICS = (
    "window_iterations",
    "shot_iterations",
    "maximum_window_iterations",
    "c2v_updates",
    "v2c_updates",
    "edge_updates",
    "iterations_per_extraction_round",
    "edge_updates_per_extraction_round",
)
ID_KEYS = [
    "arm_id",
    "stage",
    "analysis_group",
    "configuration",
    "decoder_family",
    "transfer_mode",
    "clock_policy",
    "sample_set_id",
    "stage_manifest_sha256",
    "target_shots",
    "N",
    "first_shot_id",
    "exclusive_last_shot_id",
    "construction",
    "code_n",
    "code_k",
    "distance",
    "physical_p",
    "noise_profile",
    "circuit_sha256",
    "matrix_model_hash",
    "memory_basis",
    "detector_view",
    "repetitions",
    "window",
    "stride",
    "cap",
    "sampling_seed",
    "intervention_seed",
    "intervention_rng",
    "native_sha256",
    "runner_sha256",
    "source_manifest_sha256",
]
RATE_KEYS = (
    *(
        f"{event}_{suffix}"
        for event in ("E", "U", "W", "F")
        for suffix in ("rate", "block_ci_low", "block_ci_high")
    ),
    *(
        f"{event}_{suffix}"
        for event in ("E", "F")
        for suffix in ("per_round", "per_round_ci_low", "per_round_ci_high")
    ),
)
WINDOW_KEYS = [
    "window_count",
    "full_window_convergences",
    "cap_hits",
    "cap_hits_converged",
    "cap_hits_not_converged",
    "invalid_commit_events",
    "retiring_check_count",
    "inconsistent_retiring_checks",
    "full_window_convergence_rate",
    "cap_hit_rate",
    "cap_nonconvergence_rate",
    "invalid_commit_event_rate",
    "retiring_check_inconsistency_rate",
]
TIME_KEYS = [
    "arm_decode_elapsed_seconds_sum",
    "arm_cpu_seconds",
    "stage_prefix_worker_elapsed_seconds_sum",
    "stage_prefix_worker_cpu_seconds_sum",
    "stage_prefix_peak_worker_rss_bytes",
    "stage_latest_attempt_wall_seconds",
    "stage_latest_attempt_peak_tree_rss_bytes",
]
POSITION_KEYS = [
    "window_index",
    "window_class",
    "start_detector_block",
    "right_detector_block_inclusive",
    "retire_stop_detector_block_exclusive",
    "commit_blocks",
    "retiring_checks_per_window",
    "visible_checks",
    "visible_variables",
    "visible_edges",
    "committed_variables",
    "new_variables",
    "retained_variables",
    "new_edges",
    "retained_edges",
    "mean_initial_residual_weight",
    "mean_final_visible_residual_weight",
    "mean_iterations",
    "median_iterations",
    "p95_iterations",
    "p99_iterations",
    "total_actual_edge_updates",
    "mean_actual_edge_updates",
    "window_edge_work_source",
]
TRADEOFF_KEYS = [
    "tradeoff_scope",
    "sample_N",
    "sample_first_shot_id",
    "sample_exclusive_last_shot_id",
    "E_rate",
    "F_rate",
    "U_rate",
    "invalid_commit_event_rate",
    "retiring_check_inconsistency_rate",
    "mean_window_iterations",
    "p99_window_iterations",
    "mean_shot_iterations",
    "p99_shot_iterations",
    "mean_edge_updates_per_shot",
    "p99_edge_updates_per_shot",
    "mean_edge_updates_per_extraction_round",
    "cold_arm_id",
    "cold_common_N",
    "cold_E_rate",
    "cold_F_rate",
    "cold_U_rate",
    "cold_invalid_commit_event_rate",
    "cold_mean_shot_iterations",
    "cold_mean_edge_updates_per_shot",
    "relative_E_reduction_vs_cold",
    "relative_F_reduction_vs_cold",
    "relative_U_reduction_vs_cold",
    "relative_invalid_commit_reduction_vs_cold",
    "relative_shot_iterations_reduction_vs_cold",
    "relative_edge_updates_reduction_vs_cold",
]
SCHEMAS = {
    "point_summary.csv": (
        *ID_KEYS,
        "E",
        "U",
        "W",
        "F",
        "U_and_not_E",
        "E_and_U",
        "valid_correct",
        *RATE_KEYS,
        "observable_count",
        *(f"observable_{i}_error_count" for i in range(OBSERVABLES)),
        *WINDOW_KEYS,
        "mean_invalid_commits_per_shot",
        *TIME_KEYS,
        "invalid_commits",
        "total_sweeps",
        "c2v_outputs_total",
        "v2c_outputs_total",
        *(f"{metric}_{stat}" for metric in METRICS for stat in STAT_KEYS),
    ),
    "window_iteration_frequencies.csv": (
        "arm_id",
        "window_class",
        "iterations",
        "full_window_converged",
        "commit_valid",
        "cap_hit",
        "frequency",
    ),
    "shot_iteration_frequencies.csv": ("arm_id", "metric", "outcome", "iterations", "frequency"),
    "edge_work_histograms.csv": (
        "arm_id",
        "metric",
        "outcome",
        "bin_lower_inclusive",
        "bin_upper_exclusive",
        "frequency",
        "observed_sum",
    ),
    "window_position_statistics.csv": ("arm_id", *POSITION_KEYS, *WINDOW_KEYS),
    "window_budget_tradeoff.csv": (
        "arm_id",
        "stage",
        "analysis_group",
        "configuration",
        "decoder_family",
        "transfer_mode",
        "clock_policy",
        "sample_set_id",
        "physical_p",
        "repetitions",
        "window",
        "stride",
        "cap",
        *TRADEOFF_KEYS,
    ),
}


def _arm_id(data):
    arm = data.arm
    return f"{data.manifest.name}/{arm.configuration}/{arm.decoder_family}/{arm.transfer_mode}"


def _identity(data):
    identity = data.manifest.document.get("identity", {})
    profile = identity.get("profile", {})
    physical = profile.get("physical", {})
    params = physical.get("parameters", {})
    name = data.manifest.name
    if name == "diagnostics":
        name = (
            "diagnostic_transfer"
            if data.arm.transfer_mode
            in {"marginal_seed", "full_state_boundary_reset", "full_state_active"}
            else "window_budget_sensitivity"
        )
    return {
        **data.identity,
        "arm_id": _arm_id(data),
        "analysis_group": name,
        "stage_manifest_sha256": data.manifest.sha256,
        "target_shots": data.manifest.target_shots,
        "N": data.prefix,
        "first_shot_id": 0,
        "exclusive_last_shot_id": data.prefix,
        "construction": physical.get("construction"),
        "code_n": physical.get("n"),
        "code_k": physical.get("k"),
        "distance": physical.get("distance"),
        "physical_p": physical.get("p"),
        "noise_profile": physical.get("noise_profile"),
        "circuit_sha256": profile.get("circuit_sha256"),
        "matrix_model_hash": profile.get("matrix_model_hash"),
        "memory_basis": params.get("memory_basis"),
        "detector_view": profile.get("view"),
        "sampling_seed": identity.get("sampling_seed"),
        "intervention_seed": identity.get("intervention_seed"),
        "intervention_rng": identity.get("rng"),
        "native_sha256": identity.get("native_sha256"),
        "runner_sha256": identity.get("runner_sha256"),
        "source_manifest_sha256": identity.get("source_manifest_sha256"),
    }


def _divide(a, b):
    return a / b if b else None


def _ranks(size):
    return tuple((size * a + b - 1) // b - 1 for _, a, b in PERCENTILES)


def _sum(values):
    if int(values.max(initial=0)) * len(values) > np.iinfo(np.uint64).max:
        return sum(map(int, values))
    return int(values.sum(dtype=np.uint64))


def _array_stats(values):
    n = len(values)
    ranks = _ranks(n)
    selected = np.partition(values, ranks)
    total = _sum(values)
    return {
        "count": n,
        "sum": total,
        "mean": total / n,
        "stddev": float(np.std(values, dtype=np.float64, ddof=1)) if n > 1 else None,
        **{name: int(selected[k]) for (name, _, _), k in zip(PERCENTILES, ranks, strict=True)},
        "max": int(values.max()),
    }


def _weighted_stats(hist):
    items = sorted(hist.items())
    n = sum(f for _, f in items)
    total = sum(value * f for value, f in items)
    mean = total / n
    keys = [value for value, _ in items]
    end = np.cumsum([f for _, f in items], dtype=np.int64)
    return {
        "count": n,
        "sum": total,
        "mean": mean,
        "stddev": (sum(f * (value - mean) ** 2 for value, f in items) / (n - 1)) ** 0.5
        if n > 1
        else None,
        **{
            name: keys[np.searchsorted(end, k + 1)]
            for (name, _, _), k in zip(PERCENTILES, _ranks(n), strict=True)
        },
        "max": keys[-1],
    }


def _accuracy(values):
    good, e_only, u_only, both = map(int, np.bincount(values, minlength=4))
    return {
        "E": e_only + both,
        "U": u_only + both,
        "W": e_only,
        "F": e_only + u_only + both,
        "U_and_not_E": u_only,
        "E_and_U": both,
        "valid_correct": good,
    }


def _interval_rates(counts, n, rounds):
    result = {}
    for name in ("E", "U", "W", "F"):
        low, high = exact_interval(counts[name], n)
        value = counts[name] / n
        result.update(
            {
                name + "_rate": value,
                name + "_block_ci_low": low,
                name + "_block_ci_high": high,
            }
        )
        if name in ("E", "F"):
            result.update(
                {
                    name + "_per_round": per_round(value, rounds),
                    name + "_per_round_ci_low": per_round(low, rounds),
                    name + "_per_round_ci_high": per_round(high, rounds),
                }
            )
    return result


def _observable_counts(data):
    actual = (
        data.manifest.document.get("identity", {})
        .get("profile", {})
        .get("observables", OBSERVABLES)
    )
    if not 0 <= actual <= OBSERVABLES:
        raise ValueError(f"Unsupported observable width for {_arm_id(data)}")
    mismatch = data.shots["truth"] ^ data.shots["prediction"]
    if np.any(mismatch >= 1 << actual):
        raise ValueError(f"Mismatch mask exceeds the recorded observable width for {_arm_id(data)}")
    by_mask = np.bincount(mismatch, minlength=1 << actual)
    masks = np.arange(len(by_mask))
    return {
        "observable_count": actual,
        **{
            f"observable_{i}_error_count": int(by_mask[(masks & (1 << i)) != 0].sum())
            for i in range(actual)
        },
    }


def _windows(data):
    """Separate physical-window and requested class histograms and reconcile both."""
    positions = {i: Counter() for i in data.win_identity}
    pooled, classes, solved_at_cap = Counter(), Counter(), Counter()
    for (i, sweeps, success, capped, valid), count in data.hist.items():
        positions[i][sweeps] += count
        pooled[sweeps] += count
        classes[(data.win_identity[i][0], sweeps, int(success), int(valid), int(capped))] += count
        if capped and success:
            solved_at_cap[i] += count
    return positions, pooled, classes, solved_at_cap


def _window_counts(data, indices, solved_at_cap):
    n = sum(data.windows[i, "windows"] for i in indices)
    caps = sum(data.windows[i, "cap_hits"] for i in indices)
    valid_at_cap = sum(solved_at_cap[i] for i in indices)
    full = sum(data.windows[i, "full_success"] for i in indices)
    invalid = sum(data.windows[i, "invalid_commits"] for i in indices)
    checks = sum(data.windows[i, "windows"] * data.win_identity[i][2] for i in indices)
    inconsistent = sum(data.windows[i, "invalid_checks"] for i in indices)
    return {
        "window_count": n,
        "full_window_convergences": full,
        "cap_hits": caps,
        "cap_hits_converged": valid_at_cap,
        "cap_hits_not_converged": caps - valid_at_cap,
        "invalid_commit_events": invalid,
        "retiring_check_count": checks,
        "inconsistent_retiring_checks": inconsistent,
        "full_window_convergence_rate": _divide(full, n),
        "cap_hit_rate": _divide(caps, n),
        "cap_nonconvergence_rate": _divide(caps - valid_at_cap, n),
        "invalid_commit_event_rate": _divide(invalid, n),
        "retiring_check_inconsistency_rate": _divide(inconsistent, checks),
    }


def _times(stage, data):
    receipts = [s.receipt for s in stage.shards if s.stop <= data.prefix]
    arm = data.arm
    case = f"{arm.configuration}/{arm.decoder_family}/{arm.transfer_mode}"

    def all_shards_sum(values):
        return sum(values) if values and all(v is not None for v in values) else None

    resource_file = stage.manifest.directory / "resource_summary.json"
    resource = read_json(resource_file) if resource_file.is_file() else {}
    return {
        "arm_decode_elapsed_seconds_sum": all_shards_sum(
            [r.get("arm_decode_seconds", {}).get(case) for r in receipts]
        ),
        "arm_cpu_seconds": None,
        "stage_prefix_worker_elapsed_seconds_sum": all_shards_sum(
            [r.get("wall_seconds") for r in receipts]
        ),
        "stage_prefix_worker_cpu_seconds_sum": all_shards_sum(
            [r.get("cpu_seconds") for r in receipts]
        ),
        "stage_prefix_peak_worker_rss_bytes": max(
            (r["peak_rss_bytes"] for r in receipts if r.get("peak_rss_bytes") is not None),
            default=None,
        ),
        "stage_latest_attempt_wall_seconds": resource.get("wall_seconds"),
        "stage_latest_attempt_peak_tree_rss_bytes": resource.get("tree_peak_rss_bytes"),
    }


def _position_rows(data, positions, solved_at_cap):
    declared = data.config.get("windows")
    reconstruct = (
        data.arm.transfer_mode != "full_state_active"
        and declared is not None
        and "virtual_dense_edge_outputs" in data.rollup
    )
    if reconstruct:
        work = sum(
            sum(i * f for i, f in histogram.items()) * declared[index]["edges"]
            for index, histogram in positions.items()
        )
        if not (
            work == data.rollup["c2v_outputs"] == data.rollup["v2c_outputs"]
            and 2 * work == data.rollup["virtual_dense_edge_outputs"]
        ):
            raise ValueError(
                f"Dense window work fails native counter reconciliation for {_arm_id(data)}"
            )
    for index, hist in sorted(positions.items()):
        counts = _window_counts(data, (index,), solved_at_cap)
        stats = _weighted_stats(hist)
        if stats["count"] != counts["window_count"]:
            raise ValueError(f"Window histogram and position counts differ for {_arm_id(data)}")
        geometry = declared[index] if declared else {}
        cls, blocks, retiring_checks = data.win_identity[index]
        start = geometry.get("start")
        actual_work = 2 * geometry["edges"] * stats["sum"] if reconstruct else None
        yield {
            "arm_id": _arm_id(data),
            "window_index": index,
            "window_class": cls,
            "start_detector_block": start,
            "right_detector_block_inclusive": geometry.get("right"),
            "retire_stop_detector_block_exclusive": start + blocks if start is not None else None,
            "commit_blocks": blocks,
            "retiring_checks_per_window": retiring_checks,
            "visible_checks": geometry.get("checks"),
            "visible_variables": geometry.get("variables"),
            "visible_edges": geometry.get("edges"),
            "committed_variables": geometry.get("committed_variables"),
            "new_variables": geometry.get("new_variables"),
            "retained_variables": geometry.get("retained_variables"),
            "new_edges": geometry.get("new_edges"),
            "retained_edges": geometry.get("retained_edges"),
            "mean_initial_residual_weight": None,
            "mean_final_visible_residual_weight": None,
            **{label + "_iterations": stats[label] for label in ("mean", "median", "p95", "p99")},
            "total_actual_edge_updates": actual_work,
            "mean_actual_edge_updates": _divide(actual_work, stats["count"])
            if actual_work is not None
            else None,
            "window_edge_work_source": "reconciled_dense_edges_x_sweeps_x_two"
            if reconstruct
            else "unavailable",
            **counts,
        }


def _shot_frequencies(arm_id, data):
    for label, field in (
        ("shot_iterations", "sweeps"),
        ("maximum_window_iterations", "max_window_sweeps"),
    ):
        values = data.shots[field]
        if int(values.max()) > data.config["cap"] * len(data.win_identity):
            raise ValueError(f"Unexpected sweep range for {arm_id}")
        counts = np.bincount(4 * values.astype(np.intp) + data.shots["outcome"])
        if int(counts.sum()) != data.prefix:
            raise ValueError(f"Shot histogram does not match analyzed streams for {arm_id}")
        for code in np.flatnonzero(counts):
            yield (arm_id, label, OUTCOMES[code % 4], code // 4, counts[code])


def _edge_histogram(arm_id, label, values, outcome, total):
    maximum = int(values.max())
    bounds = sorted(
        {
            0,
            *(
                2**i + step * 2**i // 4
                for i in range(maximum.bit_length() + 1)
                for step in range(4)
            ),
        }
    )
    last = next(i for i, bound in enumerate(bounds) if bound > maximum)
    edges = np.asarray(bounds[: last + 1], dtype=np.uint64)
    bins = np.searchsorted(edges, values, side="right") - 1
    codes = 4 * bins + outcome
    counts = np.bincount(codes)
    sums = np.zeros(len(counts), dtype=np.uint64)
    np.add.at(sums, codes, values)
    if int(counts.sum()) != len(values) or _sum(sums) != total:
        raise ValueError(f"Binned edge work disagrees with measured counters for {arm_id}/{label}")
    for code in np.flatnonzero(counts):
        i = code // 4
        yield (arm_id, label, OUTCOMES[code % 4], edges[i], edges[i + 1], counts[code], sums[code])


def _point(stage, data, writers):
    identity = _identity(data)
    arm_id = identity["arm_id"]
    n, rounds = data.prefix, identity["repetitions"]
    positions, pooled, classes, solved_at_cap = _windows(data)
    counts = _window_counts(data, positions, solved_at_cap)
    tally = data.rollup
    work = {
        "window_iterations": _weighted_stats(pooled),
        "shot_iterations": _array_stats(data.shots["sweeps"]),
        "maximum_window_iterations": _array_stats(data.shots["max_window_sweeps"]),
    }
    total = work["shot_iterations"]["sum"]
    if (
        not total == work["window_iterations"]["sum"] == tally["total_iterations"]
        or not work["window_iterations"]["count"]
        == counts["window_count"]
        == tally["total_windows"]
        or counts["invalid_commit_events"] != tally["invalid_commits"]
        or counts["inconsistent_retiring_checks"] != tally["invalid_checks"]
        or counts["retiring_check_count"] != tally["retired_checks"]
        or sum(classes.values()) != counts["window_count"]
    ):
        raise ValueError(f"Point and window counters disagree for {arm_id}")
    for label, field in (("c2v_updates", "c2v"), ("v2c_updates", "v2c"), ("edge_updates", None)):
        values = data.shots[field] if field else data.shots["c2v"] + data.shots["v2c"]
        expected = (
            tally[field + "_outputs"] if field else tally["c2v_outputs"] + tally["v2c_outputs"]
        )
        work[label] = _array_stats(values)
        if work[label]["sum"] != expected:
            raise ValueError(f"Actual edge work differs from audited counters for {arm_id}/{label}")
        writers["edge_work_histograms.csv"].writerows(
            _edge_histogram(arm_id, label, values, data.shots["outcome"], expected)
        )
    for output_label, input_label in (
        ("iterations_per_extraction_round", "shot_iterations"),
        ("edge_updates_per_extraction_round", "edge_updates"),
    ):
        work[output_label] = {
            key: v if key == "count" or v is None else v / rounds
            for key, v in work[input_label].items()
        }
    accuracy = _accuracy(data.shots["outcome"])
    if accuracy["valid_correct"] + accuracy["F"] != n:
        raise ValueError(f"E/U contingency does not account for all shots for {arm_id}")
    row = {
        **identity,
        **accuracy,
        **_interval_rates(accuracy, n, rounds),
        **_observable_counts(data),
        **counts,
        "mean_invalid_commits_per_shot": counts["invalid_commit_events"] / n,
        **_times(stage, data),
        "invalid_commits": tally["invalid_commits"],
        "total_sweeps": total,
        "c2v_outputs_total": tally["c2v_outputs"],
        "v2c_outputs_total": tally["v2c_outputs"],
        **{
            f"{label}_{stat}": value
            for label, group in work.items()
            for stat, value in group.items()
        },
    }
    writers["point_summary.csv"].writerow(row)
    writers["window_iteration_frequencies.csv"].writerows(
        (arm_id, *key, count) for key, count in sorted(classes.items())
    )
    writers["shot_iteration_frequencies.csv"].writerows(_shot_frequencies(arm_id, data))
    writers["window_position_statistics.csv"].writerows(
        _position_rows(data, positions, solved_at_cap)
    )
    return row


def _aligned_window_stats(stage, n):
    """Build exact matched-prefix window quantiles only when whole shards cover it."""
    if not 0 < n < stage.prefix:
        return {}
    included = [shard for shard in stage.shards if shard.stop <= n]
    if not included or included[-1].stop != n:
        return {}
    roster = {
        (arm.configuration, arm.decoder_family, arm.transfer_mode): _arm_id(data)
        for arm, data in stage.arms.items()
    }
    histograms = {arm_id: Counter() for arm_id in roster.values()}
    columns = ("configuration", "decoder_family", "transfer_mode", "iterations", "frequency")
    for shard in included:
        parquet = pq.ParquetFile(shard.path / "window_iteration_histograms.parquet")
        for batch in parquet.iter_batches(columns=columns, batch_size=ROWS, use_threads=False):
            for cfg, family, mode, it, count in zip(
                *(col.to_pylist() for col in batch.columns), strict=True
            ):
                histograms[roster[(cfg, family, mode)]][it] += count
    return {arm_id: _weighted_stats(hist) for arm_id, hist in histograms.items()}


def _tradeoff_metrics(data, point, n, aligned):
    if n == data.prefix:
        return {
            **{
                k: point[k]
                for k in (
                    "E_rate",
                    "F_rate",
                    "U_rate",
                    "invalid_commit_event_rate",
                    "retiring_check_inconsistency_rate",
                )
            },
            "mean_window_iterations": point["window_iterations_mean"],
            "p99_window_iterations": point["window_iterations_p99"],
            "mean_shot_iterations": point["shot_iterations_mean"],
            "p99_shot_iterations": point["shot_iterations_p99"],
            "mean_edge_updates_per_shot": point["edge_updates_mean"],
            "p99_edge_updates_per_shot": point["edge_updates_p99"],
            "mean_edge_updates_per_extraction_round": point[
                "edge_updates_per_extraction_round_mean"
            ],
        }
    values = data.shots[:n]
    accuracy = _accuracy(values["outcome"])
    sweeps = _array_stats(values["sweeps"])
    edges = _array_stats(values["c2v"] + values["v2c"])
    windows = n * len(data.win_identity)
    checks = n * sum(geometry[2] for geometry in data.win_identity.values())
    histogram = aligned.get(_arm_id(data))
    if histogram and (histogram["count"] != windows or histogram["sum"] != sweeps["sum"]):
        raise ValueError(
            f"Matched window histogram disagrees with endpoint work for {_arm_id(data)}"
        )
    return {
        **{name + "_rate": accuracy[name] / n for name in ("E", "U", "F")},
        "invalid_commit_event_rate": _divide(_sum(values["invalid_commits"]), windows),
        "retiring_check_inconsistency_rate": _divide(_sum(values["invalid_checks"]), checks),
        "mean_window_iterations": _divide(sweeps["sum"], windows),
        "p99_window_iterations": histogram["p99"] if histogram else None,
        "mean_shot_iterations": sweeps["mean"],
        "p99_shot_iterations": sweeps["p99"],
        "mean_edge_updates_per_shot": edges["mean"],
        "p99_edge_updates_per_shot": edges["p99"],
        "mean_edge_updates_per_extraction_round": edges["mean"] / data.manifest.repetitions,
    }


def _tradeoff_rows(stages, points):
    main, diagnostics = stages.get("main"), stages.get("diagnostics")
    matched = (
        min(main.prefix, diagnostics.prefix, 10_000)
        if main
        and diagnostics
        and main.manifest.sample_set_id == diagnostics.manifest.sample_set_id
        else 0
    )
    eligible = [data for stage in stages.values() for data in stage.arms.values() if data.prefix]
    if matched:
        base_truth = next(iter(main.arms.values())).shots["truth"][:matched]
        diagnostic_truth = next(iter(diagnostics.arms.values())).shots["truth"][:matched]
        if not np.array_equal(base_truth, diagnostic_truth):
            raise ValueError("W/B cohorts share a sample identity but paired truths differ")
        aligned = _aligned_window_stats(main, matched) | _aligned_window_stats(diagnostics, matched)
    else:
        aligned = {}
    cold = {
        (data.manifest.name, data.arm.configuration, data.arm.decoder_family): data
        for data in eligible
        if data.arm.transfer_mode == "cold"
    }
    cached = {}
    compared = (
        ("E_rate", "E"),
        ("F_rate", "F"),
        ("U_rate", "U"),
        ("invalid_commit_event_rate", "invalid_commit"),
        ("mean_shot_iterations", "shot_iterations"),
        ("mean_edge_updates_per_shot", "edge_updates"),
    )

    def metrics(data, n):
        arm_id = _arm_id(data)
        key = arm_id, n
        if key not in cached:
            cached[key] = _tradeoff_metrics(data, points[arm_id], n, aligned)
        return cached[key]

    for data in eligible:
        identity = points[_arm_id(data)]
        stage, cfg, family = data.manifest.name, data.arm.configuration, data.arm.decoder_family
        control = cold.get((stage, cfg, family))
        if control is None and stage == "diagnostics" and matched:
            control = cold.get(("main", cfg, family))
        targets = [("whole_arm_prefix", data.prefix)]
        if matched and stage in ("main", "diagnostics"):
            targets.append(("wb_matched_main_diagnostics_prefix", matched))
        for scope, n in targets:
            baseline_n = min(control.prefix, n) if control is not None else None
            if control is not None:
                if (
                    data.manifest.sample_set_id != control.manifest.sample_set_id
                    or not np.array_equal(
                        data.shots["truth"][:baseline_n], control.shots["truth"][:baseline_n]
                    )
                ):
                    raise ValueError(
                        f"Cold comparison cannot align physical shots for {_arm_id(data)}"
                    )
                baseline = metrics(control, baseline_n)
                alternative = metrics(data, baseline_n)
            else:
                baseline, alternative = {}, {}
            yield {
                **{
                    key: identity[key]
                    for key in SCHEMAS["window_budget_tradeoff.csv"]
                    if key in identity
                },
                "tradeoff_scope": scope,
                "sample_N": n,
                "sample_first_shot_id": 0,
                "sample_exclusive_last_shot_id": n,
                **metrics(data, n),
                "cold_arm_id": _arm_id(control) if control is not None else None,
                "cold_common_N": baseline_n,
                **{"cold_" + key: baseline.get(key) for key, _ in compared},
                **{
                    f"relative_{label}_reduction_vs_cold": (baseline[key] - alternative[key])
                    / baseline[key]
                    if baseline.get(key)
                    else None
                    for key, label in compared
                },
            }


def write_points(stages, output):
    """Write the six tables, consuming StageData's audited common prefixes."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    points = {}
    simple = {
        "window_iteration_frequencies.csv",
        "shot_iteration_frequencies.csv",
        "edge_work_histograms.csv",
    }
    with ExitStack() as stack:
        writers = {}
        for filename, schema in SCHEMAS.items():
            file = stack.enter_context((output / filename).open("w", encoding="utf-8", newline=""))
            if filename in simple:
                writer = csv.writer(file, lineterminator="\n")
                writer.writerow(schema)
            else:
                writer = csv.DictWriter(file, schema, lineterminator="\n")
                writer.writeheader()
            writers[filename] = writer
        for stage in stages.values():
            for data in stage.arms.values():
                if data.prefix:
                    arm_id = _arm_id(data)
                    if arm_id in points:
                        raise ValueError(f"Nonunique point identity {arm_id}")
                    points[arm_id] = _point(stage, data, writers)
        writers["window_budget_tradeoff.csv"].writerows(_tradeoff_rows(stages, points))
    return list(SCHEMAS)


def data_dictionary():
    return """## Point, iteration and work tables

An empty field means unavailable or undefined. A zero is a measured count or estimate.
Frequencies are integers. Zero-frequency bins are omitted. All IDs are zero-based and
shot intervals are half-open. The detail tables reference the unique
`arm_id = stage/configuration/decoder_family/transfer_mode` in `point_summary.csv`.
Do not pool separate stages or separate physical sample sets.

### point_summary.csv

One row per arm and its verified contiguous physical-shot prefix.

| Columns | Meaning |
| --- | --- |
| `arm_id`, `stage`, `analysis_group` | Join key, native stage, and interpretation (main, smoke, pilot, diagnostic transfer or W/B sensitivity). |
| `configuration`, `decoder_family`, `transfer_mode`, `clock_policy` | Recorded geometry ID, decoder family and state-transfer and intervention-clock policies. |
| `sample_set_id`, `sampling_seed`, `N`, `target_shots` | Physical sample identity and seed, included shots, and locked target. |
| `first_shot_id`, `exclusive_last_shot_id` | Bounds of the contiguous prefix included in the row. |
| `construction`, `code_n`, `code_k`, `distance`, `physical_p` | Code name, physical size, logical size, nominal distance and physical error probability. |
| `noise_profile`, `circuit_sha256`, `matrix_model_hash` | Recorded noise profile and exact circuit and matrix-model identities. |
| `memory_basis`, `detector_view`, `repetitions` | Memory basis, projection and number of physical extraction rounds R. |
| `window`, `stride`, `cap` | Width W and stride in detector blocks, and maximum completed sweeps B per window. |
| `intervention_seed`, `intervention_rng` | Native intervention draw seed and scheme identity. |
| `stage_manifest_sha256`, `native_sha256`, `runner_sha256`, `source_manifest_sha256` | Digests of the archived stage and source manifests and realized implementation. Use the manifests for detailed parameters. |
| `E`, `U`, `W`, `F` | Shot counts of logical block mismatch, any invalid commit, logical mismatch with all commits valid, and logical mismatch or any invalid commit. |
| `U_and_not_E`, `E_and_U`, `valid_correct` | Invalid commit with correct logical block, both invalid commit and logical mismatch, and neither. Together with W these are the four disjoint E/U cells. |
| `E_rate`, `U_rate`, `W_rate`, `F_rate` and their `*_block_ci_low/high` | Block event probabilities with N as denominator and two-sided 95% Clopper–Pearson intervals. |
| `E_per_round`, `F_per_round` and their `*_per_round_ci_low/high` | Survival transformation 1 − (1 − block rate)^(1/R) applied to the block estimate and interval endpoints. |
| `observable_count`, `observable_0_error_count` through `observable_11_error_count` | Number of stored observables and count of mismatched bits at each recorded index, from truth XOR prediction. A shot may contribute to more than one bit count. |
| `window_count`, `full_window_convergences` | All evaluated windows and number with a valid final full-window syndrome, including successes exactly at B. |
| `cap_hits`, `cap_hits_converged`, `cap_hits_not_converged` | Windows using B sweeps and their converged and unresolved counts. |
| `invalid_commit_events`, `retiring_check_count`, `inconsistent_retiring_checks` | Windows with invalid commitments, number of retiring checks evaluated, and sum of inconsistent retiring checks. |
| `full_window_convergence_rate`, `cap_hit_rate`, `cap_nonconvergence_rate`, `invalid_commit_event_rate` | The corresponding counts divided by all evaluated windows. Cap nonconvergence uses unresolved cap hits. |
| `retiring_check_inconsistency_rate`, `mean_invalid_commits_per_shot` | Inconsistent retiring checks divided by all retiring checks, and invalid commit events divided by N. |
| `invalid_commits`, `total_sweeps`, `c2v_outputs_total`, `v2c_outputs_total` | Compatibility aliases for native invalid commit, sweep, C2V work and V2C work totals. |
| `arm_decode_elapsed_seconds_sum` | Sum of recorded per-arm elapsed seconds across all prefix shards, blank if any shard lacks it. Concurrent task intervals can overlap. |
| `arm_cpu_seconds` | Unavailable because native receipts record CPU consumption per worker task, shared by arms. |
| `stage_prefix_worker_elapsed_seconds_sum`, `stage_prefix_worker_cpu_seconds_sum` | Sums of whole worker task elapsed and CPU seconds for prefix shards across every arm in the stage. These stage-level values repeat across arm rows. |
| `stage_prefix_peak_worker_rss_bytes` | Maximum recorded process RSS among workers contributing prefix shards. |
| `stage_latest_attempt_wall_seconds`, `stage_latest_attempt_peak_tree_rss_bytes` | Wall duration and peak process-tree RSS of the recorded latest attempt when available. These are attempt-level values. |

The remaining columns are `<metric>_<stat>`. Metrics are `window_iterations` (completed
sweeps per evaluated window), `shot_iterations` (total sweeps per stream),
`maximum_window_iterations` (largest window sweep count within a stream), `c2v_updates`,
`v2c_updates`, and `edge_updates` (actual output evaluations per stream in each direction
or their sum), plus `iterations_per_extraction_round` and
`edge_updates_per_extraction_round` (the corresponding whole-stream measurement divided by R).
Each metric has `count`, `sum`, `mean`, sample `stddev` (divisor count − 1, blank below two
observations), `median`, `p90`, `p95`, `p99`, `p99_9` and `max`. Percentiles use
the nearest rank including capped observations. The count is `window_count` for
window iterations and N otherwise. For a metric per round, recover an exact unnormalized
integer sum from `total_sweeps` or `edge_updates_sum`.

### window_iteration_frequencies.csv

Group by `arm_id`, `window_class` (initial, interior or terminal), `iterations` (completed
sweeps), `full_window_converged`, `commit_valid` and `cap_hit` (binary 0/1 flags).
`frequency` is the exact number of windows in the group. Initial and terminal windows
each have N observations, and the interior denominator is the number of interior
positions times N. For a convergence hazard at sweep t, divide converged counts at t
by all included windows with iterations at least t within the class. Unresolved
cap hits are censored at B for this purpose.

### shot_iteration_frequencies.csv

Group by `arm_id`, `metric` (`shot_iterations` or `maximum_window_iterations`),
`outcome` (disjoint E/U cell `neither`, `E_only`, `U_only` or `both`) and exact
integer `iterations`. `frequency` is the number of physical streams. The metric-wide
denominator is N, and the outcome denominator is its cell count in the point summary.

### edge_work_histograms.csv

Group by `arm_id`, `metric` (`c2v_updates`, `v2c_updates` or total `edge_updates`),
`outcome` as above, and stated integer interval
[`bin_lower_inclusive`, `bin_upper_exclusive`). Bins divide successive powers of two
into four equal integer intervals where possible, with [0,1) separately.
`frequency` is the count of streams and `observed_sum` is the exact sum of measured
output evaluations in the bin. Use point-summary quantiles for exact work ranks.
The metric-wide denominator is N, and the outcome denominator is its E/U cell count.

### window_position_statistics.csv

Group by `arm_id` and `window_index` (zero-based physical position).
`window_class` distinguishes initial, interior and terminal.
`start_detector_block` and `right_detector_block_inclusive` give the visible span.
`retire_stop_detector_block_exclusive` is start plus `commit_blocks`.
`retiring_checks_per_window`, `visible_checks`, `visible_variables`, and `visible_edges`
are static graph sizes. `committed_variables`, `new_variables`, `retained_variables`,
`new_edges` and `retained_edges` are static counts when individually recorded.
`mean_initial_residual_weight` and `mean_final_visible_residual_weight` would be mean
visible syndrome mismatch weights before and after decoding. The saved schema does
not record them. `mean_iterations`, `median_iterations`, `p95_iterations`, and
`p99_iterations` come from the exact position histogram. The convergence, cap, commit
and retiring-check counts and rates use the point-summary definitions but denominators
at this position. `total_actual_edge_updates` and `mean_actual_edge_updates` are
available for dense arms when audited directional counts reconcile exactly with the
sum over positions of observed sweeps times graph edges. The mean divides by evaluated
windows. `window_edge_work_source` records that reconstruction or `unavailable`.
Active-arm position work is unavailable from per-stream totals.

### window_budget_tradeoff.csv

The arm and setup columns use the point-summary meanings. For each arm,
`tradeoff_scope=whole_arm_prefix` uses its analyzed full prefix.
`wb_matched_main_diagnostics_prefix` restricts both cohorts to the same first 10,000
main IDs or their shorter verified common prefix. Use only the latter scope to
compare W/B settings on equal samples. `sample_N`, `sample_first_shot_id` and
`sample_exclusive_last_shot_id` record its count and bounds. `E_rate`, `F_rate`,
`U_rate`, `invalid_commit_event_rate`, and `retiring_check_inconsistency_rate` use
the point-summary definitions within that sample. `mean_window_iterations`,
`p99_window_iterations`, `mean_shot_iterations`, and `p99_shot_iterations` use
the corresponding exact histogram or shot counters. A restricted p99 window rank
is blank if its cutoff bisects a source shard whose histogram cannot be split.
`mean_edge_updates_per_shot`, `p99_edge_updates_per_shot` and
`mean_edge_updates_per_extraction_round` use measured stream edge totals. The final
field divides mean stream edge work by R.

`cold_arm_id` identifies the cold control of the same decoder family and geometry.
`cold_common_N` is the shared prefix used for relative comparisons. The
`cold_E_rate`, `cold_F_rate`, `cold_U_rate`, `cold_invalid_commit_event_rate`,
`cold_mean_shot_iterations`, and `cold_mean_edge_updates_per_shot` columns give
the cold values on that interval. Each `relative_*_reduction_vs_cold` is
(cold − alternative) / cold on those same IDs. Positive values favor the
alternative for that statistic. The six stems correspond to block E, block F,
block U, invalid commits per window, mean shot sweeps and mean actual edges per
stream. Zero baseline values and unavailable cold controls give blanks.
"""
