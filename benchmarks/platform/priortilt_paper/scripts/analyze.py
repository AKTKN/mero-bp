#!/usr/bin/env python3
"""Read verified native datasets and compute the paper's linear X+Z statistic."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import subprocess
from bisect import bisect_left
from collections import Counter
from contextlib import ExitStack, closing
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryFile, gettempdir

import numpy as np
from qec_decoder_sim.benchmark import open_dataset
from qec_decoder_sim.campaign import load_campaign_lock
from scipy.stats import binomtest

BENCHMARK = Path(__file__).resolve().parents[1]
CASE_ORDER = {
    "mero": "MERO-BP",
    "priortilt": "PriorTilt",
    "relay": "Relay-BP-1",
    "beamsearch": "BeamSearch",
}
ROWS = 4096
WORK_CAPS = {
    "mero_bp.iterations": 18060,
    "priortilt.iterations": 18060,
    "priortilt.rounds": 3000,
    "relay_bp.iterations": 18080,
}
CONFIDENCE = 0.95
SIMULTANEOUS_COMPONENT = 1 - (1 - CONFIDENCE) / 2
PUBLICATION_PIN = "8eefd37d694b5942fe60ec6d5c82ce97f3d2a450"


def exact_rate(events, shots, confidence=CONFIDENCE):
    if events is None or shots == 0:
        return {"estimate": None, "low": None, "high": None}
    result = binomtest(events, shots)
    interval = result.proportion_ci(confidence, method="exact")
    return {"estimate": result.proportion_estimate, "low": interval.low, "high": interval.high}


def summed_rate(x_count, x_shots, z_count, z_shots, rounds):
    x = exact_rate(x_count, x_shots, SIMULTANEOUS_COMPONENT)
    z = exact_rate(z_count, z_shots, SIMULTANEOUS_COMPONENT)
    return {
        key: (x[key] + z[key]) / rounds if x[key] is not None and z[key] is not None else None
        for key in x
    }


def paired_rate(left_only, right_only, shots):
    """A simultaneous exact interval for the difference in discordant probabilities."""
    left = exact_rate(left_only, shots, SIMULTANEOUS_COMPONENT)
    right = exact_rate(right_only, shots, SIMULTANEOUS_COMPONENT)
    discordant = left_only + right_only
    return {
        "left_only": left_only,
        "right_only": right_only,
        "risk_difference": left["estimate"] - right["estimate"],
        "low": left["low"] - right["high"],
        "high": left["high"] - right["low"],
        "mcnemar_exact_p": binomtest(left_only, discordant).pvalue if discordant else 1.0,
    }


def add_span(spans, start, stop):
    """Check disjoint contiguous batch spans independently of segment order."""
    index = bisect_left(spans, (start,))
    left = right = index
    if index and spans[index - 1][1] >= start:
        previous_start, previous_stop = spans[index - 1]
        if previous_stop > start:
            raise ValueError("Duplicate committed shot IDs")
        start = previous_start
        left -= 1
    if index < len(spans) and spans[index][0] <= stop:
        next_start, next_stop = spans[index]
        if next_start < stop:
            raise ValueError("Duplicate committed shot IDs")
        stop = next_stop
        right += 1
    spans[left:right] = [(start, stop)]


def work_distribution(hist, unit):
    """Exact integer histogram with linear sample-quantile interpolation."""
    if not hist:
        return None
    values = sorted(hist)
    ends = np.cumsum([hist[value] for value in values])
    shots = int(ends[-1])

    def quantile(fraction):
        rank = (shots - 1) * fraction
        a = values[np.searchsorted(ends, math.floor(rank), side="right")]
        b = values[np.searchsorted(ends, math.ceil(rank), side="right")]
        return a + (rank % 1) * (b - a)

    return {
        "unit": unit,
        "count": shots,
        "min": values[0],
        "max": values[-1],
        "mean": sum(value * count for value, count in hist.items()) / shots,
        "median": quantile(0.5),
        "p95": quantile(0.95),
        "p99": quantile(0.99),
        "p99_9": quantile(0.999),
    }


class CaseTally:
    def __init__(self, snapshot):
        self.snapshot = snapshot
        self.record = snapshot.state.record
        descriptor = self.record["descriptor"]
        self.roles = dict(descriptor.get("metadata_roles", ()))
        self.fields = {field["name"]: field for field in descriptor["metadata_schema"]["fields"]}
        self.units = dict(descriptor.get("iteration_units", ()))
        self.histograms = {name: Counter() for name in self.units}
        self.counts = {"M": 0, "N": 0, "C": None, "W": None, "U": None, "F": None}
        if "syndrome_consistent" in self.roles:
            self.counts.update(C=0, W=0, U=0, F=0)
        has_native = "native_converged" in self.roles
        self.native_nonconverged = 0 if has_native else None
        self.native_agreement = 0 if has_native and self.counts["U"] is not None else None
        self.spans = []
        self.per_observable = np.zeros(self.record["view"]["num_observables"], dtype=np.int64)
        model_hash = self.record["view"]["matrix_model_hash"]
        if (
            descriptor["correction_weight"]
            != {
                "formula": "prior_log_odds_sum",
                "variable_domain": "dem_matrix_variable",
                "probability_source": "dem_matrix_original_priors",
                "log_base": "e",
                "model_hash": model_hash,
            }
            or hashlib.sha256(snapshot.read_case_artifact("weight.json")).hexdigest() != model_hash
        ):
            raise ValueError("Case does not use verified original-prior matrix scoring")

    def ingest(self, batch):
        snap = self.snapshot
        if (
            batch.sample_set_id != snap.row["sample_set_id"]
            or batch.progress_generation != snap.progress_generation
            or not np.array_equal(batch.shot_id, np.arange(batch.shot_start, batch.shot_stop))
        ):
            raise ValueError("Committed batch differs from its declared sample or shot range")
        add_span(self.spans, batch.shot_start, batch.shot_stop)
        bit_mismatch = batch.actual_obs_value ^ batch.decoder.estimated_obs_value
        mismatch = bit_mismatch.any(axis=1)
        self.per_observable += bit_mismatch.sum(axis=0)
        self.counts["N"] += batch.count
        self.counts["M"] += int(mismatch.sum())
        weights = batch.decoder.correction_weight
        if not np.isfinite(weights).all() or np.any(weights < 0):
            raise ValueError("Invalid original-prior correction cost")
        metadata = batch.decoder.metadata
        if metadata.keys() != self.fields.keys():
            raise ValueError("Committed metadata fields differ from the decoder descriptor")
        for name, column in metadata.items():
            field = self.fields[name]
            if (
                column.shape != (batch.count, *field["trailing_shape"])
                or column.dtype != field["dtype"]
            ):
                raise ValueError(f"Invalid shape or dtype for {name}")
            if name in self.histograms:
                if name not in WORK_CAPS or column.min() < 0 or column.max() > WORK_CAPS[name]:
                    raise ValueError(f"Counter {name} outside its validated native budget")
                values, counts = np.unique(column, return_counts=True)
                self.histograms[name].update(
                    dict(zip(map(int, values), map(int, counts), strict=True))
                )
        flags = mismatch.astype(np.uint8)
        consistent = metadata.get(self.roles.get("syndrome_consistent"))
        if consistent is not None:
            self.counts["C"] += int(np.count_nonzero(consistent & ~mismatch))
            self.counts["W"] += int(np.count_nonzero(consistent & mismatch))
            self.counts["U"] += int(np.count_nonzero(~consistent))
            union = mismatch | ~consistent
            self.counts["F"] += int(np.count_nonzero(union))
            flags |= union.astype(np.uint8) << 1
        native = metadata.get(self.roles.get("native_converged"))
        if native is not None:
            self.native_nonconverged += int(np.count_nonzero(~native))
            if consistent is not None:
                self.native_agreement += int(np.count_nonzero(native == consistent))
        return flags

    def result(self):
        row = self.snapshot.row
        n, m, c, w, u, f = (self.counts[key] for key in ("N", "M", "C", "W", "U", "F"))
        coverage = [(0, n)] if n else []
        if (
            coverage != self.spans
            or n != row["shots"]
            or m != row["errors"]
            or self.per_observable.tolist() != row["per_observable_errors"]
        ):
            raise ValueError("Independent tally disagrees with the committed prefix")
        if u is not None and (n != c + w + u or f != w + u or m < w or m > f):
            raise ValueError("Inconsistent endpoint category counts")
        if (
            u != row.get("syndrome_inconsistent_count")
            or f != row.get("logical_or_syndrome_inconsistent_count")
            or self.native_nonconverged != row.get("native_nonconverged_count")
        ):
            raise ValueError("Independent tally disagrees with native role counts")
        return {
            "native": row,
            **self.counts,
            "endpoint_intervals": {
                key: exact_rate(self.counts[key], n) for key in ("M", "C", "W", "U", "F")
            },
            "native_nonconverged": self.native_nonconverged,
            "native_consistency_agreement": self.native_agreement,
            "metadata_roles": self.roles,
            "work": {
                name: work_distribution(hist, self.units[name])
                for name, hist in self.histograms.items()
            }
            or None,
            "single_shot_latency_seconds": None,
            "matrix_model_hash": self.record["view"]["matrix_model_hash"],
            "implementation": self.record["implementation"],
        }


def pair_batches(files, counts, prefix, stride):
    """Join compact truth/flag records by global shot ID in fixed-size blocks."""
    pairs = list(combinations(files, 2))
    metrics = [("M", 1), ("F", 2)]
    discordance = {pair: {name: [0, 0] for name, _ in metrics} for pair in pairs}
    for handle in files.values():
        handle.seek(0)
    for start in range(0, prefix, ROWS):
        size = min(ROWS, prefix - start)
        arrays = {
            name: np.frombuffer(file.read(size * stride), dtype=np.uint8).reshape(size, stride)
            for name, file in files.items()
        }
        truth = next(iter(arrays.values()))[:, :-1]
        if any(not np.array_equal(truth, data[:, :-1]) for data in arrays.values()):
            raise ValueError(f"Paired observable truth differs at or after shot {start}")
        for left, right in pairs:
            for name, bit in metrics:
                a = (arrays[left][:, -1] & bit) != 0
                b = (arrays[right][:, -1] & bit) != 0
                discordance[left, right][name][0] += int(np.count_nonzero(a & ~b))
                discordance[left, right][name][1] += int(np.count_nonzero(b & ~a))
    return [
        {
            "left": left,
            "right": right,
            "shots": prefix,
            **{
                name: paired_rate(*discordance[left, right][name], prefix)
                if prefix and counts[left][name] is not None and counts[right][name] is not None
                else None
                for name, _ in metrics
            },
        }
        for left, right in pairs
    ]


def scan_point(dataset, store, expected, scratch):
    case_ids = {case["record"]["decoder_case_id"]: case["record"] for case in expected["cases"]}
    plan_order = [case["record"]["decoder_case_id"] for case in expected["cases"]]
    snapshots = {
        case.row["decoder_case_id"]: case
        for case in dataset.iter_cases(point_store_id=store)
        if case.row["decoder_case_id"] in case_ids
    }
    cases = {
        case_id: CaseTally(snapshots[case_id]) for case_id in plan_order if case_id in snapshots
    }
    if not cases:
        return [], []
    for case_id, tally in cases.items():
        actual = tally.record
        locked = case_ids[case_id]
        if tally.snapshot.row["sample_set_id"] != expected["sample_set_id"] or any(
            actual[key] != locked[key] for key in ("view", "implementation", "descriptor")
        ):
            raise ValueError(f"Committed sample/case receipts differ for {store}/{case_id}")
    if len({tally.record["view"]["matrix_model_hash"] for tally in cases.values()}) != 1:
        raise ValueError(f"Point {store} lacks one shared matrix model")
    prefix = min(snapshot.row["shots"] for snapshot in snapshots.values()) if len(cases) == 4 else 0
    stride = (expected["sampling"]["num_observables"] + 7) // 8 + 1
    if prefix * stride * len(cases) > shutil.disk_usage(scratch).free:
        raise ValueError("Insufficient temporary disk for this point's paired analysis")
    with ExitStack() as stack:
        files = (
            {key: stack.enter_context(TemporaryFile(dir=scratch)) for key in cases}
            if prefix
            else {}
        )
        with closing(dataset.iter_batches(rows_per_batch=ROWS, point_store_id=store)) as batches:
            for batch in batches:
                key = batch.decoder_case_id
                if key not in cases:
                    continue
                flags = cases[key].ingest(batch)
                size = min(batch.shot_stop, prefix) - batch.shot_start
                if size > 0:
                    packed = np.packbits(batch.actual_obs_value[:size], axis=1, bitorder="little")
                    rows = np.column_stack((packed, flags[:size]))
                    files[key].seek(batch.shot_start * stride)
                    files[key].write(rows.tobytes())
        results = [tally.result() for tally in cases.values()]
        counts = {key: tally.counts for key, tally in cases.items()}
        pairs = pair_batches(files, counts, prefix, stride)
    names = {key: tally.snapshot.row["decoder"] for key, tally in cases.items()}
    return results, [
        {
            "point_store_id": store,
            "sample_set_id": expected["sample_set_id"],
            "left_decoder": names[row["left"]],
            "right_decoder": names[row["right"]],
            **row,
        }
        for row in pairs
    ]


def roll_up(manifest, rows):
    by_case = {}
    for row in rows:
        native = row["native"]
        key = (native["dataset"], native["p"], native["decoder"], native["memory_basis"])
        if key in by_case:
            raise ValueError(
                f"More than one committed seed or implementation at {key}; choose specific locks"
            )
        by_case[key] = row
    curves = []
    for point in manifest["points"]:
        for decoder in CASE_ORDER:
            key = (point["dataset"], float(point["p"]), decoder)
            a, b = (by_case.get((*key, basis), {}) for basis in ("X", "Z"))
            rounds = point["rounds"]
            curves.append(
                {
                    "code": point["code"],
                    "p": point["p"],
                    "decoder": decoder,
                    "rounds": rounds,
                    "shots_x": a.get("N", 0),
                    "shots_z": b.get("N", 0),
                    "mismatch_x": a.get("M"),
                    "mismatch_z": b.get("M"),
                    "failure_x": a.get("F"),
                    "failure_z": b.get("F"),
                    "complete_x": a.get("native", {}).get("complete", False),
                    "complete_z": b.get("native", {}).get("complete", False),
                    "paper_ler": summed_rate(
                        a.get("M"), a.get("N", 0), b.get("M"), b.get("N", 0), rounds
                    ),
                    "failure_union_per_cycle": summed_rate(
                        a.get("F"), a.get("N", 0), b.get("F"), b.get("N", 0), rounds
                    ),
                }
            )
    return curves


def references(checkout):
    revision = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != PUBLICATION_PIN:
        raise ValueError("Published reference curves require the pinned author checkout")
    labels = {"priortilt": "PriorTilt_3phase", "relay": "RelayBP", "beamsearch": "BeamSearch32"}
    records = []
    for code in ("bb144", "bb70", "gb102"):
        for name, label in labels.items():
            relative = f"simulation_results/paper_data/{code.upper()}_{label}.csv"
            # Read the pinned published CSV even if a working copy has local edits.
            content = subprocess.check_output(
                ["git", "-C", str(checkout), "show", f"{revision}:{relative}"], text=True
            )
            bases = {}
            for row in csv.DictReader(content.splitlines()):
                meta = json.loads(row["json_metadata"])
                if meta["code"] != code.upper() or int(row["discards"]) != 0:
                    raise ValueError(f"Unexpected reference metadata in {relative}")
                key = (meta["p_CNOT"], meta["syndrome_rounds"])
                counts = bases.setdefault(key, {})
                if meta["x_or_z"] in counts:
                    raise ValueError(f"Ambiguous published basis in {relative}")
                counts[meta["x_or_z"]] = (int(row["errors"]), int(row["shots"]))
            for (p, rounds), counts in sorted(bases.items()):
                records.append(
                    {
                        "code": code,
                        "decoder": name,
                        "p": p,
                        "rounds": rounds,
                        "published_csv": relative,
                        "counts": counts,
                        "paper_ler": summed_rate(*counts["x"], *counts["z"], rounds),
                    }
                )
    return records


def plot(summary, metric, pdf):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import rsmf
    from matplotlib import ticker
    from matplotlib.lines import Line2D

    style = rsmf.setup(r"\documentclass[twocolumn,10pt]{revtex4-2}")
    fig = style.figure(wide=True, aspect_ratio=0.37)
    axes = fig.subplots(1, 3, sharey=True)
    colors = dict(zip(CASE_ORDER, ("#175786", "#af4e20", "#4a7658", "#75408c"), strict=True))
    markers = dict(zip(CASE_ORDER, ("o", "s", "D", "^"), strict=True))
    reference = summary["reference"] if metric == "paper_ler" else []
    for ax, code in zip(axes, ("bb144", "bb70", "gb102"), strict=True):
        rows = [row for row in summary["curves"] if row["code"] == code]
        for index, name in enumerate(CASE_ORDER):
            kwargs = {
                "color": colors[name],
                "marker": markers[name],
                "markersize": 4,
                "linewidth": 0.9,
            }
            series = [(float(row["p"]), row[metric]) for row in rows if row["decoder"] == name]
            ax.plot(
                [p for p, _ in series], [rate["estimate"] or np.nan for _, rate in series], **kwargs
            )
            published = [row for row in reference if row["code"] == code and row["decoder"] == name]
            if published:
                ax.plot(
                    [row["p"] for row in published],
                    [row[metric]["estimate"] or np.nan for row in published],
                    linewidth=0.75,
                    linestyle="--",
                    color=colors[name],
                )
            for p, rate in series:
                value, low, high = (rate[key] for key in ("estimate", "low", "high"))
                if value == 0:
                    # Separate overlapping upper-limit markers without changing the plotted p grid.
                    ax.errorbar(
                        p * math.exp((index - 1.5) * 0.033),
                        high,
                        yerr=0.46 * high,
                        uplims=True,
                        fmt="none",
                        capsize=2,
                        linewidth=0.85,
                        color=colors[name],
                    )
                elif value is not None:
                    ax.errorbar(
                        p,
                        value,
                        yerr=[[value - low], [high - value]],
                        fmt="none",
                        capsize=2,
                        linewidth=0.8,
                        color=colors[name],
                    )
        grid = sorted({float(row["p"]) for row in rows})
        ax.set_title(code.upper())
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.xaxis.set_major_locator(ticker.FixedLocator(grid))
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda p, _: f"{100 * p:g}"))
        ax.xaxis.set_minor_formatter(ticker.NullFormatter())
        ax.yaxis.set_minor_formatter(ticker.NullFormatter())
        ax.set_xlim(grid[0] * 0.85, grid[-1] * 1.15)
        ax.grid(axis="y", which="major", alpha=0.25)
        ax.set_xlabel(r"CNOT error rate $p$ (\%)")
    axes[0].set_ylabel(
        "Paper LER per cycle" if metric == "paper_ler" else "Failure union per cycle"
    )
    handles = [
        Line2D([], [], color=colors[name], marker=markers[name], markersize=4, label=label)
        for name, label in CASE_ORDER.items()
    ]
    if reference:
        handles.append(Line2D([], [], linestyle="--", color="0.3", label="Published reference"))
    paired_sizes = [
        row[key]
        for row in summary["curves"]
        if row[metric]["estimate"] is not None
        for key in ("shots_x", "shots_z")
    ]
    low, high = min(paired_sizes), max(paired_sizes)
    size = f"{low:,}" if low == high else f"{low:,}--{high:,}"
    label = summary.get("label")
    caption = f"{label} ({size} shots per basis)" if label else f"{size} shots per basis"
    fig.suptitle(caption, y=0.985)
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
        ncol=len(handles),
        frameon=False,
    )
    fig.subplots_adjust(left=0.12, right=0.985, bottom=0.20, top=0.72, wspace=0.115)
    fig.savefig(pdf, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    subprocess.run(
        ["pdftocairo", "-png", "-singlefile", "-r", "180", str(pdf), str(pdf.with_suffix(""))],
        check=True,
    )


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_execution_receipts(dataset, locks):
    """Retain the platform's recorded execution units and observations verbatim."""
    receipts = []
    for path in sorted((dataset.path / "executions").glob("*/execution.json")):
        receipt = json.loads(path.read_bytes())
        if receipt["campaign_lock_sha256"] in locks:
            receipts.append(
                {
                    key: receipt[key]
                    for key in (
                        "execution_id",
                        "campaign_lock_sha256",
                        "host",
                        "platform",
                        "scheduler_job_id",
                        "allocation",
                        "requested_execution",
                        "outcomes",
                        "interrupted",
                    )
                }
            )
    return receipts


def read_runtime_observations(dataset, rows):
    """Read native resource receipts for the same public-reader snapshot."""
    witnesses = {row["native"]["point_store_id"]: row["native"]["progress_sha256"] for row in rows}
    observations = {}
    for path in (dataset.path / "points").glob("*/progress.json"):
        progress = json.loads(path.read_bytes())
        point = progress["run_id"]
        if point in witnesses:
            if progress["progress_sha256"] != witnesses[point]:
                raise ValueError(
                    f"Point {point} changed between analysis and reading the native runtime receipt"
                )
            runtime = progress.get("runtime")
            if runtime is None:
                observations[point] = None
            else:
                record = runtime["observations"]
                n = record["durable_decoder_rows"]
                observations[point] = {
                    "execution_id": runtime["execution_id"],
                    "last_attempt_execution_cpus": runtime["plan"]["cpus"],
                    "last_attempt_worker_processes": runtime["plan"]["workers"],
                    "last_attempt_configured_in_flight_tasks": runtime["plan"][
                        "max_in_flight_tasks"
                    ],
                    "observations": record,
                    "committed_rows_per_observed_second": n / record["wall_seconds"]
                    if record["wall_seconds"]
                    else None,
                    "parquet_bytes_per_row": record["durable_parquet_bytes"] / n if n else None,
                }
    if observations.keys() != witnesses.keys():
        raise ValueError("Native resource receipts no longer match the selected point inventory")
    return observations


def project_resources(rows, runtime, per_basis):
    """Scale each fresh complete point at its measured worker geometry."""
    complete_shots = {}
    for row in rows:
        if row["native"]["complete"]:
            complete_shots.setdefault(row["native"]["point_store_id"], []).append(row["N"])
    projected = []
    for point, receipt in runtime.items():
        counts = complete_shots.get(point, ())
        if receipt is None or len(counts) != 4 or len(set(counts)) != 1:
            continue
        observed = receipt["observations"]
        n = observed["durable_decoder_rows"]
        if observed["attempts"] != 1 or n == 0 or n != sum(counts):
            continue
        factor = 4 * per_basis / n
        projected.append(
            {
                "point_store_id": point,
                "observed_rows": n,
                "cpu_hours": factor
                * observed["process_cpu_seconds_including_reaped_children"]
                / 3600,
                "allocated_cpu_hours": factor
                * observed["wall_seconds"]
                * receipt["last_attempt_execution_cpus"]
                / 3600,
                "wall_hours_at_measured_geometry": factor * observed["wall_seconds"] / 3600,
                "parquet_bytes": round(factor * observed["durable_parquet_bytes"]),
            }
        )
    return {
        "method": "Fresh-point end-to-end pilot extrapolation at the recorded geometry and compression",
        "target_shots_per_basis": per_basis,
        "projected_physical_points": len(projected),
        "points": projected,
        "totals_for_projected_points": {
            metric: sum(point[metric] for point in projected)
            for metric in (
                "cpu_hours",
                "allocated_cpu_hours",
                "wall_hours_at_measured_geometry",
                "parquet_bytes",
            )
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", action="append", default=[], metavar="CODE=PATH")
    parser.add_argument("--lock", type=Path, action="append", default=[])
    parser.add_argument("--lock-root", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, default=Path(gettempdir()))
    parser.add_argument("--reference", type=Path, help="Optional pinned PriorTilt author checkout")
    parser.add_argument("--from-summary", type=Path, help="Read counts from a previous report")
    parser.add_argument("--label", help="Figure context, e.g. 'Local validation pilot'")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--failure-plot", action="store_true")
    args = parser.parse_args()
    if args.from_summary:
        if (
            args.dataset
            or args.lock
            or args.lock_root
            or args.reference
            or args.label
            or not (args.plot or args.failure_plot)
        ):
            parser.error("replot with --from-summary, --output and at least one plot flag")
        summary = json.loads(args.from_summary.read_bytes())
    else:
        if any("=" not in item for item in args.dataset):
            parser.error("dataset arguments require CODE=PATH")
        locations = dict(item.split("=", 1) for item in args.dataset)
        paths = {path.resolve() for path in args.lock}
        for root in args.lock_root:
            paths.update(root.resolve().rglob("benchmark.lock.json"))
        if (
            not locations
            or len(locations) != len(args.dataset)
            or not paths
            or locations.keys() - {"bb144", "bb70", "gb102"}
            or not all(locations.values())
        ):
            parser.error(
                "supply unique --dataset CODE=PATH and the selected --lock(s) or --lock-root(s)"
            )
        datasets = {
            f"priortilt_paper_{code}": open_dataset(path) for code, path in locations.items()
        }
        for name, dataset in datasets.items():
            if args.output.resolve().is_relative_to(dataset.path.resolve()):
                parser.error("put analysis output outside the durable dataset")
            if json.loads((dataset.path / "dataset.json").read_bytes())["name"] != name:
                parser.error(f"expected collection {name} at {dataset.path}")
        plans = [load_campaign_lock(path) for path in sorted(paths)]
        if set(datasets) - {plan.name for plan in plans}:
            parser.error("each requested dataset needs at least one matching prepared lock")
        rows, pairs, executions, runtime = [], [], [], {}
        for name, dataset in datasets.items():
            matching = [plan for plan in plans if plan.name == name]
            points = {}
            for plan in matching:
                for point in plan.points:
                    key = point["point_store_id"]
                    if key in points and points[key]["cases"] != point["cases"]:
                        raise ValueError(f"Ambiguous case locks for {key}")
                    points[key] = point
            code_rows = []
            for key, point in points.items():
                tallies, comparisons = scan_point(dataset, key, point, args.scratch)
                code_rows.extend(tallies)
                pairs.extend(comparisons)
            rows.extend(code_rows)
            runtime.update(read_runtime_observations(dataset, code_rows))
            executions.extend(read_execution_receipts(dataset, {plan.sha256 for plan in matching}))
        if not rows:
            parser.error("no committed cases match the selected locks and datasets")
        manifest = json.loads((BENCHMARK / "experiment_manifest.json").read_bytes())
        summary = {
            "schema_version": 1,
            "label": args.label,
            "lock_sha256": sorted({plan.sha256 for plan in plans}),
            "datasets": {
                name: {"id": d.dataset_id, "path": str(d.path)} for name, d in datasets.items()
            },
            "case_rows": rows,
            "paired": pairs,
            "curves": roll_up(manifest, rows),
            "executions": executions,
            "runtime_observations": runtime,
            "pilot_resource_projection": project_resources(rows, runtime, manifest["max_shots"]),
            "reference": references(args.reference) if args.reference else [],
            "interval": "exact Clopper-Pearson 95%; Bonferroni 97.5% components for sums and differences",
        }
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n"
        )
        write_csv(
            args.output / "case_counts.csv",
            [
                {
                    **{
                        key: row["native"][key]
                        for key in (
                            "dataset",
                            "p",
                            "rounds",
                            "memory_basis",
                            "decoder",
                            "physical_point_id",
                            "point_store_id",
                            "sample_set_id",
                            "decoder_case_id",
                            "complete",
                            "max_shots",
                        )
                    },
                    **{
                        key: row[key]
                        for key in ("N", "M", "U", "W", "C", "F", "native_nonconverged")
                    },
                }
                for row in rows
            ],
        )
        write_csv(
            args.output / "curves.csv",
            [
                {
                    **{key: value for key, value in row.items() if not isinstance(value, dict)},
                    **{
                        f"{metric}_{stat}": value
                        for metric in ("paper_ler", "failure_union_per_cycle")
                        for stat, value in row[metric].items()
                    },
                }
                for row in summary["curves"]
            ],
        )
        write_csv(
            args.output / "paired.csv",
            [
                {
                    **{key: value for key, value in row.items() if key not in ("M", "F")},
                    **{
                        f"{metric}_{key}": (row[metric] or {}).get(key)
                        for metric in ("M", "F")
                        for key in (
                            "left_only",
                            "right_only",
                            "risk_difference",
                            "low",
                            "high",
                            "mcnemar_exact_p",
                        )
                    },
                }
                for row in pairs
            ],
        )
        write_csv(
            args.output / "work.csv",
            [
                {
                    "decoder_case_id": row["native"]["decoder_case_id"],
                    "counter": name,
                    **{
                        key: (stats or {}).get(key)
                        for key in ("unit", "count", "mean", "median", "p95", "p99", "p99_9")
                    },
                    "single_shot_latency_seconds": row["single_shot_latency_seconds"],
                }
                for row in rows
                for name, stats in (row["work"] or {None: None}).items()
            ],
        )
    for enabled, metric in (
        (args.plot, "paper_ler"),
        (args.failure_plot, "failure_union_per_cycle"),
    ):
        if enabled:
            if not any(row[metric]["estimate"] is not None for row in summary["curves"]):
                parser.error(f"no complete basis pairs with the required data for {metric}")
            args.output.mkdir(parents=True, exist_ok=True)
            plot(summary, metric, args.output / f"{metric}.pdf")


if __name__ == "__main__":
    main()
