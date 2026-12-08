"""Aggregate BB144 accuracy shards and make paired and timing reports."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import NormalDist

import numpy as np
import scipy
from scipy.stats import binomtest

ARMS = ("DENSE-U", "DENSE-B", "PRONE-U", "PRONE-B", "COMP-U", "COMP-B", "Relay-BP-1")
OUTCOMES = ("correct_convergence", "wrong_logical_convergence", "non_convergence")
BUDGETS = (20, 40, 60, 80, 100, 150, 200, 300, 400, 600, 1000, 2000, 3000, 6000, 10000, 18080)
COMPARISONS = (
    ("clipping", "DENSE-B", "DENSE-U"),
    ("clipping", "PRONE-B", "PRONE-U"),
    ("clipping", "COMP-B", "COMP-U"),
    ("selection", "PRONE-U", "DENSE-U"),
    ("selection", "COMP-U", "DENSE-U"),
    ("selection", "PRONE-B", "DENSE-B"),
    ("selection", "COMP-B", "DENSE-B"),
    ("selection", "COMP-B", "PRONE-B"),
    ("relay_baseline", "COMP-B", "Relay-BP-1"),
    ("relay_baseline", "DENSE-U", "Relay-BP-1"),
)
DIAGNOSTIC_RATIOS = {
    "mean_active_set_size": ("active_variables", "legs"),
    "nonzero_memory_fraction": ("nonzero_memory_variables", "possible_active_variables"),
    "empty_leg_fraction": ("empty_legs", "legs"),
    "active_set_jaccard": ("active_overlap", "active_union"),
    "mean_activated_per_boundary": ("activated", "boundaries"),
    "mean_deactivated_per_boundary": ("deactivated", "boundaries"),
    "mean_competitive_checks_per_leg": ("competitive_checks", "legs"),
    "competitive_check_fraction": ("competitive_checks", "possible_competitive_checks"),
    "competition_resolution_fraction": ("checks_resolved", "checks_resolution_denominator"),
    "minimum_candidate_change_fraction": ("candidate_changes", "candidate_comparisons"),
    "hard_decision_change_fraction": ("active_hard_decision_changes", "active_updates"),
    "mean_raw_bias_ratio": ("raw_bias_ratio_sum", "active_updates"),
    "mean_applied_bias_ratio": ("applied_bias_ratio_sum", "active_updates"),
    "cap_hit_fraction": ("cap_hits", "active_updates"),
    "negative_bias_fraction": ("negative_bias", "active_updates"),
    "positive_bias_fraction": ("positive_bias", "active_updates"),
    "zero_effective_prior_fraction": ("zero_effective_prior", "active_updates"),
    "negative_effective_prior_fraction": ("negative_effective_prior", "active_updates"),
    "nonpositive_effective_prior_fraction": ("nonpositive_effective_prior", "active_updates"),
    "mean_competition_gap": ("gap_sum", "gap_observations"),
}


def fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def wilson(events, shots):
    if not shots:
        return None, None
    z = NormalDist().inv_cdf(0.975)
    f = events / shots
    scale = 1 + z * z / shots
    center = (f + z * z / (2 * shots)) / scale
    radius = z * math.sqrt(f * (1 - f) / shots + z * z / (4 * shots**2)) / scale
    return 0.0 if events == 0 else center - radius, 1.0 if events == shots else center + radius


def rate_fields(name, events, shots):
    low, high = wilson(events, shots)
    return {
        f"{name}_rate": fraction(events, shots),
        f"{name}_ci_low": low,
        f"{name}_ci_high": high,
    }


def histogram_percentile(histogram, percentile):
    """Compute NumPy's linear sample percentile from integer iteration counts."""
    cumulative = np.cumsum(histogram)
    total = int(cumulative[-1])
    if not total:
        return None
    position = (total - 1) * percentile / 100
    lower = int(position)
    low = int(np.searchsorted(cumulative, lower, side="right"))
    high = int(np.searchsorted(cumulative, math.ceil(position), side="right"))
    return low + (position - lower) * (high - low)


def holm(pvalues):
    adjusted = [0.0] * len(pvalues)
    previous = 0.0
    for rank, index in enumerate(sorted(range(len(pvalues)), key=pvalues.__getitem__)):
        previous = min(1.0, max(previous, (len(pvalues) - rank) * pvalues[index]))
        adjusted[index] = previous
    return adjusted


class Diagnostics:
    """Pool count totals and fixed-bin histograms by decoder and shot outcome."""

    def __init__(self, edges):
        self.edges = dict(edges)
        self.totals = defaultdict(Counter)
        self.histograms = defaultdict(dict)

    def add(self, rows, ids, outcomes):
        order = np.argsort(ids)
        ids = ids[order]
        outcomes = outcomes[order]
        seen = set()
        for row in rows:
            row = {**row.get("diagnostics", {}), **row}
            shot, arm, category = row["shot_id"], row["decoder"], row["outcome"]
            if type(shot) is not int or arm not in ARMS[:-1] or (shot, arm) in seen:
                raise ValueError("Invalid or duplicate diagnostic shot and decoder")
            seen.add((shot, arm))
            position = int(np.searchsorted(ids, shot))
            if position >= len(ids) or ids[position] != shot:
                raise ValueError("Diagnostic shot ID is outside its chunk")
            if type(category) is not int or category != outcomes[position, ARMS.index(arm)]:
                raise ValueError("Diagnostic outcome disagrees with its shot row")

            for name, value in row.items():
                if name.endswith("_edges"):
                    edges = self.edges.setdefault(name.removesuffix("_edges"), value)
                    if edges != value:
                        raise ValueError(f"Inconsistent diagnostic bins for {name}")
            for stratum in ("all", OUTCOMES[category]):
                key = (arm, stratum)
                self.totals[key]["sampled_shots"] += 1
                for name, value in row.items():
                    if name in {"shot_id", "decoder", "outcome", "diagnostics"}:
                        continue
                    if name.endswith("_hist"):
                        counts = np.asarray(value, dtype=np.int64)
                        total = self.histograms[key].setdefault(name, np.zeros_like(counts))
                        if total.shape != counts.shape or counts.ndim != 1 or (counts < 0).any():
                            raise ValueError(f"Invalid diagnostic histogram {name}")
                        total += counts
                    elif type(value) in (int, float):
                        if math.isfinite(value):
                            self.totals[key][name] += value
                        else:
                            self.totals[key][f"{name}_nonfinite_records"] += 1

    def report(self):
        summary = []
        distributions = []
        for (arm, stratum), totals in sorted(self.totals.items()):
            labels = {"decoder": arm, "outcome": stratum}
            row = {**labels, **totals}
            if "negative_effective_prior" in totals and "zero_effective_prior" in totals:
                totals["nonpositive_effective_prior"] = (
                    totals["negative_effective_prior"] + totals["zero_effective_prior"]
                )
                row["nonpositive_effective_prior"] = totals["nonpositive_effective_prior"]
            for name, (num, den) in DIAGNOSTIC_RATIOS.items():
                if num in totals and den in totals:
                    row[name] = fraction(totals[num], totals[den])
            for name, counts in sorted(self.histograms[arm, stratum].items()):
                edges = self.edges.get(name, list(range(counts.size)))
                if len(edges) != counts.size:
                    raise ValueError(f"Expected one upper bound per histogram bin for {name}")
                cumulative = counts.cumsum()
                total = int(cumulative[-1]) if counts.size else 0
                if total:
                    for pct, q in (("p50", 0.5), ("p90", 0.9), ("p99", 0.99)):
                        index = int(np.searchsorted(cumulative, math.ceil(total * q)))
                        bound = edges[index] if edges[index] is not None else "overflow"
                        row[f"{name}_{pct}_upper_bound"] = bound
                for bin_index, (upper_bound, count) in enumerate(zip(edges, counts)):
                    distributions.append({
                        **labels, "histogram": name, "bin_index": bin_index,
                        "upper_bound": upper_bound, "count": int(count),
                    })
            summary.append(row)
        return summary, distributions


def check_chunk(ids, iterations, outcome, shots, path):
    shape = (ids.size, len(ARMS))
    if ids.ndim != 1 or ids.dtype.kind not in "ui" or ids.size == 0:
        raise ValueError(f"{path}: expected non-empty integer shot IDs")
    if (ids < 0).any() or (ids >= shots).any():
        raise ValueError(f"{path}: shot ID outside cohort")
    if iterations.shape != shape or iterations.dtype.kind not in "ui":
        raise ValueError(f"{path}: invalid iterations array")
    if outcome.shape != shape or outcome.dtype.kind not in "ui":
        raise ValueError(f"{path}: invalid outcomes array")
    if (iterations < 0).any() or (iterations > BUDGETS[-1]).any():
        raise ValueError(f"{path}: iteration count outside experiment budget")
    if (outcome < 0).any() or (outcome > 2).any():
        raise ValueError(f"{path}: unknown or missing outcome category")

    ordered = np.sort(ids.astype(np.int64, copy=False))
    breaks = np.diff(ordered)
    if (breaks == 0).any():
        raise ValueError(f"{path}: duplicate shot ID within a result chunk")
    boundary = np.flatnonzero(breaks != 1)
    return [(int(left), int(right)) for left, right in zip(
        ordered[np.r_[0, boundary + 1]], ordered[np.r_[boundary, ordered.size - 1]] + 1
    )]


def load_timing(run, shots):
    path = run / "timing.npz"
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        timing = dict(data)
    ids, iterations, times = (timing[name] for name in ("shot_id", "iterations", "cpu_ns"))
    if ids.ndim != 1 or ids.dtype.kind not in "ui" or not ids.size:
        raise ValueError("Timing requires at least one integer shot ID")
    if (ids < 0).any() or (ids >= shots).any() or np.unique(ids).size != ids.size:
        raise ValueError("Timing contains a shot ID outside the cohort or duplicate IDs")
    if iterations.shape != times.shape or times.shape != (ids.size, len(ARMS)):
        raise ValueError("Timing requires matched shots and one column per decoder")
    if not np.isfinite(times).all() or (times < 0).any():
        raise ValueError("Uninstrumented timing fields must be finite and nonnegative")
    return timing


def timing_rows(timing):
    if timing is None:
        return []
    times = timing["cpu_ns"]
    iterations = timing["iterations"]
    rows = []
    for arm_index, arm in enumerate(ARMS):
        values = times[:, arm_index]
        work = int(iterations[:, arm_index].sum())
        row = {
            "decoder": arm, "timed_shots": len(values), "executed_iterations": work,
            "mean_cpu_ns_per_shot": values.mean(),
            "median_cpu_ns_per_shot": np.median(values),
            "p99_cpu_ns_per_shot": np.percentile(values, 99),
            "p99p9_cpu_ns_per_shot": np.percentile(values, 99.9),
            "mean_cpu_ns_per_executed_iteration": fraction(values.sum(), work),
        }
        for key in ("selection_cpu_ns", "variable_update_cpu_ns"):
            if key not in timing:
                continue
            if timing[key].shape != times.shape:
                raise ValueError(f"Timing has invalid array shape for {key}")
            measured = np.isfinite(timing[key][:, arm_index])
            sample = timing[key][measured, arm_index]
            measured_iterations = iterations[measured, arm_index].astype(np.int64)
            row[f"{key}_shots"] = sample.size
            row[f"mean_{key}_per_instrumented_shot"] = fraction(sample.sum(), sample.size)
            if key == "selection_cpu_ns":
                legs = int(((np.maximum(measured_iterations - 60, 0) + 19) // 20).sum())
                row["selection_measured_legs"] = legs
                row["mean_selection_cpu_ns_per_measured_leg"] = fraction(sample.sum(), legs)
            else:
                work = int(measured_iterations.sum())
                row["variable_update_measured_iterations"] = work
                row["mean_variable_update_cpu_ns_per_measured_iteration"] = fraction(
                    sample.sum(), work
                )
        if "workspace_bytes" in timing:
            workspace = timing["workspace_bytes"]
            if workspace.shape != (len(ARMS),):
                raise ValueError("Expected one workspace byte count per decoder")
            if np.isfinite(workspace[arm_index]):
                row["workspace_bytes"] = int(workspace[arm_index])
        rows.append(row)
    return rows


def summary_rows(histograms, shots, rate):
    rows = []
    count = histograms.sum(axis=2)
    times = np.arange(BUDGETS[-1] + 1, dtype=np.int64)
    for i, arm in enumerate(ARMS):
        correct, wrong, unconv = map(int, count[i])
        converged = correct + wrong
        iteration_hist = histograms[i].sum(axis=0)
        early_wrong = int(histograms[i, 1, :61].sum())
        rows.append({
            "decoder": arm, "physical_error_rate": rate, "shots": shots,
            "correct_convergence_count": correct,
            "wrong_logical_convergence_count": wrong,
            "non_convergence_count": unconv,
            "total_failure_count": wrong + unconv,
            "converged_count": converged,
            **rate_fields("wrong_logical_convergence", wrong, shots),
            **rate_fields("non_convergence", unconv, shots),
            **rate_fields("total_failure", wrong + unconv, shots),
            **rate_fields("conditional_wrong", wrong, converged),
            **rate_fields("convergence", converged, shots),
            "mean_iterations": fraction(int(iteration_hist @ times), shots),
            "median_iterations": histogram_percentile(iteration_hist, 50),
            "p90_iterations": histogram_percentile(iteration_hist, 90),
            "p99_iterations": histogram_percentile(iteration_hist, 99),
            "p99p9_iterations": histogram_percentile(iteration_hist, 99.9),
            "mean_correct_iterations": fraction(int(histograms[i, 0] @ times), correct),
            "wrong_at_or_before_60_count": early_wrong,
            "wrong_at_or_before_60_fraction": fraction(early_wrong, wrong),
        })
    return rows


def budget_rows(histograms, shots, rate):
    cumulative = np.cumsum(histograms, axis=2)
    rows = []
    for i, arm in enumerate(ARMS):
        for budget in BUDGETS:
            correct = int(cumulative[i, 0, budget])
            wrong = int(cumulative[i, 1, budget])
            remaining = shots - correct - wrong
            rows.append({
                "decoder": arm, "physical_error_rate": rate, "shots": shots,
                "iteration_budget": budget,
                "unresolved_count": remaining,
                "wrong_logical_convergence_count": wrong,
                "total_failure_count": wrong + remaining,
                **rate_fields("unresolved", remaining, shots),
                **rate_fields("wrong_logical_convergence", wrong, shots),
                **rate_fields("total_failure", wrong + remaining, shots),
            })
    return rows


def paired_rows(matrices, shots, rate):
    transitions = []
    tests = []
    groups = defaultdict(list)
    for (family, candidate, reference), matrix in zip(COMPARISONS, matrices):
        common = {
            "family": family, "candidate": candidate, "reference": reference,
            "physical_error_rate": rate, "shots": shots,
        }
        for i, reference_outcome in enumerate(OUTCOMES):
            for j, candidate_outcome in enumerate(OUTCOMES):
                count = int(matrix[i, j])
                transitions.append({
                    **common, "reference_outcome": reference_outcome,
                    "candidate_outcome": candidate_outcome, "count": count,
                    "share_of_all_shots": fraction(count, shots),
                    "share_of_reference_outcome": fraction(count, int(matrix[i].sum())),
                })

        for metric, event in (
            ("wrong_logical_convergence", np.array([False, True, False])),
            ("total_failure", np.array([False, True, True])),
        ):
            reference_only = int(matrix[np.ix_(event, ~event)].sum())
            candidate_only = int(matrix[np.ix_(~event, event)].sum())
            discordant = reference_only + candidate_only
            reference_events = int(matrix[event, :].sum())
            candidate_events = int(matrix[:, event].sum())
            improvement = reference_events - candidate_events
            pvalue = binomtest(reference_only, discordant).pvalue if discordant else 1.0
            row = {
                **common, "metric": metric,
                "reference_events": reference_events, "candidate_events": candidate_events,
                "reference_only_events": reference_only, "candidate_only_events": candidate_only,
                "absolute_rate_improvement": fraction(improvement, shots),
                "relative_rate_improvement": fraction(improvement, reference_events),
                "mcnemar_exact_p": pvalue,
            }
            tests.append(row)
            groups[family, metric].append(row)
    for group in groups.values():
        adjusted = holm([row["mcnemar_exact_p"] for row in group])
        for row, pvalue in zip(group, adjusted):
            row["holm_adjusted_p"] = pvalue
            row["holm_family_size"] = len(group)
    return transitions, tests


def aggregate(run):
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    shots = manifest["shots"]
    if type(shots) is not int or not 0 < shots <= np.iinfo(np.int64).max // BUDGETS[-1]:
        raise ValueError("manifest.json must specify a valid positive cohort size")
    if "decoders" in manifest and tuple(manifest["decoders"]) != ARMS:
        raise ValueError("Run decoder order disagrees with the report schema")
    rate = manifest.get("physical_error_rate")
    timing = load_timing(run, shots)
    timing_indices = (
        {int(shot): index for index, shot in enumerate(timing["shot_id"])} if timing else {}
    )
    histograms = np.zeros((len(ARMS), len(OUTCOMES), BUDGETS[-1] + 1), dtype=np.int64)
    matrices = np.zeros((len(COMPARISONS), 3, 3), dtype=np.int64)
    diagnostics = Diagnostics(manifest.get("diagnostic_histogram_edges", {}))
    intervals = []
    files = sorted((run / "shards").glob("*/*.npz"))
    for path in files:
        with np.load(path, allow_pickle=False) as chunk:
            ids, iterations, outcome = (chunk[name] for name in ("shot_id", "iterations", "outcome"))
            intervals.extend(check_chunk(ids, iterations, outcome, shots, path))
            if "converged" in chunk and "logical_error" in chunk:
                converged, wrong = chunk["converged"], chunk["logical_error"]
                if (converged.shape != outcome.shape or wrong.shape != outcome.shape
                        or converged.dtype != np.bool_ or wrong.dtype != np.bool_
                        or not np.array_equal(np.where(converged, wrong, 2), outcome)):
                    raise ValueError(f"{path}: convergence or logical error disagrees with outcome")
            if "diagnostics_json" in chunk:
                diagnostics.add(json.loads(chunk["diagnostics_json"].item()), ids, outcome)

        if timing_indices:
            for i in np.flatnonzero(np.isin(ids, tuple(timing_indices))):
                if not np.array_equal(iterations[i], timing["iterations"][timing_indices[ids[i]]]):
                    raise ValueError(f"{path}: timing replay disagrees with production iterations")

        for arm in range(len(ARMS)):
            for category in range(len(OUTCOMES)):
                mask = outcome[:, arm] == category
                histograms[arm, category] += np.bincount(
                    iterations[mask, arm].astype(np.int64), minlength=BUDGETS[-1] + 1
                )
        for n, (_, candidate, reference) in enumerate(COMPARISONS):
            pair = outcome[:, ARMS.index(reference)] * 3 + outcome[:, ARMS.index(candidate)]
            matrices[n] += np.bincount(pair.astype(np.int64), minlength=9).reshape(3, 3)

    end = 0
    for left, right in sorted(intervals):
        if left != end:
            raise ValueError(f"Missing or duplicate shot IDs at coverage boundary {end}: {left}")
        end = right
    if end != shots:
        raise ValueError(f"Incomplete run: expected {shots} shot IDs, validated coverage ends at {end}")

    transitions, tests = paired_rows(matrices, shots, rate)
    diag_summary, diag_distributions = diagnostics.report()
    return {
        "summary.csv": summary_rows(histograms, shots, rate),
        "finite_budget_metrics.csv": budget_rows(histograms, shots, rate),
        "paired_transitions.csv": transitions,
        "paired_mcnemar.csv": tests,
        "mechanism_summary.csv": diag_summary,
        "mechanism_histograms.csv": diag_distributions,
        "timing.csv": timing_rows(timing),
    }, manifest, len(files)


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        if fields:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def plot(report):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import rsmf
    from matplotlib.colors import SymLogNorm

    formatter = rsmf.setup(r"\documentclass[twocolumn,10pt]{revtex4-2}")
    plt.switch_backend("Agg")
    plt.rcParams.update({"text.usetex": False, "pdf.fonttype": 42})

    def read_table(name):
        with (report / name).open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    def save(figure, name):
        figure.savefig(report / f"{name}.pdf", bbox_inches="tight")
        plt.close(figure)

    summary = read_table("summary.csv")
    budgets = read_table("finite_budget_metrics.csv")
    transitions = read_table("paired_transitions.csv")
    colors = ("#0072B2", "#0072B2", "#D55E00", "#D55E00", "#009E73", "#009E73", "#555555")
    markers = ("o", "o", "s", "s", "^", "^", "x")
    labels = ("Dense U", "Dense B", "Prone U", "Prone B", "Comp U", "Comp B", "Relay-BP-1")
    status_metrics = (
        ("wrong_logical_convergence", "Wrong convergence"),
        ("non_convergence", "Non-convergence"),
        ("total_failure", "Total failure"),
    )

    figure = formatter.figure(wide=True, aspect_ratio=0.53)
    figure.set_layout_engine("constrained")
    panels = figure.subplots(1, 3, sharey=True)
    for ax, (metric, title) in zip(panels, status_metrics):
        estimates = np.array([float(row[f"{metric}_rate"]) for row in summary])
        low = np.array([float(row[f"{metric}_ci_low"]) for row in summary])
        high = np.array([float(row[f"{metric}_ci_high"]) for row in summary])
        for index, estimate in enumerate(estimates):
            ax.errorbar(index, estimate, yerr=[[estimate - low[index]], [high[index] - estimate]],
                        marker=markers[index], color=colors[index], capsize=2,
                        markerfacecolor=colors[index] if index % 2 else "white")
        ax.set_title(title)
        ax.set_xticks(range(len(labels)), labels, rotation=60, ha="right")
        ax.grid(axis="y", alpha=0.2)
    panels[0].set_ylabel("Probability")
    panels[0].set_ylim(bottom=0)
    save(figure, "failure_modes")

    figure = formatter.figure(wide=True, aspect_ratio=0.52)
    figure.set_layout_engine("constrained")
    panels = figure.subplots(1, 3, sharey=True)
    for ax, (metric, title) in zip(panels, (
        status_metrics[0], ("unresolved", "Unresolved"), status_metrics[2]
    )):
        for index, arm in enumerate(ARMS):
            rows = [row for row in budgets if row["decoder"] == arm]
            ax.plot(
                [int(row["iteration_budget"]) for row in rows],
                [float(row[f"{metric}_rate"]) for row in rows],
                label=labels[index], color=colors[index],
                linestyle="--" if index % 2 == 0 else "-", marker=markers[index], markersize=2,
            )
        ax.set_title(title)
        ax.set_xscale("log")
        ax.set_xlabel("Iteration budget")
        ax.set_yscale("symlog", linthresh=1 / int(summary[0]["shots"]))
        ax.grid(axis="y", alpha=0.2)
    panels[0].set_ylabel("Probability")
    panels[0].set_ylim(bottom=0)
    handles, legend_labels = panels[-1].get_legend_handles_labels()
    figure.legend(handles, legend_labels, loc="outside lower center", ncols=4, frameon=False)
    save(figure, "finite_budget")

    figure = formatter.figure(wide=True, aspect_ratio=1.4)
    figure.set_layout_engine("constrained")
    panels = figure.subplots(5, 2)
    categories = ("Correct", "Wrong", "Unconv.")
    normalizer = SymLogNorm(linthresh=1, vmin=0, vmax=max(1, int(summary[0]["shots"])))
    for ax, (_, candidate, reference) in zip(panels.flat, COMPARISONS):
        matrix = np.array([
            int(row["count"]) for row in transitions
            if row["candidate"] == candidate and row["reference"] == reference
        ]).reshape(3, 3)
        image = ax.imshow(matrix, norm=normalizer, cmap="Blues")
        for i in range(3):
            for j in range(3):
                ax.text(
                    j, i, f"{matrix[i, j]:,}", va="center", ha="center", fontsize="small",
                    color="white" if normalizer(matrix[i, j]) > 0.65 else "black",
                )
        ax.set_xticks(range(3), categories)
        ax.set_yticks(range(3), categories)
        ax.set_title(f"{candidate} vs. {reference}", fontsize="small")
    figure.supylabel("Reference outcome")
    figure.supxlabel("Candidate outcome")
    figure.colorbar(image, ax=panels, label="Shot count", shrink=0.8)
    save(figure, "paired_transitions")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Run directory with manifest.json and shards")
    parser.add_argument("report", type=Path, help="Output directory for tables and figures")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--no-plots", action="store_true", help="Write tables without rendering")
    options.add_argument("--plot-only", action="store_true", help="Render existing report tables")
    args = parser.parse_args(argv)
    if not args.plot_only:
        tables, manifest, chunks = aggregate(args.run)
        args.report.mkdir(exist_ok=True, parents=True)
        for name, rows in tables.items():
            write_csv(args.report / name, rows)
        record = {
            "manifest": manifest,
            "analysis_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "run_manifest_sha256": hashlib.sha256(
                (args.run / "manifest.json").read_bytes()
            ).hexdigest(),
            "shots_verified": manifest["shots"],
            "chunks_verified": chunks,
            "holm_families": {
                name: [
                    {"candidate": a, "reference": b}
                    for family, a, b in COMPARISONS if family == name
                ]
                for name in dict.fromkeys(family for family, _, _ in COMPARISONS)
            },
            "rate_interval": "Wilson score, 95%",
            "absolute_improvement": "(reference events - candidate events) / matched shots",
            "relative_improvement": "(reference events - candidate events) / reference events",
            "timing_present": bool(tables["timing.csv"]),
            "diagnostics_present": bool(tables["mechanism_summary.csv"]),
            "timing_notes": {
                "decoder_cpu_ns": "uninstrumented single-thread shot timing, includes Python call",
                "selection_cpu_ns": "instrumented active mask and random-field construction",
                "variable_update_cpu_ns": "instrumented whole variable kernel, including initial BP",
                "phase_subsample": "only instrumented timing shots that entered a memory leg",
            },
            "mechanism_notes": {
                "shots": "outcome-stratified diagnostic replay of shots entering a memory leg",
                "bias_denominator": "active-variable updates",
                "gap_observations": "unsatisfied cavity checks in observed terminal windows",
                "histogram_quantiles": "upper bound of pooled right-closed bin",
            },
            "analysis_versions": {"numpy": np.__version__, "scipy": scipy.__version__},
        }
        (args.report / "analysis_manifest.json").write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    if not args.no_plots:
        plot(args.report)


if __name__ == "__main__":
    main()
