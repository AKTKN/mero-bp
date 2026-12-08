"""Analyze one matched BB144 sample-and-hold or integer Relay-BP family."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import binom

_common_path = Path(__file__).resolve().parents[1] / "adaptive_local_bp" / "analysis.py"
_spec = importlib.util.spec_from_file_location("bb144_adaptive_analysis", _common_path)
_common = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_common)

BASELINE = "Relay-BP-1"
A_ARMS = ("SH-3", "SH-6", "SH-20", "SH-LEG")
B_ARMS = (
    *(f"Q{bits}-{scale}-Q6" for bits in (3, 4, 5, 6) for scale in ("A0", "2A0")),
    "Q4-A0-Q3", "Q5-A0-Q3", "GAMMA-Q6",
)
FAMILIES = {"A": A_ARMS, "B": B_ARMS}
OUTCOMES = _common.OUTCOMES
BUDGETS = (20, 40, 60, 80, 100, 150, 200, 300, 400, 600, 1000, 2000, 3000, 6000, 10000, 18080)
CAP = BUDGETS[-1]
INITIAL = 80
LEG = 60
HOLDS = dict(zip(A_ARMS, (3, 6, 20, None)))
RATIOS = {
    "mean_abs_bias": ("sum_abs_bias", "bias_values"),
    "mean_normalized_bias": ("sum_normalized_bias", "bias_values"),
    "bias_sign_change_fraction": ("bias_sign_changes", "bias_sign_comparisons"),
    "marginal_sign_change_fraction": ("marginal_sign_changes", "marginal_sign_comparisons"),
    "v2c_zero_fraction": ("v2c_zero", "v2c_samples"),
    "c2v_zero_fraction": ("c2v_zero", "c2v_samples"),
    "v2c_at_limit_fraction": ("v2c_at_limit", "v2c_samples"),
    "c2v_at_limit_fraction": ("c2v_at_limit", "c2v_samples"),
    "v2c_clipped_fraction": ("v2c_clipped", "v2c_samples"),
    "marginal_zero_fraction": ("marginal_zero", "marginal_samples"),
    "memory_round_mae_units": ("memory_round_abs_error_units_sum", "memory_products"),
    "nonzero_memory_rounded_to_zero_fraction": ("memory_rounded_to_zero", "memory_products_nonzero"),
    "tied_check_minimum_fraction": ("check_rows_with_tied_minimum", "check_rows"),
    "execution_fraction": ("executed_sweeps", "logical_sweeps"),
}
LEVEL_FIELDS = ("v2c_level_counts", "c2v_level_counts")
VIOLATION_FIELDS = ("overflow_violations", "accumulator_bound_violations")


def updates_at(iterations, arm):
    """Count refresh sweeps, resetting the hold clock every Relay leg."""
    iterations = np.asarray(iterations, dtype=np.int64)
    first = np.minimum(iterations, INITIAL)
    subsequent = np.maximum(iterations - INITIAL, 0)
    legs, partial = np.divmod(subsequent, LEG)
    interval = HOLDS.get(arm, 1)
    if interval is None:
        return (first > 0).astype(np.int64) + legs + (partial > 0)
    return (first + interval - 1) // interval + legs * ((LEG + interval - 1) // interval) + (
        partial + interval - 1
    ) // interval


class Diagnostics:
    """Pool replay numerators, histograms, and optional illustrative traces."""

    def __init__(self, formats):
        self.formats = formats
        self.totals = defaultdict(Counter)
        self.hist = {}
        self.traces = []

    @staticmethod
    def count_vector(record, field):
        counts = np.asarray(record[field])
        if counts.ndim != 1 or counts.dtype.kind not in "ui" or np.any(counts < 0):
            raise ValueError(f"Invalid diagnostic histogram: {field}")
        return counts.astype(np.int64)

    def add_hist(self, group, field, bins, counts):
        key = (*group, field)
        if key in self.hist:
            shared_bins, total = self.hist[key]
            if bins != shared_bins:
                raise ValueError(f"Diagnostic histogram bins changed for {key}")
            total += counts
        else:
            self.hist[key] = bins, counts.copy()

    def add_chunk(self, records, ids, iterations, outcomes, arms):
        positions = {int(shot): i for i, shot in enumerate(ids)} if records else {}
        columns = dict(zip(arms, range(len(arms))))
        seen = set()
        for record in records:
            shot, arm, category = (record[name] for name in ("shot_id", "decoder", "outcome"))
            if shot not in positions or arm not in columns or (shot, arm) in seen:
                raise ValueError("Unexpected or duplicate diagnostic record")
            seen.add((shot, arm))
            i, j = positions[shot], columns[arm]
            if category != outcomes[i, j]:
                raise ValueError("Diagnostic record disagrees with the stored outcome")
            if "bias_updates" in record and "bias_values" in record:
                if record["bias_updates"] != int(updates_at(iterations[i, j], arm)):
                    raise ValueError("Diagnostic bias updates disagree with the leg clock")
            group = arm, OUTCOMES[category]
            total = self.totals[group]
            total["sampled_shots"] += 1
            total["recorded_iterations"] += int(iterations[i, j])
            for key, value in record.items():
                if key in ("shot_id", "decoder", "outcome") or not isinstance(value, (float, int)):
                    continue
                if not math.isfinite(value):
                    raise ValueError(f"Invalid diagnostic value for {arm}/{key}")
                if key in VIOLATION_FIELDS and value != 0:
                    raise ValueError(f"Integer safety violation for {arm}/{key}")
                if key.startswith(("max_", "peak_")) or key == "cycle_period":
                    total[key] = max(total[key], value)
                else:
                    total[key] += value
            for field in LEVEL_FIELDS:
                if field in record:
                    counts = self.count_vector(record, field)
                    limit = self.formats[arm]["max_edge_level"]
                    if len(counts) != 2 * limit + 1 or counts.sum() != record[field[:3] + "_samples"]:
                        raise ValueError(f"Edge histogram does not match the format or count: {arm}/{field}")
                    self.add_hist(group, field, tuple(range(-limit, limit + 1)), counts)
            if "marginal_magnitude_counts" in record:
                field = "marginal_magnitude_counts"
                counts = self.count_vector(record, field)
                bins = tuple(record["marginal_magnitude_edges"])
                if len(bins) == len(counts) + 1:
                    bins = bins[1:]
                if len(bins) != len(counts) or counts.sum() != record["marginal_samples"]:
                    raise ValueError(f"Marginal histogram does not match its bounds or count: {arm}")
                self.add_hist(group, field, bins, counts)
            for key in ("trace", "trajectory"):
                if key in record:
                    self.traces.append({
                        "shot_id": shot, "decoder": arm, "outcome": OUTCOMES[category],
                        "iterations": int(iterations[i, j]), key: record[key],
                    })

    def rows(self):
        summary, histogram = [], []
        for (arm, outcome), totals in sorted(self.totals.items()):
            row = {"decoder": arm, "outcome": outcome, **totals}
            for key, (numerator, denominator) in RATIOS.items():
                if denominator in totals:
                    row[key] = _common.fraction(totals[numerator], totals[denominator])
            if "bias_updates" in totals:
                row["mean_bias_updates_per_shot"] = totals["bias_updates"] / totals["sampled_shots"]
            if "cycle_seen" in totals:
                row["sampled_shots_with_cycle_fraction"] = totals["cycle_seen"] / totals["sampled_shots"]
            if row.get("memory_round_mae_units") is not None:
                row["memory_round_mae_llr"] = row["memory_round_mae_units"] * self.formats[arm]["delta"]
            summary.append(row)
        summary_by_group = {(row["decoder"], row["outcome"]): row for row in summary}
        for (arm, outcome, field), (bins, counts) in sorted(self.hist.items()):
            n = int(counts.sum())
            if field in LEVEL_FIELDS:
                occupied = int(np.count_nonzero(counts))
                summary_by_group[arm, outcome][field[:3] + "_occupied_levels"] = occupied
                summary_by_group[arm, outcome][field[:3] + "_occupied_level_fraction"] = occupied / len(bins)
            for bin_value, count in zip(bins, counts):
                histogram.append({
                    "decoder": arm, "outcome": outcome, "quantity": field, "level_or_upper_edge": bin_value,
                    "count": int(count), "fraction": _common.fraction(int(count), n),
                })
        return summary, histogram


def read_timing(run, shots, decoders):
    path = run / "timing.npz"
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        ids, iterations, cpu = (data[key] for key in ("shot_id", "iterations", "cpu_ns"))
    _common.validate_ids(ids, shots, path)
    shape = (ids.size, len(decoders))
    if (
        cpu.shape != shape or cpu.dtype.kind not in "fiu" or not np.isfinite(cpu).all() or (cpu < 0).any()
        or iterations.shape != shape or iterations.dtype.kind not in "iu"
        or (iterations < 1).any() or (iterations > CAP).any()
    ):
        raise ValueError("Invalid standalone decoder timing data")
    rows = []
    for col, arm in enumerate(decoders):
        values = cpu[:, col]
        result = {
            "decoder": arm, "timed_shots": len(ids), "executed_iterations": int(iterations[:, col].sum()),
            "mean_cpu_ns_per_shot": float(values.mean()),
            "mean_cpu_ns_per_iteration": float(values.sum() / iterations[:, col].sum()),
        }
        for field, percentile in (("median", 50), ("p90", 90), ("p99", 99), ("p99p9", 99.9)):
            result[f"{field}_cpu_ns_per_shot"] = float(np.percentile(values, percentile))
        rows.append(result)
    return ids, iterations, rows


def metric_tables(hist, decoders, rate, shots, variables, edges, formats, executed):
    summary, finite, work, legs = [], [], [], []
    iteration_index = np.arange(CAP + 1)
    for col, arm in enumerate(decoders):
        counts = hist[col]
        iteration_hist = counts.sum(axis=0)
        correct, wrong, remaining = map(int, counts.sum(axis=1))
        total_iterations = int(iteration_hist @ iteration_index)
        summary.append({
            "decoder": arm, "physical_error_rate": rate, "shots": shots,
            **_common.outcome_fields(correct, wrong, remaining),
            **_common.rate_fields("conditional_wrong", wrong, correct + wrong),
            **_common.rate_fields("convergence", correct + wrong, shots),
            "mean_iterations": total_iterations / shots,
            "mean_correct_iterations": _common.fraction(int(counts[0] @ iteration_index), correct),
            **{f"{field}_iterations": _common.histogram_percentile(iteration_hist, value)
               for field, value in (("median", 50), ("p90", 90), ("p99", 99), ("p99p9", 99.9))},
        })
        cumulative = counts.cumsum(axis=1)
        for budget in BUDGETS:
            good, bad = map(int, cumulative[:2, budget])
            finite.append({
                "decoder": arm, "physical_error_rate": rate, "shots": shots, "iteration_budget": budget,
                **_common.outcome_fields(good, bad, shots - good - bad),
            })
        for leg in range(301):
            start, end = (1, INITIAL) if not leg else (INITIAL + (leg - 1) * LEG + 1, INITIAL + leg * LEG)
            legs.append({
                "decoder": arm, "relay_leg": leg,
                "first_iteration": start, "last_iteration": end,
                "correct_convergence_count": int(counts[0, start:end + 1].sum()),
                "wrong_logical_convergence_count": int(counts[1, start:end + 1].sum()),
                "non_convergence_count": remaining if leg == 300 else 0,
            })
        refreshes = int(iteration_hist @ updates_at(iteration_index, arm))
        item = {
            "decoder": arm, "shots": shots, "logical_iterations": total_iterations,
            "memory_refresh_sweeps": refreshes, "mean_memory_refresh_sweeps_per_shot": refreshes / shots,
            "refresh_fraction_of_iterations": refreshes / total_iterations,
        }
        work_sweeps = int(executed[col])
        item.update(executed_iterations=work_sweeps, executed_fraction_of_iterations=work_sweeps / total_iterations)
        if variables:
            item.update(memory_bias_computations=variables * refreshes,
                        mean_memory_bias_computations_per_shot=variables * refreshes / shots)
        fmt = formats.get(arm, {})
        for field, value in fmt.items():
            if field.startswith("integer_") and field.endswith("_per_sweep") and isinstance(value, (int, float)):
                operation = field.removesuffix("_per_sweep")
                item["nominal_" + operation] = total_iterations * value
                item["mean_nominal_" + operation + "_per_shot"] = total_iterations * value / shots
                item["executed_" + operation] = work_sweeps * value
                item[field] = value
        if edges and fmt.get("edge_bits"):
            item["two_edge_buffers_required_bits"] = 2 * edges * fmt["edge_bits"]
        elif edges:
            item["two_edge_buffers_required_bits"] = 2 * edges * 64
        if edges and variables and all(key in fmt for key in ("prior_bits", "marginal_bits", "gamma_bits")):
            item["core_values_required_bits"] = item["two_edge_buffers_required_bits"] + variables * sum(
                fmt[key] for key in ("prior_bits", "marginal_bits", "gamma_bits")
            )
            item["core_values_storage_bits"] = 2 * edges * fmt["edge_storage_bits"] + variables * sum(
                fmt[key] for key in ("prior_storage_bits", "marginal_storage_bits", "gamma_storage_bits")
            )
        work.append(item)
    return summary, finite, work, legs


def exact_log10_p(reference_only, candidate_only, p):
    if p:
        return math.log10(p)
    # Twice the smaller binomial tail at p=1/2. Accumulate relative to the
    # largest mass in that tail when binary64 cannot hold the probability.
    stop = min(reference_only, candidate_only)
    n = reference_only + candidate_only
    mass = total = 1.0
    for k in range(stop, 0, -1):
        mass *= k / (n - k + 1)
        new = total + mass
        if total == new:
            break
        total = new
    return (float(binom.logpmf(stop, n, 0.5)) + math.log(2 * total)) / math.log(10)


def paired_tables(family, arms, matrices, shots, rate):
    transitions, tests = _common.paired_tables([
        (family, CAP, tuple((arm, BASELINE) for arm in arms), matrices),
    ], rate, shots)
    for row in transitions:
        row["share_of_all_shots"] = row["count"] / shots
    for row in tests:
        row["mcnemar_log10_p"] = exact_log10_p(
            row["reference_only_events"], row["candidate_only_events"], row["mcnemar_exact_p"],
        )
    for metric in dict.fromkeys(row["metric"] for row in tests):
        group = sorted((row for row in tests if row["metric"] == metric), key=lambda row: row["mcnemar_log10_p"])
        adjusted = -math.inf
        for rank, row in enumerate(group):
            adjusted = min(0.0, max(adjusted, math.log10(len(group) - rank) + row["mcnemar_log10_p"]))
            row["holm_adjusted_log10_p"] = adjusted
    return transitions, tests


def aggregate(run, supplement=None):
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    family, shots = manifest["family"], manifest["shots"]
    arms = FAMILIES[family]
    decoders = (*arms, BASELINE)
    rate = float(manifest["physical_error_rate"])
    formats = manifest.get("quantization_formats", {})
    if type(shots) is not int or shots <= 0 or not 0 < rate < 0.5 or tuple(manifest["decoders"]) != arms:
        raise ValueError("Invalid or unexpected run manifest")
    if family == "B" and any(arm not in formats for arm in B_ARMS[:-1]):
        raise ValueError("Missing integer format metadata")
    variables = manifest.get("num_variables", manifest.get("variables"))
    edges = manifest.get("num_edges", manifest.get("edges"))
    baseline_file = run / "baseline.npz"
    if "baseline_sha256" in manifest and manifest["baseline_sha256"] != _common.digest(baseline_file):
        raise ValueError("Historical baseline SHA-256 mismatch")
    ref_iters, ref_outcomes = _common.read_baseline(run, shots)
    timing = read_timing(run, shots, decoders)
    hist = np.zeros((len(decoders), 3, CAP + 1), dtype=np.int64)
    hist[-1] = np.bincount(
        ref_outcomes.astype(np.int64) * (CAP + 1) + ref_iters, minlength=3 * (CAP + 1),
    ).reshape(3, -1)
    matrices = np.zeros((len(arms), 3, 3), dtype=np.int64)
    executed = np.zeros(len(decoders), dtype=np.int64)
    executed[-1] = ref_iters.sum()
    diagnostics = Diagnostics(formats)
    additional = defaultdict(list)
    if supplement is not None:
        with supplement.open(encoding="utf-8") as stream:
            for line in stream:
                record = json.loads(line)
                if record["outcome"] != 2:
                    raise ValueError("Supplemental diagnostics must be for non-converged shots")
                additional[record["shot_id"]].append(record)
    covered = np.zeros(shots, dtype=bool)
    paths = sorted((run / "shards").glob("*/*.npz"))
    if not paths:
        raise ValueError("No committed shot shards")
    # The small timing subset is checked against every stored arm after the pass.
    sample_map = np.full(shots, -1, dtype=np.int32) if timing else None
    if timing:
        sample_ids, sample_iterations, _ = timing
        sample_map[sample_ids] = np.arange(sample_ids.size)
        if not np.array_equal(ref_iters[sample_ids], sample_iterations[:, -1]):
            raise ValueError("Standalone timing changed historical Relay-BP stopping iterations")
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            ids, iterations, outcome = (data[key] for key in ("shot_id", "iterations", "outcome"))
            _common.validate_ids(ids, shots, path)
            _common.validate_results(iterations, outcome, (ids.size, len(arms)), CAP, path)
            if covered[ids].any():
                raise ValueError(f"Duplicate committed shots in {path}")
            covered[ids] = True
            if timing:
                selected = sample_map[ids] >= 0
                if not np.array_equal(iterations[selected], sample_iterations[sample_map[ids[selected]], :-1]):
                    raise ValueError("Standalone timing changed committed stopping iterations")
            if "converged" in data and not np.array_equal(data["converged"], outcome != 2):
                raise ValueError(f"Convergence flags disagree with outcome codes in {path}")
            if "convergence_leg" in data:
                expected = np.where(
                    outcome == 2, 0, 1 + (np.maximum(iterations.astype(np.int64) - INITIAL, 0) + LEG - 1) // LEG,
                )
                if not np.array_equal(data["convergence_leg"], expected):
                    raise ValueError(f"Stored convergence leg disagrees with iteration and outcome in {path}")
            if "logical_error" in data:
                valid = outcome != 2
                errors = data["logical_error"]
                if errors.shape != outcome.shape or not np.array_equal(errors[valid], outcome[valid] == 1):
                    raise ValueError(f"Logical flags disagree with converged shot outcomes in {path}")
            actual = data["executed_sweeps"] if "executed_sweeps" in data else iterations
            if actual.shape != iterations.shape or actual.dtype.kind not in "iu" or (actual < 1).any() or (actual > iterations).any():
                raise ValueError(f"Invalid executed sweep counts in {path}")
            executed[:-1] += actual.sum(axis=0, dtype=np.int64)
            if "bias_updates" in data:
                updates = data["bias_updates"]
                expected = np.column_stack([updates_at(iterations[:, col], arm) for col, arm in enumerate(arms)])
                if not np.array_equal(updates, expected):
                    raise ValueError(f"Stored bias updates disagree with the leg clock in {path}")
            labels = ref_outcomes[ids]
            for col in range(len(arms)):
                hist[col] += np.bincount(
                    outcome[:, col].astype(np.int64) * (CAP + 1) + iterations[:, col],
                    minlength=3 * (CAP + 1),
                ).reshape(3, -1)
                _common.add_pair(matrices[col], outcome[:, col], labels)
            records = json.loads(data["diagnostics_json"].item()) if "diagnostics_json" in data else []
            if additional:
                for shot in ids:
                    records.extend(additional.pop(int(shot), ()))
            diagnostics.add_chunk(records, ids, iterations, outcome, arms)
    if additional:
        raise ValueError("Supplemental diagnostic shots were not present in the run")
    if not covered.all():
        raise ValueError(f"Missing {int((~covered).sum())} committed shot IDs")

    summary, budgets, work, legs = metric_tables(hist, decoders, rate, shots, variables, edges, formats, executed)
    transitions, tests = paired_tables(family, arms, matrices, shots, rate)
    measured, histograms = diagnostics.rows()
    tables = {
        "summary.csv": summary, "finite_budget_metrics.csv": budgets, "work.csv": work,
        "convergence_legs.csv": legs, "paired_transitions.csv": transitions, "paired_mcnemar.csv": tests,
        "diagnostics.csv": measured, "diagnostic_histograms.csv": histograms,
        "timing.csv": timing[-1] if timing else [],
    }
    if family == "B":
        quantization = []
        for arm in decoders:
            row = {"decoder": arm, **{
                key: value if isinstance(value, (str, int, float)) else json.dumps(value)
                for key, value in formats.get(arm, {}).items()
            }}
            if row.get("prior_count"):
                row["shared_quantized_prior_fraction"] = row["prior_shared_count"] / row["prior_count"]
            quantization.append(row)
        tables["quantization_formats.csv"] = quantization
    probes = run / "probes.jsonl"
    if probes.exists():
        with probes.open() as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                if not 0 <= row["shot_id"] < shots:
                    raise ValueError("Diagnostic probe lies outside the matched cohort")
                diagnostics.traces.append(row)
    return tables, diagnostics.traces, manifest, len(paths)


class Figures(_common.ReportPlots):
    """Render each family on the same axes and styles as the prior studies."""

    def __init__(self, report):
        super().__init__(report)
        self.manifest = json.loads((report / "analysis_manifest.json").read_text())["manifest"]
        self.family = self.manifest["family"]
        self.arms = FAMILIES[self.family]
        self.decoders = (*self.arms, BASELINE)
        self.diagnostics = self.read("diagnostics.csv")
        trace_path = report / "diagnostic_trajectories.jsonl"
        self.trajectories = [json.loads(line) for line in trace_path.read_text().splitlines()] if trace_path.exists() else []

    def style(self, arm):
        if arm in (BASELINE, "GAMMA-Q6"):
            return {"color": "#444444", "marker": "x" if arm == BASELINE else "P",
                    "linestyle": ":" if arm == BASELINE else "-."}
        if self.family == "A":
            index = self.arms.index(arm)
            return {"color": self.schedule_colors[index], "marker": self.schedule_markers[index], "linestyle": "-"}
        bits = int(arm[1])
        return {
            "color": self.schedule_colors[bits - 3],
            "marker": "D" if arm.endswith("Q3") else self.schedule_markers[bits - 3],
            "linestyle": "-." if arm.endswith("Q3") else "--" if "-2A0-" in arm else "-",
        }

    @staticmethod
    def budget_axis(ax):
        ticks = (20, 80, 300, 1000, 6000, CAP)
        ax.set_xscale("log")
        ax.set_xticks(ticks, ("20", "80", "300", "1k", "6k", "18k"))
        ax.minorticks_off()
        ax.set_xlabel("Iteration budget")

    def finite_budget(self):
        groups = (self.decoders,) if self.family == "A" else (
            (*tuple(arm for arm in self.arms[:8] if "-A0-" in arm), *self.arms[-3:], BASELINE),
            (*tuple(arm for arm in self.arms[:8] if "-2A0-" in arm), BASELINE),
        )
        figure, panels = self.figure(len(groups), 3, 0.48 * len(groups) + 0.13, sharex=True)
        for row, arms in enumerate(groups):
            for col, (metric, title) in enumerate(self.probability_metrics):
                ax = panels[row, col]
                for arm in arms:
                    self.curve(ax, self.finite[arm], arm, f"{metric}_rate")
                self.rates_axis(ax)
                if row == 0:
                    ax.set_title(title)
                self.budget_axis(ax)
                if row + 1 < len(groups):
                    ax.set_xlabel("")
                if col == 0:
                    labels = ("A0 and controls", "2A0")
                    ax.set_ylabel(f"{labels[row]}\nProbability" if self.family == "B" else "Probability")
        self.legend(figure, panels[:, 0], 4)
        self.save(figure, self.report / "finite_budget.pdf")

    def failure_modes(self):
        figure, panels = self.figure(1, 3, 0.50 if self.family == "A" else 0.82, sharey=True)
        rows = {row["decoder"]: row for row in self.summary}
        for ax, (metric, title) in zip(panels[0], self.probability_metrics):
            for i, arm in enumerate(self.decoders):
                row = rows[arm]
                value, low, high = (float(row[f"{metric}_{field}"]) for field in ("rate", "ci_low", "ci_high"))
                ax.errorbar(value, i, xerr=[[max(value - low, 0)], [max(high - value, 0)]],
                            capsize=2, marker=self.style(arm)["marker"], markersize=3,
                            color=self.style(arm)["color"])
            ax.set_title(title)
            ax.set_xlabel("Probability")
            ax.set_xscale("symlog", linthresh=1 / self.shots)
            ax.set_xlim(left=0)
            ax.grid(axis="x", alpha=0.25)
        panels[0, 0].set_yticks(range(len(self.decoders)), self.decoders)
        panels[0, 0].invert_yaxis()
        self.save(figure, self.report / "failure_modes.pdf")

    def iterations_and_cpu(self):
        timing = {row["decoder"]: row for row in self.read("timing.csv")}
        rows = {row["decoder"]: row for row in self.summary}
        percentiles = (("mean", "D", "Mean"), ("median", "o", "Median"), ("p90", "s", "P90"),
                       ("p99", "^", "P99"), ("p99p9", "+", "P99.9"))
        figure, panels = self.figure(1, 2 if timing else 1, 0.53 if self.family == "A" else 0.86, sharey=True)
        ax_iterations = panels[0, 0]
        figures = [(rows, "iterations", "Decoder iterations", 1.0)]
        if timing:
            figures.append((timing, "cpu_ns_per_shot", "Standalone CPU time per shot (ms)", 1e-6))
        for col, (scores, suffix, title, scale) in enumerate(figures):
            ax = panels[0, col]
            for i, arm in enumerate(self.decoders):
                for key, marker, label in percentiles:
                    value = float(scores[arm][f"{key}_{suffix}"]) * scale
                    ax.plot(value, i, color=self.style(arm)["color"], marker=marker, markersize=3,
                            linestyle="none", label=label if i == 0 else None)
            ax.set_xscale("symlog", linthresh=1 if col == 0 else 0.01)
            ax.set_xlabel(title)
            ax.grid(axis="x", alpha=0.25)
        ax_iterations.set_yticks(range(len(self.decoders)), self.decoders)
        ax_iterations.invert_yaxis()
        self.legend(figure, (ax_iterations,), 5)
        self.save(figure, self.report / "iterations_and_cpu.pdf")

    def paired(self):
        rows = self.index(self.read("paired_transitions.csv"), "candidate")
        normalization = self.normalizer(linthresh=1, vmin=0, vmax=max(1, self.shots))
        captions = ("Correct", "Wrong", "Unconv.")
        with self.pages(self.report / "paired_transitions.pdf") as pages:
            for offset in range(0, len(self.arms), 6):
                arms = self.arms[offset:offset + 6]
                columns = 2 if self.family == "A" else 3
                lines = math.ceil(len(arms) / columns)
                figure, panels = self.figure(lines, columns, 0.48 * lines)
                figure.suptitle("Matched outcomes against Relay-BP-1")
                for ax, arm in zip(panels.flat, arms):
                    counts = np.array([int(row["count"]) for row in rows[arm]]).reshape(3, 3)
                    show = ax.imshow(counts, norm=normalization, cmap="Blues")
                    for i, j in np.ndindex(counts.shape):
                        value = counts[i, j]
                        ax.text(j, i, f"{value:,}", color="white" if normalization(value) > 0.65 else "black",
                                va="center", ha="center", fontsize="small")
                    ax.set_title(arm, fontsize="small")
                    ax.set_xticks(range(3), captions, fontsize="x-small")
                    ax.set_yticks(range(3), captions, fontsize="x-small")
                for ax in list(panels.flat)[len(arms):]:
                    ax.axis("off")
                figure.supylabel("Reference outcome")
                figure.supxlabel("Candidate outcome")
                figure.colorbar(show, ax=panels, label="Shot count", shrink=0.8)
                self.page(pages, figure)

    def sample_and_hold(self):
        rows = {row["decoder"]: row for row in self.summary}
        work = {row["decoder"]: row for row in self.read("work.csv")}
        diagnostic = {(row["decoder"], row["outcome"]): row for row in self.diagnostics}
        with self.pages(self.report / "sample_and_hold.pdf") as pages:
            figure, panels = self.figure(1, 3, 0.50)
            for ax, (metric, title) in zip(panels[0], self.probability_metrics):
                for arm in self.decoders:
                    x = 100 * float(work[arm]["refresh_fraction_of_iterations"])
                    y = float(rows[arm][f"{metric}_rate"])
                    ax.plot(x, y, label=arm, color=self.style(arm)["color"],
                            marker=self.style(arm)["marker"], markersize=4, linestyle="none")
                ax.set_title(title)
                ax.set_xlabel("Iterations with refresh (%)")
                self.rates_axis(ax)
            panels[0, 0].set_ylabel("Probability")
            self.legend(figure, panels[0], 5)
            self.page(pages, figure)
            if diagnostic:
                figure, panels = self.figure(1, 3, 0.65, sharey=True)
                for ax, key, label in zip(
                    panels[0],
                    ("mean_normalized_bias", "bias_sign_change_fraction", "marginal_sign_change_fraction"),
                    ("Mean |bias| / prior LLR", "Bias sign-change fraction", "Marginal sign-change fraction"),
                ):
                    for i, arm in enumerate(self.arms):
                        for offset, (outcome, mark, name) in enumerate(zip(
                            OUTCOMES, ("o", "^", "s"), ("Correct", "Wrong", "Unconverged"),
                        )):
                            value = diagnostic.get((arm, outcome), {}).get(key)
                            if value:
                                ax.plot(float(value), i + 0.14 * (offset - 1), marker=mark,
                                        markersize=4, color=self.style(arm)["color"], linestyle="none",
                                        label=name)
                    ax.set_xlabel(label)
                    ax.grid(axis="x", alpha=0.25)
                panels[0, 0].set_yticks(range(len(self.arms)), self.arms)
                panels[0, 0].invert_yaxis()
                self.legend(figure, panels[0], 3)
                self.page(pages, figure)
            self.render_traces(pages, (
                ("mean_abs_bias", "Mean absolute bias"), ("max_abs_bias", "Maximum absolute bias"),
                ("mean_normalized_bias", "Mean |bias| / prior LLR"),
            ))

    def quantization(self):
        all_formats = {row["decoder"]: row for row in self.read("quantization_formats.csv")}
        rows = {row["decoder"]: row for row in self.summary}
        controls = ("GAMMA-Q6", BASELINE)
        with self.pages(self.report / "quantization.pdf") as pages:
            figure, panels = self.figure(1, 3, 0.57)
            for ax, (metric, title) in zip(panels[0], self.probability_metrics):
                for scale, fraction, color, marker, label in (
                    ("A0", 6, "#2865A8", "o", "A0, gamma Q6"), ("2A0", 6, "#C75025", "^", "2A0, gamma Q6"),
                    ("A0", 3, "#52A040", "D", "A0, gamma Q3"),
                ):
                    arms = [f"Q{bits}-{scale}-Q{fraction}" for bits in (3, 4, 5, 6)]
                    selected = [arm for arm in arms if arm in rows]
                    ax.plot([int(all_formats[arm]["edge_bits"]) for arm in selected],
                            [float(rows[arm][f"{metric}_rate"]) for arm in selected],
                            color=color, marker=marker, markersize=4, label=label)
                for arm in controls:
                    ax.axhline(float(rows[arm][f"{metric}_rate"]), color="#444444",
                               linestyle=self.style(arm)["linestyle"], label=arm)
                ax.set_title(title)
                ax.set_xticks((4, 5, 6, 7))
                ax.set_xlabel("Signed edge-message bits")
                self.rates_axis(ax)
            panels[0, 0].set_ylabel("Probability")
            self.legend(figure, panels[0], 3)
            self.page(pages, figure)
            figure, panels = self.figure(1, 2, 0.55)
            work = {row["decoder"]: row for row in self.read("work.csv")}
            storage_key = next(key for key in (
                "core_values_required_bits", "two_edge_buffers_required_bits", "edge_bits",
            ) if key == "edge_bits" or work[self.arms[0]].get(key))
            for arm in self.arms[:-1]:
                row = rows[arm]
                y = float(row["total_failure_rate"])
                for ax, x in zip(panels[0], (
                    float(all_formats[arm]["max_representable_llr"]),
                    float(work[arm].get(storage_key) or all_formats[arm]["edge_bits"]),
                )):
                    ax.plot(x, y, marker=self.style(arm)["marker"], color=self.style(arm)["color"],
                            markersize=4, linestyle="none", label=arm)
            panels[0, 0].set_xlabel("Maximum representable LLR")
            panels[0, 1].set_xlabel({
                "core_values_required_bits": "Core numerical values (ideal bits)",
                "two_edge_buffers_required_bits": "Two edge buffers (ideal bits)",
                "edge_bits": "Signed edge-message bits",
            }[storage_key])
            for ax in panels[0]:
                self.rates_axis(ax)
            panels[0, 0].set_ylabel("Total failure probability")
            self.legend(figure, panels[0], 4)
            self.page(pages, figure)

    def quantization_diagnostics(self):
        indexed = {(row["decoder"], row["outcome"]): row for row in self.diagnostics}
        integer_arms = self.arms[:-1]
        hist = self.read("diagnostic_histograms.csv")
        with self.pages(self.report / "quantization_diagnostics.pdf") as pages:
            for metrics in (
                (("v2c_zero_fraction", "Zero V2C"), ("c2v_zero_fraction", "Zero C2V"),
                 ("v2c_clipped_fraction", "Clipped V2C")),
                (("marginal_zero_fraction", "Zero marginal"), ("tied_check_minimum_fraction", "Tied check minimum"),
                 ("nonzero_memory_rounded_to_zero_fraction", "Nonzero bias rounded to zero")),
            ):
                figure, panels = self.figure(1, 3, 0.78, sharey=True)
                for ax, (key, title) in zip(panels[0], metrics):
                    for i, arm in enumerate(integer_arms):
                        for offset, (outcome, marker, label) in enumerate(zip(
                            OUTCOMES, ("o", "^", "s"), ("Correct", "Wrong", "Unconverged"),
                        )):
                            value = indexed.get((arm, outcome), {}).get(key)
                            if value:
                                ax.plot(float(value), i + 0.14 * (offset - 1), marker=marker, label=label,
                                        markersize=4, color=self.style(arm)["color"], linestyle="none")
                    ax.set_xlabel(title + " fraction")
                    ax.set_xlim(left=0)
                    ax.grid(axis="x", alpha=0.25)
                panels[0, 0].set_yticks(range(len(integer_arms)), integer_arms)
                panels[0, 0].invert_yaxis()
                self.legend(figure, panels[0], 3)
                self.page(pages, figure)
            if hist:
                figure, panels = self.figure(2, 2, 0.91)
                for row, (field, label) in enumerate((
                    ("v2c_level_counts", "V2C integer level"), ("marginal_magnitude_counts", "Absolute marginal (bin upper edge)"),
                )):
                    for col, category in enumerate(("correct_convergence", "non_convergence")):
                        ax = panels[row, col]
                        for arm in integer_arms:
                            part = [
                                item for item in hist if item["decoder"] == arm and item["outcome"] == category
                                and item["quantity"] == field and item["count"] != "0"
                            ]
                            points = [
                                (float(item["level_or_upper_edge"]), float(item["fraction"])) for item in part
                                if item["level_or_upper_edge"] and math.isfinite(float(item["level_or_upper_edge"]))
                            ]
                            if points:
                                ax.plot(*zip(*points), label=arm, **self.style(arm), markersize=2)
                        self.rates_axis(ax)
                        ax.set_xlabel(label)
                        if row == 0:
                            ax.set_title("Correct convergence" if col == 0 else "Non-convergence")
                        if col == 0:
                            ax.set_ylabel("Pooled sample fraction")
                self.legend(figure, panels.flat, 4)
                self.page(pages, figure)
            self.render_traces(pages, (
                ("mean_abs_marginal", "Mean absolute marginal (LLR)"), ("max_abs_marginal", "Maximum absolute marginal (LLR)"),
                ("marginal_zero_fraction", "Zero marginal fraction"), ("v2c_zero_fraction", "Zero V2C fraction"),
            ))

    def render_traces(self, pages, choices):
        """Plot one representative matched trajectory and preserve every probe in JSONL."""
        candidates = defaultdict(dict)
        for row in self.trajectories:
            points = row.get("trajectory", row.get("trace", []))
            if isinstance(points, list) and points and isinstance(points[0], dict):
                arm = row["decoder"]
                step = self.manifest.get("quantization_formats", {}).get(arm, {}).get("delta", 1.0)
                variables = self.manifest.get("num_variables", self.manifest.get("variables"))
                cleaned = []
                for point in points:
                    item = point.copy()
                    for key in ("mean_abs_marginal", "max_abs_marginal"):
                        if key in item and item[key] is not None:
                            item[key] *= step
                    if variables and "marginal_zero" in item:
                        item.setdefault("marginal_zero_fraction", item["marginal_zero"] / variables)
                    cleaned.append(item)
                candidates[row["shot_id"]][arm] = cleaned
        for shot, traces in sorted(candidates.items(), key=lambda item: (-len(item[1]), item[0])):
            found = [(key, title) for key, title in choices if any(key in t[0] for t in traces.values())][:2]
            if not found:
                continue
            figure, panels = self.figure(1, len(found), 0.55)
            figure.suptitle(f"Difficult matched shot {shot:,}")
            for ax, (key, title) in zip(panels[0], found):
                for arm, points in traces.items():
                    if arm not in self.decoders:
                        continue
                    values = [(p.get("iteration", p.get("sweep", i)), p[key]) for i, p in enumerate(points, 1)
                              if key in p and p[key] is not None]
                    if values:
                        ax.plot(*zip(*values), label=arm, **self.style(arm), markersize=2)
                ax.set_xlabel("Iteration")
                ax.set_ylabel(title)
                ax.grid(alpha=0.25)
            self.legend(figure, panels[0], 4)
            self.page(pages, figure)
            break

    def render(self):
        self.finite_budget()
        self.failure_modes()
        self.iterations_and_cpu()
        self.paired()
        if self.family == "A":
            self.sample_and_hold()
        else:
            self.quantization()
            if self.diagnostics or self.trajectories:
                self.quantization_diagnostics()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Production checkpoint directory")
    parser.add_argument("report", type=Path, help="Output directory for CSV reports and PDF figures")
    parser.add_argument("--nonconvergence-diagnostics", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--no-plots", action="store_true", help="Only write the aggregate tables")
    mode.add_argument("--plot-only", action="store_true", help="Plot from existing report tables")
    args = parser.parse_args(argv)
    if args.plot_only and args.nonconvergence_diagnostics:
        parser.error("Supplemental diagnostics require aggregation before plotting")
    if not args.plot_only:
        tables, traces, manifest, chunks = aggregate(args.run, args.nonconvergence_diagnostics)
        args.report.mkdir(parents=True, exist_ok=True)
        for name, rows in tables.items():
            _common.write_csv(args.report / name, rows)
        if traces:
            (args.report / "diagnostic_trajectories.jsonl").write_text(
                "".join(json.dumps(record, allow_nan=False) + "\n" for record in traces), encoding="utf-8",
            )
        receipt = {
            "manifest": manifest, "shots_verified": manifest["shots"], "chunks_verified": chunks,
            "analysis_source_sha256": _common.digest(Path(__file__)),
            "previous_analysis_helpers_sha256": _common.digest(_common_path),
            "run_manifest_sha256": _common.digest(args.run / "manifest.json"),
            "historical_baseline_sha256": _common.digest(args.run / "baseline.npz"),
            "timing_sha256": _common.digest(args.run / "timing.npz") if tables["timing.csv"] else None,
            "probes_sha256": _common.digest(args.run / "probes.jsonl") if (args.run / "probes.jsonl").exists() else None,
            "supplemental_nonconvergence_sha256": (
                _common.digest(args.nonconvergence_diagnostics) if args.nonconvergence_diagnostics else None
            ),
            "rate_intervals": "Wilson score, 95%",
            "holm_correction": "Within this experiment and each metric at 18,080 iterations",
            "paired_matrix_axes": "Reference outcome rows and candidate outcome columns",
            "statistics": {
                "cpu": "Uninstrumented standalone CPU time, includes Python call overhead",
                "memory_refresh": "Counted per leg from first-stop iteration, resetting the hold interval",
                "integer_operations": "Decoder-model arithmetic estimates, without hardware claims",
                "core_storage": "Two edge buffers and one prior, marginal and gamma per variable; excludes scratch and graph",
                "diagnostics": "Pooled diagnostic denominators on sampled replays, by final outcome",
                "memory_round_mae_units": "Mean absolute shift rounding error in integer LLR units",
                "distribution": "Signed edge levels and marginal magnitude bins",
                "mcnemar": "Two-sided exact conditional binomial test. Log10 columns retain undersized p-values.",
            },
            "analysis_versions": {"numpy": np.__version__, "scipy": scipy.__version__},
        }
        (args.report / "analysis_manifest.json").write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8",
        )
    if not args.no_plots:
        Figures(args.report).render()


if __name__ == "__main__":
    main()
