"""Aggregate the paired adaptive BB144 schedule runs and render their reports."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import binomtest


_previous_source = Path(__file__).resolve().parents[1] / "selective_disordered_memory" / "analyze.py"
_spec = importlib.util.spec_from_file_location("bb144_previous_analysis", _previous_source)
_previous = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_previous)
fraction = _previous.fraction
holm = _previous.holm
histogram_percentile = _previous.histogram_percentile
rate_fields = _previous.rate_fields
write_csv = _previous.write_csv

SCHEDULES = ("F", "GL", "GS", "LL", "LS", "LL-LS")
ARMS = tuple(f"{family}-{name}" for family in ("MS", "PDM") for name in SCHEDULES)
ARMS = (*ARMS, "PDM-INIT-LL-LS")
BASELINE = "Relay-BP-1"
DECODERS = (*ARMS, BASELINE)
COLUMNS = {name: i for i, name in enumerate(DECODERS)}
OUTCOMES = ("correct_convergence", "wrong_logical_convergence", "non_convergence")
BUDGETS = (20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 240, 300, 400, 600)
MAX_SWEEPS = BUDGETS[-1]
BASELINE_CAP = 18080
INITIAL_SWEEPS = 60
STAGE_SWEEPS = 20
WITHIN = (
    ("LL", "F"), ("LS", "F"), ("LL", "GL"), ("LS", "GS"),
    ("LS", "LL"), ("LL-LS", "LL"), ("LL-LS", "LS"),
)
LOCAL_ARMS = tuple(name for name in ARMS if name.endswith(("-LL", "-LS")))
STAGE_FIELDS = (
    "error_prone_variables", "active_checks", "new_error_prone_variables", "new_active_checks",
    "nonempty_layers", "max_checks_per_layer",
)


def comparison_groups():
    for memory in ("MS", "PDM"):
        yield f"{memory.lower()}_schedules", MAX_SWEEPS, tuple(
            (f"{memory}-{candidate}", f"{memory}-{reference}") for candidate, reference in WITHIN
        )
    yield "memory", MAX_SWEEPS, (
        *((f"PDM-{name}", f"MS-{name}") for name in SCHEDULES),
        ("PDM-INIT-LL-LS", "MS-LL-LS"), ("PDM-INIT-LL-LS", "PDM-LL-LS"),
    )
    for budget in BUDGETS:
        yield "relay_baseline", budget, tuple((arm, BASELINE) for arm in ARMS)


def validate_ids(ids, shots, origin):
    if not ids.size or ids.ndim != 1 or ids.dtype.kind not in "ui":
        raise ValueError(f"{origin}: expected a nonempty integer shot ID vector")
    if (ids < 0).any() or (ids >= shots).any() or np.unique(ids).size != ids.size:
        raise ValueError(f"{origin}: shot IDs are duplicated or outside the cohort")


def validate_results(iterations, outcome, shape, cap, origin):
    if iterations.shape != shape or iterations.dtype.kind not in "ui":
        raise ValueError(f"{origin}: invalid iteration array")
    if outcome.shape != shape or outcome.dtype.kind not in "ui":
        raise ValueError(f"{origin}: invalid outcome array")
    if (iterations < 1).any() or (iterations > cap).any() or (outcome > 2).any() or (outcome < 0).any():
        raise ValueError(f"{origin}: invalid execution count or outcome")
    if ((outcome == 2) & (iterations != cap)).any():
        raise ValueError(f"{origin}: non-converged result must execute the full budget")


def read_baseline(run, shots):
    path = run / "baseline.npz"
    with np.load(path, allow_pickle=False) as data:
        ids, iterations, outcome = (data[key] for key in ("shot_id", "iterations", "outcome"))
    if ids.dtype.kind not in "ui" or not np.array_equal(ids, np.arange(shots, dtype=np.uint64)):
        raise ValueError("Historical baseline is missing ordered shot IDs from this cohort")
    validate_results(iterations, outcome, ids.shape, BASELINE_CAP, path)
    return iterations, outcome


class StageDiagnostics:

    def __init__(self, variables, checks):
        self.variables = variables
        self.checks = checks
        self.totals = defaultdict(Counter)

    def add(self, records, ids, iterations, outcomes):
        positions = {int(shot): row for row, shot in enumerate(ids)}
        seen = set()
        for record in records:
            shot, arm, outcome = (record[name] for name in ("shot_id", "decoder", "outcome"))
            if shot not in positions or arm not in LOCAL_ARMS or (shot, arm) in seen:
                raise ValueError("Unexpected or duplicate diagnostic record")
            seen.add((shot, arm))
            row, col = positions[shot], COLUMNS[arm]
            if outcome != outcomes[row, col]:
                raise ValueError("Stage diagnostic disagrees with the matched outcome")
            stages = record["stages"]
            expected = list(range(INITIAL_SWEEPS + 1, int(iterations[row, col]) + 1, STAGE_SWEEPS))
            if [stage["sweep"] for stage in stages] != expected:
                raise ValueError("Stage diagnostics do not match the executed stage boundaries")
            previous_variables = previous_checks = 0
            for stage in stages:
                values = tuple(stage[field] for field in STAGE_FIELDS)
                if any(type(value) is not int or value < 0 for value in values):
                    raise ValueError("Stage diagnostic counters must be nonnegative integers")
                variables, checks, new_variables, new_checks, layers, max_per_layer = values
                if not (
                    previous_variables <= variables <= self.variables
                    and previous_checks <= checks <= self.checks
                    and new_variables == variables - previous_variables
                    and new_checks == checks - previous_checks
                    and layers <= checks
                    and max_per_layer <= checks
                    and bool(checks) == bool(layers) == bool(max_per_layer)
                ):
                    raise ValueError("Inconsistent cumulative active-region or layer diagnostic")
                previous_variables, previous_checks = variables, checks
                total = self.totals[arm, OUTCOMES[outcome], stage["sweep"]]
                total["sampled_shots"] += 1
                total.update(dict(zip(STAGE_FIELDS[:-1], values[:-1])))
                total["sum_max_checks_per_layer"] += max_per_layer
                total["max_checks_per_layer"] = max(total["max_checks_per_layer"], max_per_layer)
                total["empty_active_stages"] += checks == 0
                if layers:
                    total["nonempty_active_stages"] += 1
                    total["sum_stage_mean_checks_per_layer"] += checks / layers

    def rows(self):
        for (arm, outcome, sweep), totals in sorted(self.totals.items()):
            n = totals["sampled_shots"]
            yield {
                "decoder": arm, "outcome": outcome, "stage_first_sweep": sweep, **totals,
                "mean_error_prone_variables": totals["error_prone_variables"] / n,
                "mean_active_checks": totals["active_checks"] / n,
                "mean_error_prone_variable_fraction": totals["error_prone_variables"] / (n * self.variables),
                "mean_active_check_fraction": totals["active_checks"] / (n * self.checks),
                "mean_new_error_prone_variables": totals["new_error_prone_variables"] / n,
                "mean_new_active_checks": totals["new_active_checks"] / n,
                "mean_nonempty_layers": totals["nonempty_layers"] / n,
                "mean_checks_per_nonempty_layer": fraction(
                    totals["sum_stage_mean_checks_per_layer"], totals["nonempty_active_stages"]
                ),
                "mean_max_checks_per_layer": totals["sum_max_checks_per_layer"] / n,
                "empty_active_fraction": totals["empty_active_stages"] / n,
            }


def read_timing(run, shots):
    path = run / "timing.npz"
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        timing = dict(data)
    ids, iterations, cpu = (timing[key] for key in ("shot_id", "iterations", "cpu_ns"))
    validate_ids(ids, shots, path)
    shape = (ids.size, len(ARMS))
    if cpu.shape != shape or not np.isfinite(cpu).all() or (cpu < 0).any():
        raise ValueError("Invalid uninstrumented CPU times")
    if (
        iterations.shape != shape or iterations.dtype.kind not in "ui"
        or (iterations < 1).any() or (iterations > MAX_SWEEPS).any()
    ):
        raise ValueError("Invalid timing iterations")
    if "schedule_cpu_ns" in timing:
        schedule = timing["schedule_cpu_ns"]
        if schedule.shape != shape or np.isinf(schedule).any() or (schedule < 0).any():
            raise ValueError("Invalid instrumented schedule times")
    return timing


def timing_rows(timing):
    if timing is None:
        return []
    rows = []
    for col, arm in enumerate(ARMS):
        sample = timing["cpu_ns"][:, col]
        sweeps = int(timing["iterations"][:, col].sum())
        row = {
            "decoder": arm, "timed_shots": sample.size, "executed_sweeps": sweeps,
            "mean_cpu_ns_per_shot": sample.mean(),
            "median_cpu_ns_per_shot": np.median(sample),
            "p99_cpu_ns_per_shot": np.percentile(sample, 99),
            "p99p9_cpu_ns_per_shot": np.percentile(sample, 99.9),
            "mean_cpu_ns_per_sweep": sample.sum() / sweeps,
        }
        if "schedule_cpu_ns" in timing:
            phases = timing["schedule_cpu_ns"][:, col]
            measured = np.isfinite(phases)
            continuation = measured & (timing["iterations"][:, col] > INITIAL_SWEEPS)
            row.update(
                shots_with_schedule_cpu_ns=int(measured.sum()),
                mean_schedule_cpu_ns_per_shot=fraction(phases[measured].sum(), measured.sum()),
                mean_schedule_cpu_ns_per_sweep=fraction(
                    phases[measured].sum(), timing["iterations"][measured, col].sum()
                ),
                continuation_shots_with_schedule_cpu_ns=int(continuation.sum()),
                mean_schedule_cpu_ns_per_continuation_shot=fraction(
                    phases[continuation].sum(), continuation.sum()
                ),
            )
        rows.append(row)
    return rows


def budget_outcomes(iterations, outcome, budget):
    return np.where(iterations <= budget, outcome, np.uint8(2))


def add_pair(matrix, candidate, reference):
    matrix += np.bincount((reference * 3 + candidate).astype(np.int64), minlength=9).reshape(3, 3)


def shared_prefix_mask(iterations, outcome):
    early = (iterations <= INITIAL_SWEEPS) & (outcome != 2)
    for start, stop in ((0, len(SCHEDULES)), (len(SCHEDULES), len(ARMS))):
        if not np.all(early[:, start:stop] == early[:, start, None]):
            raise ValueError("Initial convergence differs within a common-prefix family")
        choose = early[:, start]
        for values in (iterations, outcome):
            if not np.all(values[choose, start:stop] == values[choose, start, None]):
                raise ValueError("Initial stopping sweep or outcome differs within a common-prefix family")
    return ~early, ~early[:, 0] & ~early[:, len(SCHEDULES)]


def take_counts(histogram, budget):
    correct, wrong = histogram[:2, :budget + 1].sum(axis=1)
    return int(correct), int(wrong), int(histogram.sum() - correct - wrong)


def outcome_fields(correct, wrong, remaining):
    shots = correct + wrong + remaining
    events = (
        ("correct_convergence", correct), ("wrong_logical_convergence", wrong),
        ("non_convergence", remaining), ("total_failure", wrong + remaining),
    )
    return {
        key: value for name, count in events
        for key, value in {f"{name}_count": count, **rate_fields(name, count, shots)}.items()
    }


def make_metric_tables(hist, own, common, depth, checks, shots, rate):
    summary, budgets, conditional, stage_counts = [], [], [], []
    iteration_index = np.arange(BASELINE_CAP + 1)
    depth_index = np.arange(depth.shape[1])
    for col, arm in enumerate(DECODERS):
        cap = BASELINE_CAP if arm == BASELINE else MAX_SWEEPS
        correct, wrong, remaining = take_counts(hist[col], cap)
        iteration_hist = hist[col].sum(axis=0)
        iteration_total = int(iteration_hist @ iteration_index)
        labels = {"decoder": arm, "physical_error_rate": rate, "shots": shots}
        row = {
            **labels, "native_sweep_budget": cap, **outcome_fields(correct, wrong, remaining),
            **rate_fields("conditional_wrong", wrong, correct + wrong),
            **rate_fields("convergence", correct + wrong, shots),
            "mean_iterations": iteration_total / shots,
            "median_iterations": histogram_percentile(iteration_hist, 50),
            "p90_iterations": histogram_percentile(iteration_hist, 90),
            "p99_iterations": histogram_percentile(iteration_hist, 99),
            "p99p9_iterations": histogram_percentile(iteration_hist, 99.9),
            "mean_correct_iterations": fraction(int(hist[col, 0] @ iteration_index), correct),
            "counts_require_hypothetical_fallback": remaining,
        }
        if arm != BASELINE:
            row.update(
                total_check_updates=checks * iteration_total,
                mean_check_updates=checks * iteration_total / shots,
                mean_dependency_depth=int(depth[col] @ depth_index) / shots,
                median_dependency_depth=histogram_percentile(depth[col], 50),
                p99_dependency_depth=histogram_percentile(depth[col], 99),
                p99p9_dependency_depth=histogram_percentile(depth[col], 99.9),
            )
            starts = (1, *range(INITIAL_SWEEPS + 1, MAX_SWEEPS + 1, STAGE_SWEEPS))
            for start, stop in zip(starts, (*starts[1:], MAX_SWEEPS + 1)):
                stage_counts.append({
                    **labels, "stage_first_sweep": start, "stage_last_sweep": stop - 1,
                    "correct_convergence_count": int(hist[col, 0, start:stop].sum()),
                    "wrong_logical_convergence_count": int(hist[col, 1, start:stop].sum()),
                })
        summary.append(row)
        for budget in BUDGETS:
            counts = take_counts(hist[col], budget)
            budgets.append({
                **labels, "iteration_budget": budget, **outcome_fields(*counts),
                "hypothetical_fallback_fraction": counts[2] / shots,
            })
            if arm != BASELINE:
                for criterion, subset in (
                    ("own_initial_failure", own[col]), ("common_initial_failure", common[col])
                ):
                    outcomes = take_counts(subset, budget)
                    conditional.append({
                        **labels, "iteration_budget": budget, "cohort": criterion,
                        "eligible_shots": sum(outcomes), **outcome_fields(*outcomes),
                    })
    return summary, budgets, conditional, stage_counts


def paired_tables(groups, rate, shots):
    transitions, tests = [], []
    for family, budget, comparisons, matrices in groups:
        for (candidate, reference), pair in zip(comparisons, matrices):
            labels = {
                "family": family, "iteration_budget": budget, "candidate": candidate,
                "reference": reference, "physical_error_rate": rate, "shots": shots,
            }
            for i, ref_outcome in enumerate(OUTCOMES):
                for j, cand_outcome in enumerate(OUTCOMES):
                    transitions.append({
                        **labels, "reference_outcome": ref_outcome, "candidate_outcome": cand_outcome,
                        "count": int(pair[i, j]),
                    })
            for metric, indices in (
                ("non_convergence", (2,)),
                ("wrong_logical_convergence", (1,)),
                ("total_failure", (1, 2)),
            ):
                other = tuple(i for i in range(3) if i not in indices)
                ref_only = int(pair[np.ix_(indices, other)].sum())
                cand_only = int(pair[np.ix_(other, indices)].sum())
                ref_events, cand_events = int(pair[list(indices), :].sum()), int(pair[:, list(indices)].sum())
                delta = ref_events - cand_events
                discordant = ref_only + cand_only
                tests.append({
                    **labels, "metric": metric, "reference_events": ref_events,
                    "candidate_events": cand_events, "reference_only_events": ref_only,
                    "candidate_only_events": cand_only, "absolute_event_improvement": delta,
                    "absolute_rate_improvement": delta / shots,
                    "relative_rate_improvement": fraction(delta, ref_events),
                    "mcnemar_exact_p": binomtest(ref_only, discordant).pvalue if discordant else 1.0,
                })
    families = defaultdict(list)
    for row in tests:
        families[row["family"], row["iteration_budget"], row["metric"]].append(row)
    for rows in families.values():
        for row, value in zip(rows, holm([row["mcnemar_exact_p"] for row in rows])):
            row.update(holm_adjusted_p=value, holm_family_size=len(rows))
    return transitions, tests


def aggregate(run):
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    shots, rate, checks, variables = (
        manifest[key] for key in ("shots", "physical_error_rate", "checks", "variables")
    )
    if any(type(n) is not int or n < 1 for n in (shots, checks, variables)):
        raise ValueError("The manifest requires positive integer shot, check and variable counts")
    if tuple(manifest["decoders"]) != ARMS:
        raise ValueError("Decoder order differs from the adaptive-schedule run format")
    reference_hash = manifest.get("baseline_sha256")
    if reference_hash is not None and reference_hash != digest(run / "baseline.npz"):
        raise ValueError("Historical baseline checkpoint differs from the run manifest")
    base_sweeps, base_outcome = read_baseline(run, shots)
    hist = np.zeros((len(DECODERS), 3, BASELINE_CAP + 1), dtype=np.int64)
    own = np.zeros((len(ARMS), 3, MAX_SWEEPS + 1), dtype=np.int64)
    common = np.zeros_like(own)
    depth = np.zeros((len(ARMS), checks * MAX_SWEEPS + 1), dtype=np.int64)
    groups = [
        (family, budget, comparisons, np.zeros((len(comparisons), 3, 3), dtype=np.int64))
        for family, budget, comparisons in comparison_groups()
    ]
    timing = read_timing(run, shots)
    seen = np.zeros(shots, dtype=bool)
    timing_by_id = {} if timing is None else {int(shot): i for i, shot in enumerate(timing["shot_id"])}
    diagnostics = StageDiagnostics(variables, checks)
    files = sorted((run / "shards").glob("*/*.npz"))
    for path in files:
        with np.load(path, allow_pickle=False) as part:
            ids, sweeps, outcome, groups_executed = (
                part[key] for key in ("shot_id", "iterations", "outcome", "depth")
            )
            validate_ids(ids, shots, path)
            ids = ids.astype(np.intp, copy=False)
            if seen[ids].any():
                raise ValueError(f"{path}: duplicate shot ID across checkpoints")
            seen[ids] = True
            shape = (ids.size, len(ARMS))
            validate_results(sweeps, outcome, shape, MAX_SWEEPS, path)
            if "convergence_stage" in part:
                expected = np.where(
                    outcome == 2, 0, np.where(
                        sweeps <= INITIAL_SWEEPS, 1,
                        2 + (sweeps.astype(np.int64) - INITIAL_SWEEPS - 1) // STAGE_SWEEPS,
                    ),
                )
                if not np.array_equal(part["convergence_stage"], expected):
                    raise ValueError(f"{path}: convergence stage disagrees with the stopping sweep")
            if groups_executed.shape != shape or groups_executed.dtype.kind not in "ui":
                raise ValueError(f"{path}: invalid dependency depth array")
            if (groups_executed < sweeps).any() or (groups_executed > checks * sweeps.astype(np.int64)).any():
                raise ValueError(f"{path}: impossible idealized dependency depth")
            if "diagnostics_json" in part:
                diagnostics.add(json.loads(part["diagnostics_json"].item()), ids, sweeps, outcome)
        for row, shot in enumerate(ids):
            time_row = timing_by_id.get(int(shot))
            if time_row is not None and not np.array_equal(timing["iterations"][time_row], sweeps[row]):
                raise ValueError(f"Timing replay used a different stopping sweep for shot {shot}")
        initial_failure, common_failure = shared_prefix_mask(sweeps, outcome)
        for col in range(len(ARMS)):
            for category in range(3):
                matches = outcome[:, col] == category
                for target, eligible in (
                    (hist, matches), (own, matches & initial_failure[:, col]),
                    (common, matches & common_failure),
                ):
                    target[col, category, :MAX_SWEEPS + 1] += np.bincount(
                        sweeps[eligible, col], minlength=MAX_SWEEPS + 1
                    )
            values, counts = np.unique(groups_executed[:, col], return_counts=True)
            depth[col, values] += counts
        for category in range(3):
            hist[-1, category] += np.bincount(
                base_sweeps[ids[base_outcome[ids] == category]], minlength=BASELINE_CAP + 1
            )
        paired_sweeps = np.column_stack((sweeps, base_sweeps[ids]))
        paired_outcome = np.column_stack((outcome, base_outcome[ids])).astype(np.uint8, copy=False)
        for _, budget, comparisons, matrices in groups:
            at_budget = budget_outcomes(paired_sweeps, paired_outcome, budget)
            for (candidate, reference), matrix in zip(comparisons, matrices):
                add_pair(matrix, at_budget[:, COLUMNS[candidate]], at_budget[:, COLUMNS[reference]])
    if not seen.all():
        raise ValueError(f"Incomplete checkpoint coverage: verified {int(seen.sum())} of {shots} unique shot IDs")
    summary, finite, conditional, stages = make_metric_tables(hist, own, common, depth, checks, shots, rate)
    transitions, tests = paired_tables(groups, rate, shots)
    return {
        "summary.csv": summary,
        "finite_budget_metrics.csv": finite,
        "conditional_after_60.csv": conditional,
        "convergence_by_stage.csv": stages,
        "active_region.csv": list(diagnostics.rows()),
        "paired_transitions.csv": transitions,
        "paired_mcnemar.csv": tests,
        "timing.csv": timing_rows(timing),
    }, manifest, len(files)


class ReportPlots:
    """Render compact, consistent panels from the exported tables."""

    probability_metrics = (
        ("non_convergence", "Non-convergence"),
        ("wrong_logical_convergence", "Wrong logical convergence"),
        ("total_failure", "Total failure"),
    )
    schedule_colors = ("#308094", "#2865A8", "#52A040", "#C75025", "#8C508D", "#B88519")
    schedule_markers = ("o", "s", "v", "^", "D", "P")

    def __init__(self, report):
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages
        from matplotlib.colors import SymLogNorm
        import rsmf

        self.report = report
        self.plt = plt
        self.pages = PdfPages
        self.normalizer = SymLogNorm
        self.formatter = rsmf.setup(r"\documentclass[twocolumn,10pt]{revtex4-2}")
        plt.switch_backend("Agg")
        plt.rcParams.update({"text.usetex": False, "pdf.fonttype": 42})
        self.summary = self.read("summary.csv")
        self.finite = self.index(self.read("finite_budget_metrics.csv"), "decoder")
        self.shots = int(self.summary[0]["shots"])

    @staticmethod
    def index(rows, key):
        by_group = defaultdict(list)
        for row in rows:
            by_group[row[key]].append(row)
        return by_group

    def read(self, name):
        with (self.report / name).open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    def figure(self, rows, cols, aspect, **kwargs):
        figure = self.formatter.figure(wide=True, aspect_ratio=aspect)
        figure.set_layout_engine("constrained")
        return figure, figure.subplots(rows, cols, squeeze=False, **kwargs)

    def save(self, figure, path):
        figure.savefig(path, bbox_inches="tight")
        self.plt.close(figure)

    def page(self, pages, figure):
        pages.savefig(figure, bbox_inches="tight")
        self.plt.close(figure)

    def style(self, arm):
        if arm == BASELINE:
            return {"color": "#4A4A4A", "marker": "x", "linestyle": ":"}
        if arm == "PDM-INIT-LL-LS":
            return {"color": "#151515", "marker": "*", "linestyle": "-."}
        idx = COLUMNS[arm] % len(SCHEDULES)
        return {
            "color": self.schedule_colors[idx], "marker": self.schedule_markers[idx],
            "linestyle": "--" if arm.startswith("MS-") else "-",
        }

    def curve(self, ax, rows, arm, metric, x="iteration_budget", **kwargs):
        plotted = [(float(row[x]), float(row[metric])) for row in rows if row[metric]]
        if plotted:
            ax.plot(
                *zip(*plotted), label=arm, **self.style(arm), markersize=2.4,
                linewidth=1.05, **kwargs,
            )

    def rates_axis(self, ax, *, log=True):
        if log:
            ax.set_yscale("symlog", linthresh=1 / self.shots)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.25)

    @staticmethod
    def budget_axis(ax):
        ax.set_xscale("log")
        ax.set_xticks((20, 60, 120, 240, 600), ("20", "60", "120", "240", "600"))
        ax.minorticks_off()
        ax.set_xlabel("Sweep budget")

    @staticmethod
    def legend(figure, axes, ncol):
        handles = {}
        for ax in axes:
            artists, labels = ax.get_legend_handles_labels()
            handles.update(zip(labels, artists))
        if handles:
            figure.legend(
                list(handles.values()), list(handles), loc="outside lower center",
                ncol=ncol, frameon=False, fontsize="small",
            )

    def finite_budget(self):
        figure, panels = self.figure(2, 3, 0.87, sharex=True)
        for row, (heading, group) in enumerate((
            ("MS", (*ARMS[:6], BASELINE)), ("PDM", (*ARMS[6:], BASELINE)),
        )):
            for col, (name, title) in enumerate(self.probability_metrics):
                ax = panels[row, col]
                for arm in group:
                    self.curve(ax, self.finite[arm], arm, f"{name}_rate")
                self.rates_axis(ax)
                if row == 0:
                    ax.set_title(title)
                else:
                    self.budget_axis(ax)
                if col == 0:
                    ax.set_ylabel(f"{heading} probability")
        self.legend(figure, panels[:, 0], 5)
        self.save(figure, self.report / "finite_budget.pdf")

    def conditional(self):
        rows = self.index(self.read("conditional_after_60.csv"), "cohort")
        with self.pages(self.report / "conditional_after_60.pdf") as pages:
            for name, heading in (
                ("own_initial_failure", "Unresolved in the decoder's first 60 sweeps"),
                ("common_initial_failure", "Unresolved in both initial phases"),
            ):
                figure, panels = self.figure(2, 3, 0.9, sharex=True)
                figure.suptitle(heading)
                data = self.index(rows[name], "decoder")
                for row, (family, arm_set) in enumerate((("MS", ARMS[:6]), ("PDM", ARMS[6:]))):
                    for col, (metric, title) in enumerate((
                        ("correct_convergence", "Correct convergence"),
                        self.probability_metrics[1],
                        self.probability_metrics[0],
                    )):
                        ax = panels[row, col]
                        for arm in arm_set:
                            self.curve(ax, data[arm], arm, f"{metric}_rate")
                        self.rates_axis(ax, log=False)
                        if row == 0:
                            ax.set_title(title)
                        else:
                            self.budget_axis(ax)
                        if col == 0:
                            ax.set_ylabel(f"{family} conditional\nprobability")
                self.legend(figure, panels[:, 0], 5)
                self.page(pages, figure)

    def failure_modes(self):
        figure, panels = self.figure(1, 3, 0.82, sharey=True)
        for ax, (metric, title) in zip(panels[0], self.probability_metrics):
            for i, arm in enumerate(DECODERS):
                row = self.finite[arm][-1]
                value = float(row[f"{metric}_rate"])
                low = float(row[f"{metric}_ci_low"])
                high = float(row[f"{metric}_ci_high"])
                ax.errorbar(
                    value, i, xerr=[[value - low], [high - value]], capsize=2,
                    marker="o", markersize=2.8, color=self.style(arm)["color"],
                )
            ax.set_title(title)
            ax.set_xlabel("Probability")
            ax.set_xlim(left=0)
            ax.grid(axis="x", alpha=0.25)
        panels[0, 0].set_yticks(range(len(DECODERS)), DECODERS)
        panels[0, 0].invert_yaxis()
        self.save(figure, self.report / "failure_modes_600.pdf")

    def runtime_and_depth(self):
        timing = {row["decoder"]: row for row in self.read("timing.csv")}
        with self.pages(self.report / "runtime_and_depth.pdf") as pages:
            if timing:
                figure, panels = self.figure(1, 2, 0.73, sharey=True)
                ax, schedule = panels[0]
                for i, arm in enumerate(ARMS):
                    row = timing[arm]
                    for metric, mark, label in (
                        ("mean", "D", "Mean"), ("median", "o", "Median"),
                        ("p99", "^", "P99"), ("p99p9", "+", "P99.9"),
                    ):
                        ax.plot(
                            float(row[f"{metric}_cpu_ns_per_shot"]) / 1e6, i,
                            color=self.style(arm)["color"], marker=mark, markersize=3,
                            linestyle="none", label=label if i == 0 else None,
                        )
                    measured = row.get("mean_schedule_cpu_ns_per_shot")
                    if measured:
                        schedule.plot(
                            float(measured) / 1e6, i, marker="o", markersize=3,
                            color=self.style(arm)["color"],
                        )
                if any(float(row["median_cpu_ns_per_shot"]) > 0 for row in timing.values()):
                    ax.set_xscale("log")
                ax.set_title("Standalone decoding")
                ax.set_xlabel("CPU time per shot (ms)")
                ax.set_yticks(range(len(ARMS)), ARMS)
                ax.invert_yaxis()
                ax.grid(axis="x", alpha=0.25)
                schedule.set_title("Schedule construction and order")
                schedule.set_xlabel("Mean CPU time per shot (ms)")
                schedule.set_xlim(left=0)
                schedule.grid(axis="x", alpha=0.25)
                self.legend(figure, (ax,), 4)
                self.page(pages, figure)

            figure, panels = self.figure(1, 2, 0.65)
            ax, tail = panels[0]
            for i, row in enumerate(self.summary[:-1]):
                arm = row["decoder"]
                color = self.style(arm)["color"]
                ax.plot(
                    float(row["mean_dependency_depth"]), float(row["total_failure_rate"]),
                    label=arm, marker=self.style(arm)["marker"], color=color,
                    markersize=3, linestyle="none",
                )
                for k, marker, label in (
                    ("median", "o", "Median"), ("p99", "^", "P99"), ("p99p9", "+", "P99.9")
                ):
                    tail.plot(
                        float(row[f"{k}_dependency_depth"]), i, marker=marker, markersize=3,
                        color=color, linestyle="none", label=label if i == 0 else None,
                    )
            self.rates_axis(ax)
            ax.set_xscale("log")
            ax.set_xlabel("Mean sequential update groups")
            ax.set_ylabel("Failure probability at 600 sweeps")
            tail.set_xscale("log")
            tail.set_xlabel("Sequential update groups")
            tail.set_yticks(range(len(ARMS)), ARMS)
            tail.invert_yaxis()
            tail.legend(loc="best", fontsize="x-small", frameon=False, ncol=3)
            tail.grid(axis="x", alpha=0.25)
            self.legend(figure, (ax,), 5)
            self.page(pages, figure)

    def active_region(self):
        data = self.index(self.read("active_region.csv"), "outcome")
        if not data:
            return
        figure, panels = self.figure(3, 2, 1.04, sharex=True)
        for row, (outcome, title) in enumerate(zip(
            OUTCOMES, ("Correctly converged", "Wrongly converged", "Not converged")
        )):
            by_arm = self.index(data[outcome], "decoder")
            for col, (name, heading) in enumerate((
                ("mean_error_prone_variable_fraction", "Cumulative error-prone variables"),
                ("mean_active_check_fraction", "Active checks"),
            )):
                ax = panels[row, col]
                for arm in LOCAL_ARMS:
                    self.curve(ax, by_arm[arm], arm, name, x="stage_first_sweep")
                self.rates_axis(ax, log=False)
                ax.set_xlim(60, MAX_SWEEPS)
                if row == 0:
                    ax.set_title(heading)
                if row == len(OUTCOMES) - 1:
                    ax.set_xlabel("First sweep of stage")
                if col == 0:
                    ax.set_ylabel(f"{title}\nMean fraction")
        self.legend(figure, panels[:, 0], 4)
        self.save(figure, self.report / "active_region.pdf")

    def schedule_and_memory(self):
        with self.pages(self.report / "schedule_and_memory.pdf") as pages:
            figure, panels = self.figure(2, 2, 0.86, sharex=True)
            for row, family in enumerate(("MS", "PDM")):
                for col, (a, b, title) in enumerate((
                    ("LL", "GL", "Local and global layered"),
                    ("LS", "GS", "Local and global serial"),
                )):
                    ax = panels[row, col]
                    for arm in (f"{family}-{a}", f"{family}-{b}"):
                        self.curve(ax, self.finite[arm], arm, "total_failure_rate")
                    self.rates_axis(ax)
                    ax.legend(fontsize="small", frameon=False)
                    if row == 0:
                        ax.set_title(title)
                    else:
                        self.budget_axis(ax)
                    if col == 0:
                        ax.set_ylabel(f"{family} failure probability")
            self.page(pages, figure)

            figure, panels = self.figure(2, 3, 0.9, sharex=True)
            for ax, schedule in zip(panels.flat, SCHEDULES):
                for arm in (f"MS-{schedule}", f"PDM-{schedule}"):
                    self.curve(ax, self.finite[arm], arm, "total_failure_rate")
                if schedule == "LL-LS":
                    self.curve(ax, self.finite["PDM-INIT-LL-LS"], "PDM-INIT-LL-LS", "total_failure_rate")
                self.rates_axis(ax)
                self.budget_axis(ax)
                ax.set_title(schedule)
                ax.legend(fontsize="x-small", frameon=False)
            panels[0, 0].set_ylabel("Failure probability")
            panels[1, 0].set_ylabel("Failure probability")
            self.page(pages, figure)

    def paired(self):
        records = self.read("paired_transitions.csv")
        at_cap = self.index(
            [row for row in records if int(row["iteration_budget"]) == MAX_SWEEPS], "family"
        )
        normalization = self.normalizer(linthresh=1, vmin=0, vmax=self.shots)
        captions = ("Correct", "Wrong", "Unconv.")
        with self.pages(self.report / "paired_transitions.pdf") as pages:
            for family, heading in (
                ("ms_schedules", "Schedule comparisons within MS"),
                ("pdm_schedules", "Schedule comparisons within PDM"),
                ("memory", "Memory and initial-memory comparisons"),
                ("relay_baseline", "Relay-BP-1 comparison at 600 sweeps"),
            ):
                tables = defaultdict(list)
                for row in at_cap[family]:
                    tables[row["candidate"], row["reference"]].append(int(row["count"]))
                pairs = list(tables)
                for offset in range(0, len(pairs), 9):
                    displayed = pairs[offset:offset + 9]
                    rows = (len(displayed) + 2) // 3
                    figure, panels = self.figure(rows, 3, 0.45 * rows)
                    figure.suptitle(heading)
                    for ax, (candidate, reference) in zip(panels.flat, displayed):
                        counts = np.array(tables[candidate, reference]).reshape(3, 3)
                        image = ax.imshow(counts, norm=normalization, cmap="Blues")
                        for i in range(3):
                            for j in range(3):
                                ax.text(
                                    j, i, f"{counts[i, j]:,}", va="center", ha="center",
                                    fontsize="small",
                                    color="white" if normalization(counts[i, j]) > 0.65 else "black",
                                )
                        ax.set_title(f"{candidate}\nvs. {reference}", fontsize="small")
                        ax.set_xticks(range(3), captions, fontsize="x-small")
                        ax.set_yticks(range(3), captions, fontsize="x-small")
                    for ax in list(panels.flat)[len(displayed):]:
                        ax.axis("off")
                    figure.supylabel("Reference outcome")
                    figure.supxlabel("Candidate outcome")
                    figure.colorbar(image, ax=panels, label="Shot count", shrink=0.75)
                    self.page(pages, figure)

    def render(self):
        self.finite_budget()
        self.conditional()
        self.failure_modes()
        self.runtime_and_depth()
        self.active_region()
        self.schedule_and_memory()
        self.paired()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Production checkpoint directory")
    parser.add_argument("report", type=Path, help="Output directory for CSV reports and PDF figures")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--no-plots", action="store_true", help="Only write the aggregate tables")
    mode.add_argument("--plot-only", action="store_true", help="Plot from existing tables")
    args = parser.parse_args(argv)
    if not args.plot_only:
        tables, run, chunks = aggregate(args.run)
        args.report.mkdir(parents=True, exist_ok=True)
        for name, rows in tables.items():
            write_csv(args.report / name, rows)
        receipt = {
            "manifest": run, "shots_verified": run["shots"], "chunks_verified": chunks,
            "analysis_source_sha256": digest(Path(__file__)),
            "previous_analysis_helpers_sha256": digest(_previous_source),
            "run_manifest_sha256": digest(args.run / "manifest.json"),
            "historical_baseline_sha256": digest(args.run / "baseline.npz"),
            "timing_sha256": digest(args.run / "timing.npz") if tables["timing.csv"] else None,
            "rate_intervals": "Wilson score, 95%",
            "holm_correction": "Within each comparison family, metric and iteration budget",
            "paired_matrix_axes": "Reference outcome rows and candidate outcome columns",
            "conditional_cohorts": {
                "own_initial_failure": "Shots unresolved at sweep 60 by the decoder's initial family",
                "common_initial_failure": "Shots unresolved at sweep 60 by both MS and PDM prefixes",
            },
            "statistics": {
                "dependency_depth": "Total idealized sequential update groups per shot",
                "hypothetical_fallback_fraction": "Fraction unresolved at the stated sweep budget",
                "active_regions": "Sampled stage records grouped by final shot outcome",
                "cpu": "Uninstrumented standalone process CPU time (includes call overhead)",
                "schedule_cpu": "Instrumented schedule construction and randomization; "
                                "zero additional schedule work for flooding-only shots",
            },
            "analysis_versions": {"numpy": np.__version__, "scipy": scipy.__version__},
        }
        (args.report / "analysis_manifest.json").write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    if not args.no_plots:
        ReportPlots(args.report).render()


if __name__ == "__main__":
    main()
