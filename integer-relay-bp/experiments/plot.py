"""Render Experiment A and B figures from a completed or explicitly partial report."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METRICS = {
    "failure": "Total decoding failure",
    "wrong": "Wrong convergence",
    "nonconvergence": "Non-convergence",
}
MARKERS = ("o", "s", "D", "^", "P", "v", "x", "<", ">")
OUTCOME_LABELS = {
    "CORRECT_CONVERGENCE": "Correct", "WRONG_CONVERGENCE": "Wrong", "NON_CONVERGENCE": "Unconverged",
}
PREFERRED_P = .0025


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def number(row, key):
    value = row.get(key)
    return float(value) if value not in (None, "") else math.nan


def groups(rows, key):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row[key]].append(row)
    return grouped


def closest_p(rows):
    ps = sorted({p for row in rows if math.isfinite(p := number(row, "physical_error_rate"))})
    return min(ps, key=lambda value: abs(value - PREFERRED_P)) if ps else math.nan


def at_p(rows, p):
    return [row for row in rows if number(row, "physical_error_rate") == p]


def format_p(value):
    return f"{100 * value:.2f}%"


def usable_point(row):
    return number(row, "shots") > 0


class Figures:
    def __init__(self, output, family, tables):
        self.output = output
        self.family = family
        self.tables = tables
        self.selected = {
            row["configuration"] for row in tables["summary"] if family in row["family"].split(",")
        }
        self.rows = [row for row in tables["summary"] if row["configuration"] in self.selected]
        self.partial = any(row["run_complete"] != "True" for row in self.rows)
        self.ps = sorted({number(row, "physical_error_rate") for row in self.rows})
        self.style = {}
        labels = sorted({row["configuration"] for row in tables["summary"]}, key=str.casefold)
        palette_order = (*range(0, 20, 2), *range(1, 20, 2))
        for i, label in enumerate(labels):
            self.style[label] = (plt.cm.tab20(palette_order[i % 20]), MARKERS[i % len(MARKERS)])
        offsets = np.linspace(-.035, .035, len(self.selected)) if len(self.selected) > 1 else (0.,)
        self.p_dodge = dict(zip(sorted(self.selected), offsets))
        self.made = []
        self.missing = {}
        output.mkdir(parents=True, exist_ok=True)

    def data(self, name):
        return [row for row in self.tables[name] if row["configuration"] in self.selected]

    def new(self, title, shape=(1, 1), size=None):
        fig, axes = plt.subplots(
            *shape, figsize=size or (8.2, 4.6), squeeze=False, layout="constrained"
        )
        fig.suptitle(title + (" · partial coverage" if self.partial else ""),
                     x=.025, ha="left", fontsize=14, weight="bold")
        return fig, axes.ravel()

    def save(self, name, fig):
        for extension in ("pdf", "png"):
            fig.savefig(self.output / f"{name}.{extension}", dpi=170)
        plt.close(fig)
        self.made.append(name)

    def legend(self, fig, axes):
        entries = {}
        for ax in axes:
            handles, labels = ax.get_legend_handles_labels()
            entries.update(zip(labels, handles))
        if entries:
            fig.legend(entries.values(), entries.keys(), loc="outside lower center",
                       ncols=min(len(entries), 5), fontsize=7.8, frameon=False)

    def p_axis(self, ax):
        ax.set_xscale("log")
        ax.set_xticks(self.ps, [format_p(p) for p in self.ps])
        if len(self.ps) == 1:
            ax.set_xlim(self.ps[0] / 1.12, self.ps[0] * 1.12)
        ax.minorticks_off()
        ax.set_xlabel("Physical error rate")

    def probabilities(self, ax, rows, metric, x_key, label):
        data = sorted(rows, key=lambda r: number(r, x_key))
        xs = np.asarray([number(row, x_key) for row in data])
        probs = np.asarray([number(row, f"{metric}_rate") for row in data])
        lows = np.asarray([number(row, f"{metric}_low95") for row in data])
        highs = np.asarray([number(row, f"{metric}_high95") for row in data])
        if x_key == "physical_error_rate":
            xs *= math.exp(self.p_dodge[label])
        if not np.any(np.isfinite(probs)):
            return
        color, marker = self.style[label]
        measured = np.isfinite(probs) & (probs > 0)
        ax.plot(xs, np.where(measured, probs, np.nan), marker=marker, color=color,
                linewidth=1.35, markersize=4.2, label=label)
        if np.any(measured):
            ax.errorbar(xs[measured], probs[measured],
                        yerr=[np.maximum(0, probs[measured] - lows[measured]),
                              np.maximum(0, highs[measured] - probs[measured])],
                        fmt="none", color=color, alpha=.55, linewidth=.9, capsize=1.6)
        limit = np.isfinite(highs) & (probs == 0) & (highs > 0)
        if np.any(limit):
            ax.scatter(xs[limit], highs[limit], facecolor="none",
                       edgecolor=color, marker="v", s=24, linewidth=.9)
        ax.set_yscale("log")

    def rates(self):
        for metric, title in METRICS.items():
            if not any(usable_point(row) for row in self.rows):
                self.missing[metric + "_versus_physical_error_rate"] = "No completed shot records"
                continue
            fig, axes = self.new(title + " versus physical error rate", size=(8.5, 5.6))
            ax = axes[0]
            for label, values in groups(self.rows, "configuration").items():
                self.probabilities(ax, values, metric, "physical_error_rate", label)
            self.p_axis(ax)
            ax.set_ylabel("Probability per memory shot")
            ax.set_title("Exact 95% intervals · open triangles show zero-count upper limits · markers offset by arm",
                         loc="left", fontsize=8.5)
            self.legend(fig, axes)
            self.save(metric + "_versus_physical_error_rate", fig)

    def ratios(self):
        rows = [row for row in self.data("paired_comparisons")
                if row["metric"] == "failure" and row["family"] == self.family]
        if not rows:
            self.missing["failure_rate_ratios"] = "No overlapping matched shots"
            return
        specs = ("INT4-IBM", "FP-EXISTING", "FP-IBM", "FP-G8")
        fig, axes = self.new("Paired failure-rate ratios", (2, 2), (10.0, 7.9))
        for ax, ref in zip(axes, specs):
            ax.axhline(1, color="#69788a", linestyle="--", linewidth=1)
            ax.set_yscale("log")
            for label, values in groups([r for r in rows if r["reference"] == ref], "configuration").items():
                values.sort(key=lambda row: number(row, "physical_error_rate"))
                x = [number(row, "physical_error_rate") for row in values]
                ratio = np.asarray([number(row, "rate_ratio") for row in values])
                color, marker = self.style[label]
                valid = np.isfinite(ratio) & (ratio > 0)
                ax.plot(x, np.where(valid, ratio, np.nan), color=color, marker=marker,
                        markersize=4, linewidth=1.2, label=label)
                for p, y, row in zip(x, ratio, values):
                    lo, hi = (number(row, name) for name in ("ratio_low95", "ratio_high95"))
                    if math.isfinite(y) and y > 0 and lo > 0 and math.isfinite(hi):
                        ax.vlines(p, lo, hi, colors=[color], linewidth=.9, alpha=.6)
                    elif y == 0 and math.isfinite(hi) and hi > 0:
                        ax.scatter(p, hi, marker="v", s=20, color=color)
                    elif y == math.inf and math.isfinite(lo) and lo > 0:
                        ax.scatter(p, lo, marker="^", s=20, color=color)
            self.p_axis(ax)
            ax.set_title(f"Relative to {ref}", loc="left", fontsize=10)
            ax.set_ylabel("Candidate / reference")
        self.legend(fig, axes)
        self.save("failure_rate_ratios", fig)

    def scaling(self):
        rows = self.data("scaling_summary")
        if not rows:
            self.missing["effective_scaling_exponent"] = "Adjacent physical error rates are required"
            return
        fig, axes = self.new("Effective scaling over adjacent physical error rates", (1, 3), (12.6, 5.4))
        for ax, (metric, title) in zip(axes, METRICS.items()):
            for label, values in groups([r for r in rows if r["metric"] == metric], "configuration").items():
                values.sort(key=lambda row: number(row, "p_low"))
                color, marker = self.style[label]
                x = np.asarray([math.sqrt(number(row, "p_low") * number(row, "p_high"))
                                for row in values])
                exponent = np.asarray([number(row, "exponent") for row in values])
                ax.plot(x, exponent, color=color, marker=marker, linewidth=1.2,
                        markersize=4, label=label)
                for p, y, row in zip(x, exponent, values):
                    lo, hi = (number(row, name) for name in ("exponent_low95", "exponent_high95"))
                    if all(math.isfinite(v) for v in (y, lo, hi)):
                        ax.vlines(p, lo, hi, colors=[color], linewidth=.9, alpha=.6)
            centers = [math.sqrt(a * b) for a, b in zip(self.ps, self.ps[1:])]
            ax.set_xticks(centers, [format_p(p) for p in centers], rotation=30)
            ax.set_title(title, loc="left", fontsize=10)
            ax.set_xlabel("Geometric midpoint in p")
            ax.set_ylabel("Effective exponent")
        self.legend(fig, axes)
        self.save("effective_scaling_exponent", fig)

    def finite_budget(self):
        rows = self.data("finite_budget_summary")
        ps = sorted({number(r, "physical_error_rate") for r in rows if usable_point(r)})
        if not ps:
            self.missing["failure_versus_iteration_budget"] = "No completed shot records"
            return
        cols = min(3, len(ps))
        fig, axes = self.new("Total failure at finite iteration budgets", (math.ceil(len(ps) / cols), cols),
                             (4.5 * cols, 5.0 + 2.8 * (len(ps) > 3)))
        for ax, p in zip(axes, ps):
            for label, values in groups(at_p(rows, p), "configuration").items():
                self.probabilities(ax, values, "failure", "budget", label)
            ax.set_title(f"p = {format_p(p)}", loc="left", fontsize=10)
            ax.set_xscale("log")
            ax.set_xlabel("Iteration budget")
            ax.set_ylabel("Failure probability")
        for ax in list(axes)[len(ps):]:
            ax.set_visible(False)
        self.legend(fig, axes)
        self.save("failure_versus_iteration_budget", fig)

    def latency(self):
        if not any(usable_point(row) for row in self.rows):
            self.missing["mean_and_tail_iterations"] = "No completed shot records"
            return
        fig, axes = self.new("Mean and tail iteration counts", (1, 3), (12.4, 5.6))
        for ax, (metric, title) in zip(
            axes, (("mean", "Mean"), ("p99", "99th percentile"), ("p999", "99.9th percentile"))
        ):
            for label, values in groups(self.rows, "configuration").items():
                values.sort(key=lambda row: number(row, "physical_error_rate"))
                color, marker = self.style[label]
                ax.plot([number(row, "physical_error_rate") for row in values],
                        [number(row, f"iterations_{metric}") for row in values],
                        color=color, marker=marker, markersize=4, linewidth=1.2, label=label)
            self.p_axis(ax)
            ax.set_title(title, loc="left", fontsize=10)
            ax.set_yscale("symlog", linthresh=10)
            ax.set_ylabel("Iterations, all shots")
        self.legend(fig, axes)
        self.save("mean_and_tail_iterations", fig)

    def format_performance(self):
        names = ("failure_versus_message_bitwidth", "failure_versus_memory_alphabet",
                 "failure_versus_memory_coefficient_precision")
        p = closest_p([row for row in self.rows if usable_point(row)])
        summary = {row["configuration"]: row for row in at_p(self.rows, p) if usable_point(row)}
        formats = [row for row in at_p(self.data("hardware_formats"), p)
                   if row["configuration"] in summary and row["arithmetic"] == "integer"]
        definitions = (
            (names[0], "edge_message_bits", "Failure versus message width", "Bits per edge message",
             lambda r: r["memory_mode_count"] == "8" and "EXACT" not in r["configuration"]
             and r["memory_sampling"] == "discrete"),
            (names[1], "memory_mode_count", "Failure versus memory alphabet cardinality", "Subsequent-leg modes",
             lambda r: r["memory_subsequent_fractional_bits"] == "3"
             and r["memory_sampling"] == "discrete" and "EXACT" not in r["configuration"]),
            (names[2], "memory_subsequent_fractional_bits", "Failure versus memory coefficient precision",
             "Subsequent-leg coefficient fractional bits",
             lambda r: r["memory_sampling"] == "discrete" and number(r, "memory_mode_count") in (2, 4)),
        )
        for name, key, title, x_label, include in definitions:
            if (name == names[0]) != (self.family == "A"):
                continue
            candidates = [row for row in formats if include(row)]
            if len({row[key] for row in candidates}) < 2:
                self.missing[name] = "The available points contain fewer than two format levels"
                continue
            fig, axes = self.new(title)
            ax = axes[0]
            for row in candidates:
                label = row["configuration"]
                point = {**summary[label], key: row[key]}
                self.probabilities(ax, [point], "failure", key, label)
            ax.set_title(f"p = {format_p(p)} · exact 95% intervals", loc="left", fontsize=9)
            ax.set_xticks(sorted({number(r, key) for r in candidates}))
            ax.set_xlabel(x_label)
            ax.set_ylabel("Failure probability")
            self.legend(fig, axes)
            self.save(name, fig)

    def occupancy(self):
        rows = [row for row in self.data("quantization_diagnostics") if row["kind"] == "occupancy"]
        p = closest_p(rows)
        rows = [r for r in at_p(rows, p) if math.isfinite(number(r, "fraction"))]
        if not rows:
            self.missing["message_level_occupancy"] = "No sampled integer message diagnostics"
            return
        fig, axes = self.new("Sampled message-level occupancy", (2, 3), (12.8, 7.7))
        for ax, (direction, (outcome, title)) in zip(
            axes, ((direction, outcome) for direction in ("c2v", "v2c")
                   for outcome in OUTCOME_LABELS.items())
        ):
            matching = [row for row in rows if row["direction"] == direction and row["outcome"] == outcome]
            for label, values in groups(matching, "configuration").items():
                values.sort(key=lambda row: number(row, "level"))
                levels = np.asarray([number(row, "level") for row in values])
                probability = np.asarray([number(row, "fraction") for row in values])
                color, _ = self.style[label]
                ax.plot(levels, np.where(probability > 0, probability, np.nan),
                        color=color, linewidth=1.2, label=label)
            if matching:
                ax.set_yscale("log")
            ax.set_title(f"{direction.upper()} · {title}", loc="left", fontsize=9.5)
            ax.set_xlabel("Integer message value")
            ax.set_ylabel("Sample fraction")
        fig.text(.026, .926, f"p = {format_p(p)}", fontsize=8.5)
        self.legend(fig, axes)
        self.save("message_level_occupancy", fig)

    def saturation(self):
        rows = self.data("quantization_diagnostics")
        p = closest_p(rows)
        rows = [
            row for row in at_p(rows, p)
            if row["kind"] == "priors" or row.get("outcome") == "CORRECT_CONVERGENCE"
        ]
        if not rows:
            self.missing["prior_message_marginal_saturation"] = "No prior or message diagnostics"
            return
        categories = ("Prior clipped", "C2V at limit", "V2C at limit", "Stored marginal", "Effective prior")
        grouped = {}
        for label, subset in groups(rows, "configuration").items():
            values = {}
            for row in subset:
                if row["kind"] == "priors":
                    values[categories[0]] = next(
                        (v for key in ("prior_saturation_fraction", "prior_saturation_rate",
                                       "fraction_priors_saturated", "clipped_fraction") if math.isfinite(v := number(row, key))),
                        np.nan,
                    )
                if row["kind"] == "message_summary":
                    values[categories[1 if row["direction"] == "c2v" else 2]] = number(row, "at_limit_rate")
                if row["kind"] == "summary":
                    values[categories[3]] = number(row, "stored_marginal_saturation_rate")
                    values[categories[4]] = number(row, "effective_prior_saturation_rate")
            if values:
                grouped[label] = [values.get(category, np.nan) for category in categories]
        fig, axes = self.new("Saturation and message limit rates", size=(9.4, 5.8))
        ax = axes[0]
        x = np.arange(len(categories))
        width = .83 / max(len(grouped), 1)
        for index, (label, y) in enumerate(sorted(grouped.items())):
            color, _ = self.style[label]
            ax.bar(x + width * (index + .5 - len(grouped) / 2), y, width, color=color, label=label)
        ax.set_xticks(x, categories)
        ax.set_title(f"p = {format_p(p)} · sampled correct-convergence shots for edge and variable values",
                     loc="left", fontsize=8.8)
        ax.set_ylabel("Fraction recorded")
        self.legend(fig, axes)
        self.save("prior_message_marginal_saturation", fig)

    def hardware(self):
        rows = [row for row in self.data("hardware_formats") if row["arithmetic"] == "integer"]
        rows = sorted(at_p(rows, closest_p(rows)), key=lambda r: r["configuration"])
        if not rows:
            self.missing["logical_storage_and_arithmetic_widths"] = "No integer format reports"
            return
        fig, axes = self.new("Logical storage and arithmetic widths", (1, 2),
                             (11.4, max(4.4, .32 * len(rows) + 1.9)))
        labels = [row["configuration"] for row in rows]
        y = np.arange(len(rows))
        left = np.zeros(len(rows))
        for key, title, color in (
            ("v2c_logical_payload_bits", "V2C payload", "#36678e"),
            ("c2v_logical_payload_bits", "C2V payload", "#5896af"),
            ("prior_logical_storage_bits", "Priors", "#d9a84a"),
            ("marginal_logical_storage_bits", "Stored marginals", "#bc674f"),
            ("memory_mode_index_logical_storage_bits", "Mode index", "#77618d"),
        ):
            widths = np.asarray([number(row, key) / 1e3 for row in rows])
            axes[0].barh(y, widths, left=left, color=color, label=title)
            left += widths
        axes[0].set_xlabel("Conceptual kilobits")
        axes[0].set_yticks(y, labels, fontsize=8)
        axes[0].invert_yaxis()
        axes[0].legend(loc="lower right", fontsize=7, frameon=True)
        quantities = (("edge_message_bits", "Message"), ("accumulator_bits", "Marginal sum"),
                      ("extrinsic_subtraction_bits", "Extrinsic"), ("memory_accumulator_bits", "Memory sum"))
        matrix = np.asarray([[number(row, key) for key, _ in quantities] for row in rows])
        heat = axes[1].imshow(matrix, aspect="auto", cmap="Blues", vmin=0)
        for i, j in np.ndindex(matrix.shape):
            axes[1].text(j, i, f"{matrix[i, j]:.0f}", ha="center", va="center",
                         color="white" if matrix[i, j] > (.65 * matrix.max()) else "#16263c", fontsize=8)
        axes[1].set_yticks(y, labels, fontsize=8)
        axes[1].set_xticks(np.arange(len(quantities)), [title for _, title in quantities], rotation=28)
        fig.colorbar(heat, ax=axes[1], label="Bits")
        self.save("logical_storage_and_arithmetic_widths", fig)

    def runtime(self):
        times = self.data("runtime_summary")
        p = closest_p(times)
        selected = {row["configuration"]: row for row in reversed(at_p(times, p))}
        points = [row for row in at_p(self.rows, p)
                  if row["configuration"] in selected and usable_point(row)]
        if not points:
            self.missing["cpu_time_versus_failure"] = "No matching single-thread CPU timing sample"
            return
        fig, axes = self.new("CPU decoding time versus failure probability", size=(8.4, 5.2))
        ax = axes[0]
        for row in points:
            label = row["configuration"]
            self.probabilities(
                ax, [dict(row, mean_us=1e6 * number(selected[label], "mean_seconds"))],
                "failure", "mean_us", label,
            )
        ax.set_title(f"p = {format_p(p)} · release build, one decoding thread",
                     loc="left", fontsize=9)
        ax.set_xscale("log")
        ax.set_xlabel("Mean time per shot (µs)")
        ax.set_ylabel("Failure probability")
        self.legend(fig, axes)
        self.save("cpu_time_versus_failure", fig)

    def make(self):
        if self.rows:
            for function in (self.rates, self.ratios, self.scaling, self.finite_budget, self.latency,
                             self.format_performance, self.occupancy, self.saturation, self.hardware,
                             self.runtime):
                function()
        status = {"generated": self.made, "awaiting_data": self.missing, "partial_coverage": self.partial}
        (self.output / "figure_inventory.json").write_text(json.dumps(status, indent=2) + "\n")
        return status


def plot(input_dir, output):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.alpha": .20,
        "axes.axisbelow": True, "figure.dpi": 115,
    })
    tables = {
        name: read_csv(input_dir / f"{name}.csv") for name in (
            "summary", "paired_comparisons", "scaling_summary", "finite_budget_summary",
            "quantization_diagnostics", "hardware_formats", "runtime_summary",
        )
    }
    return {
        family: Figures(output / f"experiment_{family.lower()}", family, tables).make()
        for family in ("A", "B")
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(plot(args.input, args.output)))


if __name__ == "__main__":
    main()
