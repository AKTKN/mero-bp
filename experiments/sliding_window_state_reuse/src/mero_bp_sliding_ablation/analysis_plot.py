"""Readable scientific PDF/PNG figures generated from audited native counters."""

from __future__ import annotations

import shutil
import subprocess
from collections import Counter
from functools import lru_cache

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rsmf
from matplotlib.lines import Line2D

from .analysis import FAMILIES, MAIN_CONFIGURATION

FAMILY_LABELS = {"standard": "Min-sum", "prior_tilt": "PriorTilt", "relay": "Relay-BP"}
MODES = ("cold", "messages", "messages_global_clock", "full_state")
MODE_LABELS = ("Cold", "Messages", "Messages + clock", "Full state")
PALETTE = ("#20557B", "#994130", "#297050", "#694987")
LINE = ("-", "--", "-.", ":")
MODE_MARKERS = ("o", "s", "D", "^")
FAMILY_MARKERS = ("o", "s", "^")
MODE_FILL = ("full", "none", "left", "bottom")
PP = 100.0


@lru_cache(maxsize=1)
def formatter():
    return rsmf.setup(r"\documentclass[twocolumn,10pt]{revtex4-2}")


def figure(aspect, rows=1, cols=3, **kwargs):
    fig = formatter().figure(wide=True, aspect_ratio=aspect)
    axes = fig.subplots(rows, cols, squeeze=False, **kwargs)
    return fig, axes


def save(fig, directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.pdf"
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    renderer = shutil.which("pdftocairo")
    if renderer:
        subprocess.run(
            [renderer, "-png", "-singlefile", "-r", "180", str(path), str(path.with_suffix(""))],
            check=True,
        )
    else:
        fig.savefig(path.with_suffix(".png"), dpi=180)
    plt.close(fig)
    return [
        str(path.relative_to(directory.parent)),
        str(path.with_suffix(".png").relative_to(directory.parent)),
    ]


def style(i):
    return {"color": PALETTE[i], "linestyle": LINE[i], "linewidth": 0.9}


def mode_key(fig, y=0.925):
    fig.legend(
        [
            Line2D([], [], marker=MODE_MARKERS[k], markersize=3.4, **style(k))
            for k in range(len(MODES))
        ],
        MODE_LABELS,
        loc="upper center",
        bbox_to_anchor=(0.5, y),
        frameon=False,
        ncol=4,
    )


def arm_rows(points, stage):
    return {
        (row["decoder_family"], row["transfer_mode"]): row
        for row in points
        if row["stage"] == stage and row["configuration"] == MAIN_CONFIGURATION
    }


def work_error(directory, stage, data, points):
    items = arm_rows(points, stage)
    fig, axes = figure(0.51, cols=2)
    marks = [(fam, mode) for fam in FAMILIES for mode in MODES if (fam, mode) in items]
    for col, (metric, title) in enumerate(
        (("E", "Observable block error"), ("F", "Operational failure"))
    ):
        ax = axes[0, col]
        for family, mode in marks:
            row = items[family, mode]
            rate = row[metric + "_rate"]
            low, high = (row[metric + edge] for edge in ("_block_ci_low", "_block_ci_high"))
            x = row["mean_edge_outputs_per_extraction_round"] / 1000
            kw = {
                "color": PALETTE[MODES.index(mode)],
                "marker": FAMILY_MARKERS[FAMILIES.index(family)],
                "markersize": 4.3,
                "fillstyle": MODE_FILL[MODES.index(mode)],
                "linestyle": "none",
                "linewidth": 0.75,
                "capsize": 1.8,
            }
            if rate:
                ax.errorbar(x, rate, yerr=[[rate - low], [high - rate]], **kw)
            else:
                ax.errorbar(x, high, yerr=0.4 * high, uplims=True, **kw)
        ax.set(
            xlabel="Edge outputs per round (thousands)",
            ylabel="Block probability" if col == 0 else None,
        )
        ax.set_title(title)
        ax.set_yscale("log")
        ax.grid(axis="y", color="0.72", linewidth=0.45, alpha=0.6)
    families = [
        Line2D([], [], marker=marker, color="0.32", linestyle="none", markersize=4)
        for marker in FAMILY_MARKERS
    ]
    modes = [
        Line2D([], [], color=color, linestyle="none", marker="o", fillstyle=fill, markersize=5)
        for color, fill in zip(PALETTE, MODE_FILL, strict=True)
    ]
    fig.legend(
        families + modes,
        [FAMILY_LABELS[f] for f in FAMILIES] + list(MODE_LABELS),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.905),
        ncol=4,
        frameon=False,
    )
    fig.suptitle(f"BB144 Z memory, {stage}, {data.prefix:,} streams per arm", y=0.983)
    fig.subplots_adjust(left=0.105, right=0.983, top=0.69, bottom=0.15, wspace=0.26)
    return save(fig, directory, f"{stage}_work_error")


def iteration_survival(directory, stage, data):
    fig, axes = figure(0.88, rows=3, sharex=True, sharey=True)
    class_names = ("initial", "interior", "terminal")
    for col, family in enumerate(FAMILIES):
        for row, cls in enumerate(class_names):
            ax = axes[row, col]
            for arm, values in data.arms.items():
                if (
                    arm.decoder_family != family
                    or arm.configuration != MAIN_CONFIGURATION
                    or arm.transfer_mode not in MODES
                ):
                    continue
                histogram = Counter()
                for (position, sweeps, _, _, _), count in values.hist.items():
                    if values.win_identity[position][0] == cls:
                        histogram[sweeps] += count
                if not histogram:
                    continue
                events = np.arange(1, values.config["cap"] + 1)
                counts = np.asarray([histogram[b] for b in events])
                survival = counts[::-1].cumsum()[::-1] / counts.sum()
                k = MODES.index(arm.transfer_mode)
                ax.step(events, survival, where="post", **style(k))
            floor = 1 / (44 * data.prefix)
            lowest = int(np.ceil(np.log10(3 * floor)))
            ax.set_yscale("symlog", linthresh=floor)
            ax.set_xscale("log")
            ax.set(xlim=(1, 275), ylim=(-floor * 0.04, 1.2))
            ax.set_yticks([0.0, *(10.0 ** np.arange(lowest, 1))])
            if row == 0:
                ax.set_title(FAMILY_LABELS[family])
            if row == len(class_names) - 1:
                ax.set_xlabel("Completed sweeps")
            if col == 0:
                ax.set_ylabel(f"{cls.capitalize()} survival")
            ax.axvline(256, color="0.5", linestyle=":", linewidth=0.6)
            ax.grid(axis="y", color="0.72", linewidth=0.45, alpha=0.6)
    mode_key(fig)
    fig.suptitle(
        f"Capped sweep distributions by window class, {data.prefix:,} streams per arm", y=0.981
    )
    fig.subplots_adjust(left=0.119, right=0.983, top=0.81, bottom=0.095, wspace=0.155, hspace=0.235)
    return save(fig, directory, f"{stage}_iteration_survival")


def commit_inconsistency(directory, stage, data, positions):
    fig, axes = figure(0.72, rows=2, sharex=True)
    rows = [
        p for p in positions if p["stage"] == stage and p["configuration"] == MAIN_CONFIGURATION
    ]
    metrics = (
        ("invalid_commit_event_rate", "Invalid commits"),
        ("retiring_check_inconsistency_rate", "Invalid check bits"),
    )
    for col, family in enumerate(FAMILIES):
        for row, (metric, label) in enumerate(metrics):
            ax = axes[row, col]
            for i, mode in enumerate(MODES):
                values = sorted(
                    [
                        r
                        for r in rows
                        if r["decoder_family"] == family and r["transfer_mode"] == mode
                    ],
                    key=lambda r: r["window_index"],
                )
                if not values:
                    continue
                x = np.array([r["window_index"] + 1 for r in values])
                y = np.array([PP * r[metric] for r in values])
                ax.plot(x, y, **style(i), marker=MODE_MARKERS[i], markersize=2.2, markevery=5)
            ax.axvspan(43.5, 44.5, color="0.90", alpha=0.8, linewidth=0, zorder=-2)
            ax.set_xlim(1, 44.5)
            ax.set_ylim(bottom=0)
            ax.set_xticks([1, 12, 24, 36, 44])
            if row == 0:
                ax.set_title(FAMILY_LABELS[family])
            if row == 1:
                ax.set_xlabel("Window position")
            if col == 0:
                ax.set_ylabel(label + r" (\%)")
            ax.grid(axis="y", color="0.65", linewidth=0.5, alpha=0.65)
    mode_key(fig)
    fig.suptitle(f"Commit consistency by window, {data.prefix:,} streams per arm", y=0.981)
    fig.subplots_adjust(left=0.12, right=0.983, top=0.79, bottom=0.115, wspace=0.30, hspace=0.24)
    return save(fig, directory, f"{stage}_commit_inconsistency")


def sensitivity(directory, comparisons):
    metrics = ("F", "edge_outputs")
    configurations = ("W3_F1_B256", "W12_F1_B256", "W6_F1_B64", "W6_F1_B1024")
    config_labels = ("W3", "W12", "B64", "B1024")
    data = [
        r
        for r in comparisons
        if r["contrast"] == "window_cap_sensitivity" and r["metric"] in metrics
    ]
    if not data:
        return []
    fig, axes = figure(0.70, rows=2)
    indexed = {
        (r["decoder_family"], r["left_transfer_mode"], r["left_configuration"], r["metric"]): r
        for r in data
    }
    for col, family in enumerate(FAMILIES):
        for row, metric in enumerate(metrics):
            ax = axes[row, col]
            for i, mode in enumerate(MODES):
                for j, config in enumerate(configurations):
                    item = indexed.get((family, mode, config, metric))
                    if not item:
                        continue
                    if metric == "F":
                        x, lo, hi = (
                            PP * item[k]
                            for k in ("difference", "difference_ci_low", "difference_ci_high")
                        )
                    else:
                        x, lo, hi = (
                            item[k]
                            for k in ("ratio_left_over_right", "ratio_ci_low", "ratio_ci_high")
                        )
                    if x is None:
                        continue
                    tick = j + (i - 1.5) * 0.16
                    ax.vlines(tick, lo, hi, color=PALETTE[i], linewidth=0.9)
                    ax.plot(tick, x, color=PALETTE[i], marker=MODE_MARKERS[i], markersize=3.6)
            ax.axhline(0 if metric == "F" else 1, color="0.5", linestyle=":", linewidth=0.75)
            ax.set_xticks(range(4), config_labels if row else [""] * 4)
            if col == 0:
                ax.set_ylabel("Failure change (pp)" if metric == "F" else "Edge-work ratio")
            if row == 0:
                ax.set_title(FAMILY_LABELS[family])
            ax.grid(axis="y", color="0.67", linewidth=0.48, alpha=0.65)
    mode_key(fig)
    samples = {r["N"] for r in data}
    label = f"{min(samples):,}" if len(samples) == 1 else f"{min(samples):,} to {max(samples):,}"
    fig.suptitle(f"Matched sensitivity versus W6, B256 on {label} main streams", y=0.983)
    fig.subplots_adjust(left=0.10, right=0.983, top=0.79, bottom=0.105, wspace=0.30, hspace=0.29)
    return save(fig, directory, "window_cap_sensitivity")


def plot_study(directory, stages, points, positions, comparisons):
    outputs = []
    for stage in ("smoke", "pilot", "main"):
        data = stages.get(stage)
        if not data or not data.prefix or MAIN_CONFIGURATION not in data.manifest.configurations:
            continue
        outputs.extend(work_error(directory, stage, data, points))
        outputs.extend(iteration_survival(directory, stage, data))
        outputs.extend(commit_inconsistency(directory, stage, data, positions))
    outputs.extend(sensitivity(directory, comparisons))
    return outputs
