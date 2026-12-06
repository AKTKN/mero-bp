"""Generate rsmf figures using the compact CSVs alone."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np
import rsmf

matplotlib.use("Agg")
from matplotlib import pyplot as plt

FAMILIES = {"standard": "Min-sum BP", "prior_tilt": "PriorTilt", "relay": "Relay-BP"}
TRANSFERS = ("cold", "messages", "messages_global_clock", "full_state")
LABELS = ("Cold", "Messages", "Messages + clock", "Full state")
COLORS = ("#455463", "#27757c", "#a94e37", "#6756a3")


def read_table(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def setup_figure():
    formatter = rsmf.setup(r"\documentclass[twocolumn,10pt]{revtex4-2}")
    # rsmf selects PGF while loading its style. Keep those settings and choose
    # Matplotlib's native renderers on compute nodes without a TeX installation.
    plt.switch_backend("Agg")
    plt.rcParams["text.usetex"] = False
    return formatter.figure(wide=True, aspect_ratio=0.47)


def save(fig, directory, name):
    fig.savefig(
        directory / f"{name}.pdf",
        bbox_inches="tight",
        backend="pdf",
        metadata={"CreationDate": None, "ModDate": None},
    )
    fig.savefig(directory / f"{name}.png", dpi=180, bbox_inches="tight", backend="agg")
    plt.close(fig)


def render(directory, output):
    rows = [row for row in read_table(directory / "point_summary.csv") if row["stage"] == "main"]
    if not rows:
        return
    output.mkdir(parents=True, exist_ok=True)
    full_n = max(int(row["N"]) for row in rows)
    rows = [row for row in rows if int(row["N"]) == full_n]
    fig = setup_figure()
    axes = fig.subplots(1, 3, sharey=True)
    for axis, (family, title) in zip(axes, FAMILIES.items(), strict=True):
        axis.set_title(title)
        for mode, label, color in zip(TRANSFERS, LABELS, COLORS, strict=True):
            selected = next(
                (
                    row
                    for row in rows
                    if row["decoder_family"] == family and row["transfer_mode"] == mode
                ),
                None,
            )
            if not selected:
                continue
            n = int(selected["N"])
            error_rate = int(selected["F"]) / n
            work = (int(selected["c2v_outputs_total"]) + int(selected["v2c_outputs_total"])) / n
            rounds = int(selected["repetitions"])
            low, high = (
                float(selected.get(field) or error_rate)
                for field in ("F_block_ci_low", "F_block_ci_high")
            )
            axis.errorbar(
                work / (rounds * 1e6),
                error_rate,
                yerr=[[max(0, error_rate - low)], [max(0, high - error_rate)]],
                color=color,
                marker="o",
                markersize=4,
                linestyle="none",
                label=label,
            )
        axis.grid(alpha=0.22, linewidth=0.4)
    axes[0].set_ylabel("Operational failure probability")
    fig.supxlabel("Actual edge outputs per extraction round (millions)")
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.01)
    )
    fig.subplots_adjust(top=0.81, bottom=0.25, wspace=0.18)
    save(fig, output, "main_failure_vs_work")

    fig = setup_figure()
    axes = fig.subplots(1, 3, sharey=True)
    for axis, (family, title) in zip(axes, FAMILIES.items(), strict=True):
        axis.set_title(title)
        for mode, label, color in zip(TRANSFERS, LABELS, COLORS, strict=True):
            selected = next(
                (
                    row
                    for row in rows
                    if row["decoder_family"] == family and row["transfer_mode"] == mode
                ),
                None,
            )
            if selected is None:
                continue
            n = int(selected["N"])
            x = np.arange(4)
            counts = [
                int(selected["N"]) - int(selected["F"]),
                int(selected["W"]),
                int(selected["U"]) - (int(selected["E"]) - int(selected["W"])),
                int(selected["E"]) - int(selected["W"]),
            ]
            offset = (TRANSFERS.index(mode) - 1.5) * 0.18
            axis.bar(x + offset, np.array(counts) / n, width=0.17, color=color, label=label)
        axis.set_xticks(x, ["Neither", "E only", "U only", "Both"], rotation=25, ha="right")
        axis.grid(axis="y", alpha=0.22, linewidth=0.4)
    axes[0].set_ylabel("Fraction of physical shots")
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.01)
    )
    fig.subplots_adjust(top=0.81, bottom=0.27, wspace=0.18)
    save(fig, output, "main_joint_outcomes")
    render_window_positions(directory, output, rows)


def render_window_positions(directory, output, rows):
    path = directory / "window_position_statistics.csv"
    if not path.is_file():
        return
    by_arm = {}
    for row in read_table(path):
        by_arm.setdefault(row["arm_id"], []).append(row)
    fig = setup_figure()
    axes = fig.subplots(1, 3, sharey=True)
    for axis, (family, title) in zip(axes, FAMILIES.items(), strict=True):
        axis.set_title(title)
        for mode, label, color in zip(TRANSFERS, LABELS, COLORS, strict=True):
            selected = next(
                (
                    row
                    for row in rows
                    if row["decoder_family"] == family and row["transfer_mode"] == mode
                ),
                None,
            )
            if selected is None:
                continue
            points = sorted(by_arm[selected["arm_id"]], key=lambda row: int(row["window_index"]))
            xs = [int(row["window_index"]) for row in points]
            ys = [float(row["invalid_commit_event_rate"]) for row in points]
            axis.plot(xs[:-1], ys[:-1], color=color, label=label)
            axis.plot(xs[-1:], ys[-1:], color=color, marker="D", markersize=3)
        axis.grid(alpha=0.22, linewidth=0.4)
    axes[0].set_ylabel("Invalid commit rate per window")
    fig.supxlabel("Window index (diamond denotes terminal window)")
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.01)
    )
    fig.subplots_adjust(top=0.81, bottom=0.25, wspace=0.18)
    save(fig, output, "main_window_invalid_commits")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    render(args.directory, args.output or args.directory / "figures")


if __name__ == "__main__":
    main()
