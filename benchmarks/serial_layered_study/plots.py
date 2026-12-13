"""Study figures from compact CSV only. Independent axes for each family."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter, PercentFormatter

INK = "#142d41"
ACCENT = "#ce5630"
COLORS = {
    "serial": "#117968",
    "greedy": "#d65c30",
    "timeblock": "#315cad",
    "flooding": "#727983",
    "v2": "#87306a",
    "wavefront": "#907319",
}
LABELS = {
    "serial": "Check-Serial",
    "greedy": "貪欲 Layered",
    "timeblock": "時間ブロック保存",
    "flooding": "Flooding",
    "v2": "提案法 v2",
    "wavefront": "波面圧縮",
}
FAMILIES = [("bb72", 6, 0.004), ("gb102", 9, 0.003), ("bb144", 12, 0.004)]
plt.rcParams.update(
    {
        "font.family": ["IPAexGothic", "DejaVu Sans"],
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#a3b4bf",
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.titlepad": 11,
        "pdf.fonttype": 42,
        "axes.unicode_minus": False,
    }
)


def read(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def percent(ax):
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", color="#deeaef", linewidth=0.75)
    ax.set_axisbelow(True)


def lines(arms):
    return [Line2D([], [], lw=2, color=COLORS[a], marker="o", label=LABELS[a]) for a in arms]


def save(fig, path, title, foot):
    fig.text(0.052, 0.957, title, fontsize=16, weight="bold", ha="left", va="top")
    fig.text(0.052, 0.034, foot, fontsize=9, color="#3b5362", va="bottom")
    for suffix in ("png", "pdf"):
        fig.savefig(path.with_suffix("." + suffix), dpi=180, facecolor="white")
    plt.close(fig)


def scaling(root, dest):
    rows = [r for r in read(root / "metrics.csv") if r["basis"] == "X"]
    fig, axes = plt.subplots(2, 3, figsize=(12.3, 7.8))
    fig.subplots_adjust(left=0.09, right=0.973, bottom=0.16, top=0.806, hspace=0.40, wspace=0.33)
    arms = ["flooding", "serial", "greedy", "timeblock"] + (
        ["v2"] if any(r["arm"] == "v2" for r in rows) else []
    )
    for j, (code, d, _) in enumerate(FAMILIES):
        subset = [r for r in rows if r["code"] == code]
        ax = axes[0, j]
        ax.set_title(f"{code.upper()}     d = {d}")
        for a in arms:
            data = sorted((r for r in subset if r["arm"] == a), key=lambda r: float(r["p"]))
            if not data:
                continue
            x = np.array([float(r["p"]) * 1000 for r in data])
            y = np.array([float(r["failure_rate"]) for r in data])
            low = np.array([float(r["ci95_lo"]) for r in data])
            high = np.array([float(r["ci95_hi"]) for r in data])
            ax.plot(x, y, "o-", lw=2, ms=5, color=COLORS[a])
            if len(x) == 1:
                ax.errorbar(x, y, yerr=[y - low, high - y], fmt="none", color=COLORS[a], capsize=3)
            else:
                ax.fill_between(x, low, high, color=COLORS[a], alpha=0.10, linewidth=0)
            if a in ("serial", "greedy", "timeblock"):
                bottom = axes[1, j]
                v = np.array([float(r["infeasible_fraction"] or "nan") for r in data])
                bottom.plot(x, v, "o-", lw=2, ms=5, color=COLORS[a])
        for plot in axes[:, j]:
            plot.set_xticks(sorted({1000 * float(r["p"]) for r in subset}))
            plot.set_xlabel("物理エラー率  p  (× 10⁻³)")
            plot.grid(axis="y", color="#deeaef", linewidth=0.75)
        axes[1, j].set_ylim(-0.02, 1.02)
        percent(axes[1, j])
        ax.set_yscale("log")
        ax.yaxis.set_minor_formatter(NullFormatter())
        if len({r["p"] for r in subset}) == 1:
            ax.set_yticks([0.05, 0.10, 0.20])
        else:
            lower, upper = ax.get_ylim()
            ticks = [i * 10.0**k for k in range(-5, 1) for i in (1, 2, 5)]
            ax.set_yticks([v for v in ticks if lower <= v <= upper])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=2))
        ax.grid(axis="y", which="minor", color="#edf2f4", linewidth=0.5)
    axes[0, 0].set_ylabel("総失敗率  (対数目盛)")
    axes[1, 0].set_ylabel("活動集合内で解けない割合")
    fig.legend(
        handles=lines(arms),
        ncol=len(arms),
        loc="upper center",
        bbox_to_anchor=(0.54, 0.916),
        frameon=False,
    )
    save(
        fig,
        dest / "scaling",
        "物理エラー率ごとの失敗率と未収束の内訳",
        "X-memory。上段の帯・誤差棒は Wilson 95% 信頼区間。下段の分母は各方式の未収束数で、活動集合は最後の64反復から求めた。",
    )


def factors(root, dest):
    data = read(root / "h5.csv")
    hit_upper = 0.01 if data[0]["split"] == "test" else 0.02
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.1))
    fig.subplots_adjust(left=0.092, right=0.98, bottom=0.17, top=0.79, wspace=0.32, hspace=0.42)
    for j, (c, d, p) in enumerate(FAMILIES):
        rows = [
            r for r in data if r["code"] == c and float(r["p"]) == p and r["plan"].startswith("k")
        ]
        if not rows:
            continue
        layers = sorted({int(r["layers"]) for r in rows})
        lookup = {(int(r["layers"]), int(r["plan"].split("mix")[1])): r for r in rows}
        for i, (field, color, upper) in enumerate(
            [("stuck_rate", "#26518a", 1), ("hit_rate", "#007863", hit_upper)]
        ):
            ax = axes[i, j]
            values = np.array(
                [[float(lookup[k, q][field] or "nan") for q in (0, 25, 50, 100)] for k in layers]
            )
            cmap = LinearSegmentedColormap.from_list("study", ["#edf3f6", color])
            ax.imshow(values, cmap=cmap, vmin=0, vmax=upper, aspect="auto")
            for y, k in enumerate(layers):
                for x, val in enumerate(values[y]):
                    label = f"{100 * val:.1f}" if np.isfinite(val) else "–"
                    ax.text(
                        x,
                        y,
                        label,
                        ha="center",
                        va="center",
                        color="white" if val > 0.59 * upper else INK,
                        fontsize=12,
                    )
            ax.set_xticks(np.arange(4), ["0", "25", "50", "100"])
            ax.set_yticks(np.arange(len(layers)), [f"K={k}" for k in layers])
            ax.spines[["bottom", "left"]].set_visible(False)
            ax.tick_params(length=0)
            if not i:
                ax.set_title(f"{c.upper()}   p={p:.3f}   誤収束 {rows[0]['mc']}件", fontsize=11)
            else:
                ax.set_xlabel("混在層の目標割合  (%)")
    axes[0, 0].set_ylabel("誤クラス持続率  (%)")
    axes[1, 0].set_ylabel("正解到達率  (%)")
    save(
        fig,
        dest / "interventions",
        "初回誤収束から128反復後までの挙動",
        f"上段は128回連続で同じ誤クラスに留まった割合、下段は一度でも正解した割合。色の上限は上段100%、下段{hit_upper:.0%}。実現混在率は h5.csv に記載。",
    )


def transfer(root, dest):
    rows = [
        r
        for r in read(root / "metrics.csv")
        if r["code"] == "bb144" and r["basis"] == "X" and float(r["p"]) == 0.004
    ]
    lookup = {r["arm"]: r for r in rows}
    arms = ["flooding", "serial", "greedy", "timeblock"]
    variants = ["", "_constant", "_adaptive", "_tilt", "_weak"]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5))
    fig.subplots_adjust(left=0.09, right=0.968, bottom=0.14, top=0.80, hspace=0.45, wspace=0.23)
    for ax, (field, title) in zip(
        axes.flat,
        [
            ("failure_rate", "総失敗率"),
            ("mc_fraction", "失敗中の誤収束割合"),
            ("sweeps_mean", "平均反復数"),
            ("min_abs_auroc", "最小事後 LLR で誤収束を識別する AUROC"),
        ],
    ):
        for a in arms:
            vals = [float(lookup[a + b][field] or "nan") for b in variants]
            ax.plot(range(len(vals)), vals, "o-", lw=2, ms=5, color=COLORS[a])
        ax.set_xticks(range(5), ["単体", "定数記憶", "適応記憶", "PriorTilt", "半強度"])
        ax.set_title(title, loc="left", fontsize=11)
        ax.grid(axis="y", color="#deeaef", linewidth=0.7)
        if field in ("failure_rate", "mc_fraction"):
            ax.set_ylim(bottom=0)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        if field == "min_abs_auroc":
            ax.set_ylim(0, 1)
            ax.axhline(0.5, ls="--", lw=0.9, color="#496677")
    fig.legend(
        handles=lines(arms), ncol=4, loc="upper center", bbox_to_anchor=(0.5, 0.92), frameon=False
    )
    save(
        fig,
        dest / "transfer",
        "同じ外部制御を異なる更新順序に適用したときの変化",
        "BB144、X-memory、p=0.004。半強度は PriorTilt の摂動振幅を半分にした条件。AUROC は収束解のみで算出し、誤収束が0件の点は省略した。",
    )


def bb144_comparison(root, dest):
    methods = [
        ("greedy", "貪欲20層"),
        ("timeblock", "時間ブロック保存172層"),
        ("serial", "Check-Serial"),
        ("serial_adaptive", "Check-Serial ＋ 適応記憶"),
        ("serial_weak", "Check-Serial ＋ 半振幅 PriorTilt"),
        ("greedy_pulse", "貪欲20層 ＋ 5段階記憶"),
        ("timeblock_pulse", "時間保存層 ＋ 5段階記憶"),
        ("serial_pulse", "Check-Serial ＋ 5段階記憶"),
        ("v2_nc", "提案法の未収束切替のみ"),
        ("v2", "提案法 v2"),
    ]
    values = {
        (float(r["p"]), r["arm"]): r
        for r in read(root / "metrics.csv")
        if r["code"] == "bb144" and r["basis"] == "X"
    }
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 6.6))
    fig.subplots_adjust(left=0.225, right=0.982, bottom=0.19, top=0.793, wspace=0.12)
    for j, (ax, p) in enumerate(zip(axes, (0.002, 0.003, 0.004))):
        rows = [values[p, k] for k, _ in methods]
        xmax = max(float(r["ci95_hi"]) for r in rows) * 100
        ax.set_xlim(0, xmax * 1.33)
        ax.set_ylim(len(rows) - 0.45, -0.55)
        ax.set_title(f"p = {p:.3f}    {int(rows[0]['shots']):,} 件", fontsize=11)
        ax.set_yticks(range(len(rows)), [v if j == 0 else "" for _, v in methods])
        ax.tick_params(axis="y", length=0, pad=10)
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=(1, 1, 0)[j]))
        ax.set_xticks([np.arange(0, 0.41, 0.1), np.arange(0, 1.61, 0.4), np.arange(0, 8.1, 2)][j])
        ax.grid(axis="x", color="#dce7ed", linewidth=0.7)
        ax.spines["left"].set_visible(False)
        for y, ((k, _), m) in enumerate(zip(methods, rows)):
            if y % 2 == 0:
                ax.axhspan(y - 0.47, y + 0.47, facecolor="#f1f6f8", edgecolor="none", zorder=-1)
            if y in (2, 4, 7):
                ax.axhline(y + 0.5, color="#cedce4", lw=0.7)
            val, lo, hi = [float(m[t]) * 100 for t in ("failure_rate", "ci95_lo", "ci95_hi")]
            color = {
                "serial_weak": "#bd5127",
                "serial_pulse": "#006957",
                "v2": "#87306a",
                "v2_nc": "#87306a",
            }.get(k, "#415d77")
            ax.errorbar(
                val,
                y,
                xerr=[[val - lo], [hi - val]],
                fmt="D" if k == "v2" else "o",
                color=color,
                capsize=3,
                ms=5.5,
                lw=1.5,
                mfc="white" if k == "v2_nc" else color,
            )
            ax.text(hi + 0.043 * xmax, y, f"{val:.3f}%", va="center", fontsize=9, color=color)
        ax.set_xlabel("総失敗率")
    save(
        fig,
        dest / "bb144",
        "BB144 の物理エラー率と更新方式別の総失敗率",
        "X-memory の未見データ。横棒は Wilson 95% 信頼区間。横軸の範囲はパネルごとに異なる。方式間の検定には同一ショットの対応を使用した。",
    )


def confidence(root, dest):
    rows = read(root / "risk.csv")
    fig, axes = plt.subplots(2, 3, figsize=(12.75, 7.8))
    fig.subplots_adjust(left=0.091, right=0.975, bottom=0.15, top=0.796, hspace=0.44, wspace=0.39)
    labels = [
        ("minus_min_abs", "最小事後 LLR 絶対値", "#c76032"),
        ("dynamic", "動的スコア", "#16687d"),
    ]
    for j, (code, d, p) in enumerate(FAMILIES):
        for i, (arm, method) in enumerate(
            [("serial_adaptive", "適応記憶付き Check-Serial"), ("v2_nc", "提案法の初回収束")]
        ):
            ax = axes[i, j]
            subset = [
                r
                for r in rows
                if r["code"] == code
                and r["basis"] == "X"
                and float(r["p"]) == p
                and r["arm"] == arm
            ]
            for k, label, color in labels:
                pts = sorted(
                    (float(r["coverage_valid"]), float(r["risk"]))
                    for r in subset
                    if r["score"] == k and float(r["coverage_valid"]) >= 0.48
                )
                if pts:
                    ax.plot(*zip(*pts), "o-", label=label, lw=1.6, ms=3, color=color)
            if not i:
                ax.set_title(f"{code.upper()}    p={p:.3f}")
            else:
                ax.set_xlabel("初回収束解の受入率")
            ax.set_ylim(bottom=0)
            ax.set_xlim(0.48, 1.02)
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.yaxis.set_major_formatter(
                PercentFormatter(1, decimals=2 if ax.get_ylim()[1] >= 0.004 else 3)
            )
            ax.grid(axis="y", color="#deeaef", linewidth=0.7)
            if j == 0:
                ax.set_ylabel(method + "\n受入解中の誤収束率", fontsize=9)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.92),
        frameon=False,
    )
    save(
        fig,
        dest / "confidence",
        "初回収束時の信頼度と、受け入れた解の誤り率",
        "未見 X-memory。低リスク順に同点をまとめて受け入れる。線は観測点を結んだもので、追加反復後の訂正効果は含まない。",
    )


def pareto(root, dest):
    rows = read(root / "timing.csv")
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    fig.subplots_adjust(left=0.094, right=0.975, bottom=0.148, top=0.82, hspace=0.34, wspace=0.38)
    legend = ["flooding", "serial", "greedy", "timeblock", "v2"]
    for j, (code, d, p) in enumerate(FAMILIES):
        subset = [r for r in rows if r["code"] == code and r["basis"] == "X" and float(r["p"]) == p]
        for i, (x, front, label) in enumerate(
            [
                ("mean_cpu_ms", "front_cpu", "平均 CPU 時間  (ms / shot)"),
                ("mean_depth", "front_depth", "平均並列深さ  (層)"),
            ]
        ):
            ax = axes[i, j]
            boundary = sorted(
                (float(r[x]), float(r["failure_rate"])) for r in subset if int(r[front])
            )
            if boundary:
                ax.step(*zip(*boundary), where="post", lw=1.3, color="#4a6676", zorder=1)
            for r in subset:
                name = r["arm"]
                ax.scatter(
                    float(r[x]),
                    float(r["failure_rate"]),
                    s=92 if name == "v2" else 46 if name in legend else 21,
                    marker="D" if name == "v2" else "o",
                    facecolor=COLORS.get(name, "#bac7cf"),
                    edgecolor="white",
                    linewidth=0.55,
                    zorder=5 if name == "v2" else 4 if name in legend else 2,
                )
            if i == 0:
                ax.set_title(f"{code.upper()}   p = {p:.3f}")
            else:
                ax.set_xscale("log")
            ax.set_xlabel(label)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
            ax.grid(axis="y", color="#deeaef", linewidth=0.7)
            if j == 0:
                ax.set_ylabel("総失敗率")
    fig.legend(
        handles=[
            Line2D([], [], color=COLORS[k], marker="D" if k == "v2" else "o", lw=0, label=LABELS[k])
            for k in legend
        ],
        ncol=len(legend),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.92),
        frameon=False,
    )
    save(
        fig,
        dest / "pareto",
        "未見データでの総失敗率と計算コスト",
        "灰色はその他の比較法、折れ線は非劣解。左下ほど低コスト・低失敗率。CPU 時間は各方式を1コアに固定し、同じ1,024ショットで計測した。",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    if (args.root / "postselection.csv").exists():
        bb144_comparison(args.root, args.dest)
        confidence(args.root, args.dest)
    for plot in (scaling, factors, transfer, pareto):
        if plot != pareto or (args.root / "timing.csv").exists():
            plot(args.root, args.dest)
