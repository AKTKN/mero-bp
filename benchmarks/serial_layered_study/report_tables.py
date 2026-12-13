"""Generate the Japanese numerical appendix from the verified Test CSVs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|---|" + "---:|" * (len(headers) - 1)]
    for row in rows:
        if len(row) != len(headers):
            raise ValueError(headers)
        lines.append("| " + " | ".join(map(str, row)) + " |")
    return "\n".join(lines)


def value(row, key, digits=3, factor=1):
    return f"{factor * float(row[key]):.{digits}f}" if row[key] else "—"


def key(row):
    return row["code"], row["basis"], row["p"]


def label(point):
    code, basis, p = point
    return f"{code.upper()} {basis} {p}"


def appendix(source):
    def records(name):
        with (source / (name + ".csv")).open(encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def index(name):
        return {(key(r), r["arm"]): r for r in records(name)}

    metrics = index("metrics")
    time = index("timing")
    after = index("postselection")
    alternative = index("alternatives")
    switch = index("switch")
    if time.keys() != metrics.keys():
        raise ValueError("all-point timings required")
    points = sorted({p for p, _ in metrics}, key=lambda p: (int(metrics[p, "v2"]["distance"]), *p))
    if len(points) != 10:
        raise ValueError("incomplete Test split")
    sections = [
        "# 付表　未見データ全10条件の対照実験",
        (
            "X と Z はメモリー基底。各行の末尾の小数は物理誤り率 p。横線は分母が0の項目を表す。"
            "主方式 v2 は Dev で固定した上位2%の閾値を全条件に適用した。"
            "方式間で同じショットを使い、時間計測の反復はショット数に加えていない。"
        ),
    ]

    def add(title, note, headers, body):
        sections.extend(["## " + title, note, table(headers, body)])

    add(
        "総失敗数と主方式の失敗率",
        "単体の4方式は記憶なし。総失敗は未収束と、収束して論理クラスを誤ったものの合計。"
        "信頼区間は Wilson 法で各点ごとに計算した。",
        [
            "符号・基底・p",
            "件数",
            "完全並列",
            "Check-Serial",
            "貪欲層",
            "時間保存層",
            "v2",
            "v2 失敗率 %",
            "95% 区間 %",
        ],
        (
            [
                label(p),
                m["shots"],
                *(
                    metrics[p, a]["failed"]
                    for a in ("flooding", "serial", "greedy", "timeblock", "v2")
                ),
                value(m, "failure_rate", 4, 100),
                "–".join(value(m, k, 4, 100) for k in ("ci95_lo", "ci95_hi")),
            ]
            for p in points
            for m in [metrics[p, "v2"]]
        ),
    )

    add(
        "順逆交代 Check-Serial の未収束",
        "未収束を NC、誤収束を MC と呼ぶ。活性は最後の64反復内で硬判定が変化した変数で定義した。"
        "境界は活性変数と検査を共有する非活性変数。集合外と境界の比率は真の誤りとの差分ビットを全 NC にわたって集計した。",
        [
            "符号・基底・p",
            "NC",
            "MC",
            "集合内可解",
            "不能",
            "不能率 %",
            "境界追加で可解",
            "集合外 %",
            "境界 %",
        ],
        (
            [
                label(p),
                m["nc"],
                m["mc"],
                m["solvable_nc"],
                m["infeasible"],
                value(m, "infeasible_fraction", 1, 100),
                m["expanded_solvable_additional"],
                value(m, "outside_fraction", 1, 100),
                value(m, "boundary_fraction", 1, 100),
            ]
            for p in points
            for m in [metrics[p, "serial"]]
        ),
    )

    add(
        "初回収束時の誤り識別",
        "適応記憶付き Check-Serial を使用。静的スコアは最小事後 LLR 絶対値の負値、動的スコアは"
        "コスト・初回反復数・最小入力交代数の関数。1.5 ゲートは最小絶対値が1.5以上なら受け入れる。"
        "移送率の分母には NC を含む。",
        [
            "符号・基底・p",
            "初回 MC",
            "通過 MC",
            "MC 通過率 %",
            "全体の移送率 %",
            "静的 AUROC",
            "動的 AUROC",
        ],
        (
            [
                label(p),
                m["first_mc"],
                m["gate_mc"],
                value(m, "gate_mc_fraction", 1, 100),
                value(m, "gate_escalation", 2, 100),
                value(m, "min_abs_auroc"),
                value(m, "dynamic_auroc"),
            ]
            for p in points
            for m in [metrics[p, "serial_adaptive"]]
        ),
    )

    add(
        "提案法の構成要素を外したときの総失敗数",
        "起点は時間ブロック保存層と5段階の決定論的記憶制御。NC 切替は128反復後に Check-Serial へ移行する。"
        "再評価だけの場合は初回収束まで起点の順序を保つ。右の4列は NC 切替と再評価を併用し、"
        "固定継続は上位2%の閾値で128反復を使い切る。",
        [
            "符号・基底・p",
            "起点",
            "NC 切替のみ",
            "再評価のみ",
            "上位1%",
            "上位2%（v2）",
            "上位5%",
            "固定継続",
        ],
        (
            [
                label(p),
                *(
                    metrics[p, a]["failed"]
                    for a in (
                        "timeblock_pulse",
                        "v2_nc",
                        "v2_mc",
                        "v2_top1",
                        "v2",
                        "v2_top5",
                        "v2_hold",
                    )
                ),
            ]
            for p in points
        ),
    )

    add(
        "未収束の回収と相補性",
        "起点の NC から、同じ記憶制御で Check-Serial を最初から独立に動かすと正解するものを相補例とした。"
        "回収はその中で NC 切替のみの方式が正解した件数。全救済は起点 NC からの正解数。"
        "悪化は起点で正解したのに NC 切替で失敗した件数。",
        ["符号・基底・p", "起点 NC", "相補例", "回収", "回収率 %", "全救済", "悪化", "NC から MC"],
        (
            [
                label(p),
                m["nc"],
                m["complement"],
                m["captured"],
                value(m, "captured_fraction", 1, 100),
                m["saved_nc"],
                m["lost_success"],
                m["became_mc"],
            ]
            for p in points
            for m in [switch[p, "v2_nc"]]
        ),
    )

    add(
        "動的ゲートと追加反復",
        "初回 MC の検出から論理訂正までを同じ v2 軌道で追った。低コスト化は元の事前分布で評価。"
        "同じ論理クラス内でのコスト低下も含む。短縮数は固定継続との差を反復単位で合計した。",
        [
            "符号・基底・p",
            "初回収束",
            "再評価",
            "初回 MC",
            "検出 MC",
            "低コスト化",
            "救済",
            "悪化",
            "早期停止",
            "短縮数",
        ],
        (
            [
                label(p),
                *(
                    m[k]
                    for k in (
                        "valid",
                        "flagged",
                        "first_mc",
                        "flagged_mc",
                        "lower_cost",
                        "rescued",
                        "worsened",
                        "stopped_early",
                        "saved_sweeps",
                    )
                ),
            ]
            for p in points
            for m in [after[p, "v2"]]
        ),
    )

    add(
        "v2 の残余失敗と他の順序による訂正可能性",
        "MC を縮約後の解コストと真値コストの大小で分類した。別順序で正解する数は、同じ5段階記憶で"
        "貪欲層・時間保存層・Check-Serial を初期状態から走らせて一つ以上正解する場合を一度だけ数えた。"
        "この列には真値による事後選択を使っており、実装したゲートの精度とは異なる。",
        [
            "符号・基底・p",
            "NC",
            "集合内不能",
            "別順序で正解（NC）",
            "MC",
            "真値以下",
            "真値以下 %",
            "真値超",
            "別順序で正解（MC）",
        ],
        (
            [
                label(p),
                m["nc"],
                m["infeasible"],
                a["nc_recoverable"],
                m["mc"],
                m["lower_or_equal_mc"],
                value(m, "lower_or_equal_fraction", 1, 100),
                m["higher_mc"],
                a["mc_recoverable"],
            ]
            for p in points
            for m, a in [(metrics[p, "v2"], alternative[p, "v2"])]
        ),
    )

    add(
        "v2 の単一コア CPU 時間と並列深さ",
        "時間は ms/shot。先頭1,024件を各方式1コアに固定して測定した。反復数と層数は全ショットの平均。"
        "非劣は同じ条件で測定した方式内で、総失敗率・平均 CPU 時間・平均層数の3指標を比較した。",
        ["符号・基底・p", "平均", "P50", "P95", "P99", "平均反復数", "平均層数", "3指標で非劣"],
        (
            [
                label(p),
                *(value(m, k) for k in ("mean_cpu_ms", "cpu_p50_ms", "cpu_p95_ms", "cpu_p99_ms")),
                value(m, "mean_sweeps", 2),
                value(m, "mean_depth", 1),
                "はい" if m["front_joint"] == "1" else "いいえ",
            ]
            for p in points
            for m in [time[p, "v2"]]
        ),
    )
    reach = {key(r): r for r in records("h5_cohort")}
    add(
        "同じ初回誤収束から17通りを試した結果",
        "適応記憶付き貪欲層で初回 MC になった各ショットを1回だけ数えた。全継続で持続は全17通りで毎回同じ誤クラスのまま。"
        "切替のみで正解は元の貪欲層継続で正解せず、他の分岐では少なくとも一度正解に達した件数。Z は介入対象外。",
        [
            "符号・基底・p",
            "初回 MC",
            "全継続で持続",
            "貪欲継続で正解",
            "切替のみで正解",
            "いずれかで正解",
            "正解到達率 %",
        ],
        (
            [
                label(p),
                m["first_mc"],
                m["stuck_all"],
                m["greedy_hit"],
                m["switched_only_hit"],
                m["any_hit"],
                value(m, "any_hit_rate", 2, 100),
            ]
            for p in points
            if p[1] == "X"
            for m in [reach[p]]
        ),
    )
    return "\n\n".join(sections) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(appendix(args.source), encoding="utf-8")
