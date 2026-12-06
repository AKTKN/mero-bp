"""Write the English scientific report using only verified artifacts and paired estimates."""

from __future__ import annotations

import os
from pathlib import Path

from .analysis_reader import read_json


def percent(value, digits=3):
    return f"{100 * value:.{digits}f}%" if value is not None else "—"


def signed_pp(value):
    return f"{100 * value:+.3f} pp" if value is not None else "—"


def integer(value):
    return f"{value:,}" if value is not None else "—"


def scalar(value, digits=3):
    return f"{value:,.{digits}f}" if value is not None else "—"


def hours(seconds):
    return scalar(seconds / 3600, 2)


def mib(rss):
    return scalar(rss / (1024**2), 1) if rss is not None else "—"


def citation(path, output, label):
    return f"[{label}]({Path(os.path.relpath(path, output)).as_posix()})"


def table(headers, rows):
    return "\n".join(
        (
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
            *("| " + " | ".join(map(str, row)) + " |" for row in rows),
        )
    )


def validation_section(output, run_root):
    lines = [
        "The mandatory BB72 gate uses the pinned Gong method-0 driver and the same BP200/OSD-CS10 backend in both drivers."
    ]
    scope = next(
        (
            p
            for p in (run_root, *run_root.parents)
            if (p / "specs/WCODEX_START_PROMPT.md").is_file()
        ),
        None,
    )
    candidates = [run_root / "reference/reference_receipt.json"]
    if scope:
        candidates.extend(
            (
                scope / "outputs/reference/native/reference_receipt.json",
                scope / "tests/fixtures/reference/reference_bb72_results.json",
            )
        )
    for candidate in candidates:
        if not candidate.is_file():
            continue
        doc = read_json(candidate)
        if doc.get("status") != "PASS":
            continue
        rows = []
        for name in ("conformance", "independent_sanity"):
            receipt = doc["stages"][name]
            rates = receipt["counts_and_intervals"]
            f = rates["F"]
            low, high = f["per_round_ci95"]
            rows.append(
                (
                    name.replace("_", " ").capitalize(),
                    integer(receipt["sample_size"]),
                    integer(receipt["mismatched_pairs"]),
                    *(integer(rates[key]["events"]) for key in ("E", "U", "W", "F")),
                    f"{f['per_round']:.5f} [{low:.5f}, {high:.5f}]",
                )
            )
        lines.extend(
            (
                table(
                    (
                        "Reference stage",
                        "Paired N",
                        "Driver discrepancies",
                        "E",
                        "U",
                        "W",
                        "F",
                        "F per round (95% CI)",
                    ),
                    rows,
                ),
                "Reference data and source hashes are in "
                + citation(candidate, output, "the BB72 receipt")
                + ".",
            )
        )
        break
    if scope and (report := scope / "docs/VALIDATION_REPORT.md").is_file():
        lines.append(
            "Kernel, window and execution checks are documented in "
            + citation(report, output, "the validation report")
            + "."
        )
    if (gate := run_root / "validation_gate.json").is_file():
        lines.append(
            "The executable gate recorded by the launcher is in "
            + citation(gate, output, "the native validation receipt")
            + "."
        )
    return "\n\n".join(lines)


def methods(stages):
    lines = [
        (
            "The planned physical point is Gong-derived BB144 [[144,12,12]], Z memory at "
            "$p=0.003$, with 48 extraction repetitions, both stabilizer families measured physically, "
            "and a complete Z-only decoder view with 12 logical observables. Preparation uses the merged "
            "raw detector-and-observable support matrix. The main stream has 49 detector blocks and "
            "44 windows. At W6/F1/B256, the terminal commit retires six blocks after 43 one-block commits."
        ),
        (
            "The families are float64 unscaled min-sum, PriorTilt with 60 initial sweeps and six-sweep "
            "modified rounds, and Relay-BP with 80 initial sweeps, 60-sweep legs, initial gamma 0.125, "
            "and per-variable subsequent gamma in $[-0.24,0.66)$. PriorTilt coefficients "
            "$(\u03c0,c_+,c_-,\u03b8)$ are $(0.196,0.5,0.392,1.4)$, $(0.118,0.5,0.56,1.4)$, and "
            "$(0.1396,0.2,1.75,2.1755)$ for modified rounds 1–120, 121–1000, and 1001 onward."
        ),
        (
            "Every window runs at least one complete flooding sweep. It stops when visible checks "
            "agree or reaches the declared cap. The shared fallback commits the last candidate, "
            "records any invalid retiring check, and keeps the failure flag through the terminal commit."
        ),
        (
            "The streaming intervention seed is 2026120604. Keys track physical shot, decoder family, "
            "global variable and event identities, with the physical window included for window-local "
            "clocks. Global-clock arms can accumulate different realized clocks because their stopping "
            "times can differ. The numeric seeds in this report identify cohorts together with the "
            "hashed physical source and pinned implementation receipts."
        ),
        (
            "The main and pilot use planned source seeds 2026120601 and 2026120602. The independent "
            "pilot is used for resource and software validation. Diagnostic transport and W/B checks "
            "reuse the first 10,000 main physical IDs when available."
        ),
    ]
    details = []
    for stage in stages.values():
        identity = stage.manifest.document.get("identity", {})
        seeds = [
            f"{key}={value}"
            for key, value in identity.items()
            if "seed" in key and isinstance(value, (int, str))
        ]
        details.append(
            (
                stage.manifest.name,
                "`" + stage.manifest.sample_set_id + "`",
                ", ".join(seeds) if seeds else "See stage manifest",
            )
        )
    if details:
        lines.append(
            table(
                ("Cohort", "Verified physical sample identity", "Seed fields in identity"), details
            )
        )
    return "\n\n".join(lines)


def outcome_table(rows):
    def interval(row, name):
        return f"{row[name]:,} ({percent(row[name + '_rate'])})"

    def normalized(row, name):
        rate, low, high = (
            row[name + field] for field in ("_per_round", "_per_round_ci_low", "_per_round_ci_high")
        )
        return f"{rate:.3g} [{low:.3g}, {high:.3g}]"

    return table(
        (
            "Family",
            "Mode",
            "N",
            "E",
            "U",
            "W",
            "F",
            "E per extraction round (95% CI)",
            "F per extraction round (95% CI)",
        ),
        (
            (
                row["decoder_family"],
                row["transfer_mode"],
                integer(row["N"]),
                *(interval(row, name) for name in ("E", "U", "W", "F")),
                normalized(row, "E"),
                normalized(row, "F"),
            )
            for row in rows
        ),
    )


def work_table(rows):
    return table(
        (
            "Family",
            "Mode",
            "Window mean / p99",
            "Stream mean / p99",
            "Max-window p99",
            "Cap hits",
            "Invalid commit events",
            "Invalid retiring bits",
            "Mean edge outputs / round",
            "Stream edge p99",
        ),
        (
            (
                row["decoder_family"],
                row["transfer_mode"],
                f"{scalar(row['mean_window_sweeps'], 2)} / {integer(row['p99_window_sweeps'])}",
                f"{scalar(row['mean_shot_sweeps'], 2)} / {integer(row['p99_shot_sweeps'])}",
                integer(row["p99_max_window_sweeps"]),
                percent(row["cap_hit_rate"]),
                percent(row["invalid_commit_event_rate"]),
                percent(row["retiring_check_inconsistency_rate"]),
                scalar(row["mean_edge_outputs_per_extraction_round"], 1),
                integer(row["p99_edge_outputs_per_stream"]),
            )
            for row in rows
        ),
    )


def pairs_by_contrast(rows):
    result = {}
    for row in rows:
        key = tuple(
            row[k]
            for k in (
                "stage",
                "contrast",
                "decoder_family",
                "left_configuration",
                "right_configuration",
                "left_transfer_mode",
                "right_transfer_mode",
            )
        )
        result.setdefault(key, {})[row["metric"]] = row
    return result


def paired_table(indexed):
    def binary(row):
        delta = signed_pp(row["difference"])
        low, high = (signed_pp(row[k]) for k in ("difference_ci_low", "difference_ci_high"))
        return f"{delta} [{low}, {high}]"

    def summary(row):
        return f"{row['left_only']:,} / {row['right_only']:,}; {row['mcnemar_exact_p']:.3g}"

    def work(row):
        return (
            "—"
            if row["ratio_left_over_right"] is None
            else (
                f"{row['ratio_left_over_right']:.3f} [{row['ratio_ci_low']:.3f}, {row['ratio_ci_high']:.3f}]"
            )
        )

    return table(
        (
            "Family",
            "Contrast",
            "N",
            "ΔE (95% CI)",
            "ΔU (95% CI)",
            "ΔF (95% CI)",
            "F discordance A / B · exact p",
            "Mean edge-work ratio A/B (95% CI)",
        ),
        (
            (
                family,
                treatment,
                integer(rows["F"]["N"]),
                binary(rows["E"]),
                binary(rows["U"]),
                binary(rows["F"]),
                summary(rows["F"]),
                work(rows["edge_outputs"]),
            )
            for (_, treatment, family, _, _, _, _), rows in indexed.items()
        ),
    )


def effects(indexed):
    sentences = []
    focus = {
        "message_reuse": "Message reuse",
        "clock_continuation": "Clock continuation",
        "history_transport": "Auxiliary history transport",
    }
    for (_, kind, family, _, _, _, _), rows in indexed.items():
        if kind not in focus:
            continue
        f, e, u, work = (rows[m] for m in ("F", "E", "U", "edge_outputs"))
        ratio = work["ratio_left_over_right"]
        if ratio is not None:
            direction = (
                "lower"
                if ratio < 1
                else "higher"
                if ratio > 1
                else "unchanged at the reported precision"
            )
            ratio_text = (
                f"mean edge work was {direction} with a ratio of {ratio:.3f} "
                f"(95% CI {work['ratio_ci_low']:.3f} to {work['ratio_ci_high']:.3f})"
            )
        else:
            ratio_text = "the work ratio was undefined"
        changes = f"ΔE {signed_pp(e['difference'])}, ΔU {signed_pp(u['difference'])}, and ΔF {signed_pp(f['difference'])}"
        exact = (
            f"The conservative exact interval for ΔF was "
            f"{signed_pp(f['exact_conservative_ci_low'])} to {signed_pp(f['exact_conservative_ci_high'])}."
        )
        discordance = (
            " The interval includes zero, so the comparison leaves the direction of the failure effect unresolved."
            if f["exact_conservative_ci_low"] <= 0 <= f["exact_conservative_ci_high"]
            else ""
        )
        sentences.append(
            f"- {family}, {focus[kind].lower()}. On {f['N']:,} paired streams, {ratio_text}, with {changes}. {exact}{discordance}"
        )
    return "\n".join(sentences)


def sensitivity_section(paired):
    summaries = pairs_by_contrast(
        row
        for row in paired
        if row["contrast"] in {"window_cap_sensitivity", "sensitivity_message_reuse"}
    )
    if not summaries:
        return "No verified matched W/B subset was available."
    items = []
    for family in ("standard", "prior_tilt", "relay"):
        direct = [
            row
            for (_, kind, f, _, _, _, _), row in summaries.items()
            if kind == "window_cap_sensitivity" and f == family
        ]
        message = [
            row
            for (_, kind, f, _, _, _, _), row in summaries.items()
            if kind == "sensitivity_message_reuse" and f == family
        ]
        if not direct:
            continue
        n = min(r["F"]["N"] for r in direct)
        failure = [r["F"]["difference"] for r in direct]
        work = [r["edge_outputs"]["ratio_left_over_right"] for r in direct]
        ratio = [r["edge_outputs"]["ratio_left_over_right"] for r in message]
        items.append(
            (
                family,
                integer(n),
                f"{signed_pp(min(failure))} to {signed_pp(max(failure))}",
                f"{min(work):.3f} to {max(work):.3f}" if work and None not in work else "—",
                f"{min(ratio):.3f} to {max(ratio):.3f}" if ratio and None not in ratio else "—",
            )
        )
    return "\n\n".join(
        (
            (
                "Each sensitivity row compares the same decoder mode and physical IDs against W6/B256. "
                "The within-geometry message-reuse ratio uses cold as its matched control. The ranges below "
                "summarize estimates across the prescribed geometries and modes. Per-geometry differences "
                "and uncertainty are in the paired table."
            ),
            table(
                (
                    "Family",
                    "Matched N",
                    "ΔF across changed W/B",
                    "Work ratio vs W6/B256",
                    "Message-reuse work ratio across W/B",
                ),
                items,
            ),
        )
    )


def amendment_section(amendment, output, run_root):
    previous = amendment["previous_target_shots"]
    current = amendment["amended_target_shots"]
    prefix = amendment["inherited_common_prefix_shots"]
    lines = [
        "## Main target amendment",
        (
            f"The main target changed from {previous:,} to {current:,} physical streams."
            if prefix is None
            else f"The main target changed from {previous:,} to {current:,} physical streams "
            f"after the first {prefix:,} paired streams had been committed."
        ),
        (
            "The checkpoint and amended plan use physical sample set "
            f"`{amendment['sample_set_id']}`."
        ),
    ]
    labels = {
        "checkpoint_main_manifest.json": "Original main manifest",
        "checkpoint_origin.json": "Checkpoint origin and committed ranges",
    }
    lines.append(
        "\n".join(
            "- " + citation(run_root / record["path"], output, labels[name])
            for name, record in amendment["receipts"].items()
        )
    )
    return "\n\n".join(lines)


def write_report(output, run_root, stages, points, phases, paired, manifest):
    state = (
        "COMPLETE"
        if manifest["primary_complete"] and manifest["diagnostics_complete"]
        else "PARTIAL"
    )
    plans = manifest["study_plan"]
    main, diagnostics = (plans[name] for name in ("main", "diagnostics"))
    main_kind = "manifest" if main["from_manifest"] else "default plan"
    diagnostic_kind = "manifest" if diagnostics["from_manifest"] else "default plan"
    stage_rows = []
    for name in ("smoke", "pilot", "main", "diagnostics"):
        current = manifest["stages"].get(name)
        if not current:
            plan = plans.get(name)
            progress = f"— / {plan['target_shots']:,}" if plan else "Unavailable"
            stage_rows.append((name, progress, "—", "—", "—", "—", "—"))
            continue
        stage_rows.append(
            (
                name,
                f"{current['common_prefix_shots']:,} / {current['target_shots']:,}",
                integer(current["ready_shots_including_out_of_prefix"]),
                integer(current["ready_decoder_streams"]),
                hours(current["worker_task_wall_seconds_summed"]),
                hours(current["worker_task_cpu_seconds_summed"]),
                mib(current["largest_worker_task_peak_rss_bytes"]),
            )
        )
    parts = [
        "# Sliding-window state reuse on BB144",
        (
            f"**{state}**. This report audits the complete committed physical-ID prefix across the "
            f"declared arms of each available stage. The main {main_kind} specifies "
            f"{main['target_shots']:,} physical streams across {main['arm_count']:,} "
            f"primary arms, or {main['planned_decoder_streams']:,} decoder-stream executions. "
            f"The diagnostics {diagnostic_kind} specifies {diagnostics['planned_decoder_streams']:,} "
            f"additional executions on the first {diagnostics['target_shots']:,} main physical streams."
        ),
        "## Validation",
        validation_section(output, run_root),
        "## Physical setup and schedules",
        methods(stages),
        "## Completed data and resource measurements",
        table(
            (
                "Stage",
                "Paired prefix / target",
                "Durable physical IDs",
                "Decoder-stream rows",
                "Summed task wall hours",
                "Summed task CPU hours",
                "Largest worker RSS (MiB)",
            ),
            stage_rows,
        ),
        (
            "Worker task wall times can overlap. The resource table preserves those sums separately "
            "from whole-job wall duration. Completed ranges, data sizes, per-arm decode times, and "
            "execution observations are in the resource summary."
        ),
        "## Statistical conventions",
        (
            "E counts a mismatch in any logical observable. U counts a stream with any invalid commit. "
            "W counts E with a valid syndrome throughout. F counts E or U. E and F are reported both "
            "as block rates and through the block-survival normalization "
            r"$1-(1-p_{\mathrm{block}})^{1/R}$ with R equal to the extraction repetitions. "
            "Binomial intervals use Clopper–Pearson, with normalized interval limits transformed "
            "monotonically. A zero count keeps its exact upper confidence bound."
        ),
        (
            "The join uses (sample set, global shot ID) and verifies equal observable truth. Paired "
            "discordance uses an exact McNemar calculation. Whole-stream bootstrap replicates preserve "
            "the two arms together for endpoint differences, work differences, and mean-work ratios. "
            "Window p99 values are nearest-rank empirical quantiles and include capped outcomes. "
            "The conservative exact interval for each binary difference uses simultaneous "
            "Clopper–Pearson intervals on its two discordant probabilities. The contrasts are "
            "descriptive without a multiplicity adjustment."
        ),
    ]
    if manifest["checkpoint_amendment"]:
        parts.insert(2, amendment_section(manifest["checkpoint_amendment"], output, run_root))
    for stage in ("main", "pilot"):
        rows = [p for p in points if p["stage"] == stage]
        if not rows:
            continue
        title = "Independent pilot readback" if stage == "pilot" else "Primary paired study"
        parts.extend((f"## {title}", outcome_table(rows), work_table(rows)))
        if stage == "pilot":
            parts.append("Pilot measurements size the local run and exercise the analysis.")
            continue
        index = pairs_by_contrast(row for row in paired if row["stage"] == "main")
        if index:
            parts.extend(
                (
                    paired_table(index),
                    (
                        "The message, clock, and history contrasts change one transfer policy at a time. "
                        "Cold to full-state compares the combined policy. Realized pulse/leg counts and "
                        "real/padded history samples reveal exposure differences created by early stopping."
                    ),
                    effects(index),
                )
            )
    if not any(p["stage"] == "main" for p in points):
        parts.extend(
            (
                "## Primary paired study",
                (
                    "No verified main paired stream outcomes were available. The effects of message reuse, "
                    "clock continuation, and history transport on the primary sample remain unestimated."
                ),
            )
        )
    parts.append("## Diagnostic transfer controls")
    diagnostic = pairs_by_contrast(
        row
        for row in paired
        if row["stage"] == "diagnostics"
        and not (
            row["contrast"].startswith("sensitivity_")
            or row["contrast"] == "window_cap_sensitivity"
        )
    )
    if diagnostic:
        parts.extend(
            (
                (
                    "Marginal seeding changes the starting messages with physical priors preserved. "
                    "The boundary reset tests history incident to changed checks. Active skipping checks "
                    "numerical reuse against its dense parent with identical shot IDs and exported outcomes."
                ),
                paired_table(diagnostic),
            )
        )
    else:
        parts.append("No verified matched diagnostic transfer subset was available.")
    parts.extend(("## Window and cap sensitivity", sensitivity_section(paired)))
    if phases:
        measured = [
            (
                r["decoder_family"],
                r["transfer_mode"],
                integer(r["N"]),
                scalar(r["priortilt_pulses_per_stream"]),
                scalar(r["relay_leg_resets_per_stream"]),
                percent(r["padded_history_fraction"]),
            )
            for r in phases
            if r["stage"] == "main" and r["decoder_family"] != "standard"
        ]
        if measured:
            parts.extend(
                (
                    "## Realized intervention exposure",
                    table(
                        (
                            "Family",
                            "Mode",
                            "N",
                            "PriorTilt pulses / stream",
                            "Relay resets / stream",
                            "Padded history samples",
                        ),
                        measured,
                    ),
                    (
                        "The recorded pulse and leg-reset rates describe realized computation. "
                        "They can change with early stopping even when the event-key policy is shared."
                    ),
                )
            )
    parts.append("## Reproduction and data")
    paths = [
        ("point_summary.csv", "Point summary with raw counts and block intervals"),
        ("paired_comparisons.csv", "Paired counts, differences, intervals and work ratios"),
        ("window_iteration_histograms.parquet", "Audited window sweep histograms"),
        ("commit_position.csv", "Commit-event and retiring-check rates by window position"),
        ("phase_exposure.csv", "Phase, leg, and real/padded history exposure"),
        ("resource_summary.json", "Resources and exact committed ranges"),
        ("analysis_manifest.json", "Analysis manifest and bootstrap settings"),
    ]
    products = {*manifest["products"], "analysis_manifest.json"}
    links = [f"- [{label}]({filename})" for filename, label in paths if filename in products]
    links.extend(
        f"- {citation(stage.manifest.directory / 'manifest.json', output, name.capitalize() + ' run manifest')}"
        for name, stage in stages.items()
    )
    sources = next(
        (
            p / "SOURCE_MANIFEST.json"
            for p in (run_root, *run_root.parents)
            if (p / "SOURCE_MANIFEST.json").is_file()
        ),
        None,
    )
    if sources:
        links.append(f"- {citation(sources, output, 'Source and environment manifest')}")
    links.extend(
        f"- [{filename}]({filename})"
        for filename in manifest["figures"]
        if filename.endswith(".pdf")
    )
    parts.append("\n".join(links))
    parts.append(
        f"Regenerate this report from its native shards with `python -m mero_bp_sliding_ablation.analysis {run_root}`."
    )
    report = output / "EXPERIMENT_REPORT.md"
    report.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    return report
