"""Audit committed sliding-window datasets and package offline scientific tables."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import resource
import shutil
import socket
import sys
import tarfile
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import pyarrow.parquet as pq

from . import export_dynamics, export_pairs, export_points
from .analysis import arm_row, check_stage_identity, write_csv
from .analysis_reader import KNOWN_STAGES, SOURCE_BLOCK, read_json, sha256
from .analysis_stats import BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED
from .export_reader import load_stage

NAME = "sliding_window_analysis_export"
BENCHMARK_KEY = ("stage", "configuration", "decoder_family", "transfer_mode")
COUNTERS = (
    "N",
    "E",
    "U",
    "W",
    "F",
    "windows",
    "invalid_commits",
    "invalid_checks",
    "total_sweeps",
    "c2v_outputs_total",
    "v2c_outputs_total",
)


def scope(stage):
    return {
        "stage": stage.manifest.name,
        "physical_shots": stage.prefix,
        "arms": len(stage.arms),
        "decoder_evaluations": stage.prefix * len(stage.arms),
        "source_target": stage.manifest.target_shots,
        "sample_set_id": stage.manifest.sample_set_id,
        "ranges": stage.all_ranges,
    }


def audit_pilot(stage, benchmark):
    """Independently sum raw Arrow values in a bounded pilot using Python integers."""
    endpoints = (
        "shot_id",
        "truth_mask",
        "predicted_mask",
        "invalid_commits",
        "invalid_checks",
        "total_iterations",
        "total_windows",
        "c2v_outputs",
        "v2c_outputs",
    )
    histograms = ("iterations", "full_success", "cap_hit", "commit_valid", "frequency")
    labels = ("configuration", "decoder_family", "transfer_mode")
    sums = {}
    positions = {}
    for shard in stage.shards:
        for row in pq.read_table(
            shard.path / "shot_metrics.parquet", columns=[*labels, *endpoints], use_threads=False
        ).to_pylist():
            key = (stage.manifest.name, *(row[name] for name in labels))
            tally = sums.setdefault(key, Counter())
            seen = positions.setdefault(key, set())
            shot = row["shot_id"]
            if shot in seen:
                raise ValueError(f"Duplicate independent pilot shot: {key}/{shot}")
            seen.add(shot)
            e = row["truth_mask"] != row["predicted_mask"]
            u = row["invalid_commits"] != 0
            tally.update(
                N=1,
                E=e,
                U=u,
                W=e and not u,
                F=e or u,
                windows=row["total_windows"],
                invalid_commits=row["invalid_commits"],
                invalid_checks=row["invalid_checks"],
                total_sweeps=row["total_iterations"],
                c2v_outputs_total=row["c2v_outputs"],
                v2c_outputs_total=row["v2c_outputs"],
            )
        for row in pq.read_table(
            shard.path / "window_iteration_histograms.parquet",
            columns=[*labels, *histograms],
            use_threads=False,
        ).to_pylist():
            key = (stage.manifest.name, *(row[name] for name in labels))
            n = row["frequency"]
            sums[key].update(
                counted_windows=n,
                full_window_successes=n * row["full_success"],
                cap_hits=n * row["cap_hit"],
                counted_invalid=n * (not row["commit_valid"]),
                counted_sweeps=n * row["iterations"],
            )
    for key, observed in sums.items():
        expected = benchmark[key]
        if (
            positions[key] != set(range(stage.prefix))
            or any(
                observed[name] != expected[name]
                for name in (*COUNTERS, "full_window_successes", "cap_hits")
            )
            or any(
                observed[extra] != observed[metric]
                for extra, metric in (
                    ("counted_windows", "windows"),
                    ("counted_invalid", "invalid_commits"),
                    ("counted_sweeps", "total_sweeps"),
                )
            )
        ):
            raise ValueError(f"Independent pilot mismatch for {key}")
    if len(sums) != len(stage.arms):
        raise ValueError(f"Independent pilot is missing arms for {stage.manifest.name}")
    return len(sums)


def benchmark_recount(stages, directory, *, pilot):
    rows = [arm_row(data) for stage in stages.values() for data in stage.arms.values()]
    benchmark = {tuple(row[key] for key in BENCHMARK_KEY): row for row in rows}
    pilot_arms = sum(audit_pilot(stage, benchmark) for stage in stages.values()) if pilot else 0
    with (directory / "point_summary.csv").open(newline="", encoding="utf-8") as stream:
        seen = set()
        for row in csv.DictReader(stream):
            key = tuple(row[item] for item in BENCHMARK_KEY)
            if key not in benchmark:
                continue
            base = benchmark[key]
            if int(row["N"]) != base["N"]:
                continue
            point_columns = {
                "windows": "window_count",
                "invalid_checks": "inconsistent_retiring_checks",
            }
            if key in seen or any(
                int(row[point_columns.get(field, field)]) != base[field] for field in COUNTERS
            ):
                raise ValueError(f"Compact export and benchmark recount differ for {key}")
            seen.add(key)
        if seen != benchmark.keys():
            raise ValueError(f"Missing benchmark rows: {sorted(benchmark.keys() - seen)}")
    return rows, pilot_arms


def write_provenance(args, directory, stages):
    provenance = directory / "provenance"
    provenance.mkdir()
    for source in (
        "validation_gate.json",
        "checkpoint_main_manifest.json",
        "checkpoint_origin.json",
    ):
        if (args.source / source).is_file():
            shutil.copyfile(args.source / source, provenance / source)
    for config in ("main_bb144.yaml", "diagnostics.yaml", "reference_bb72.yaml"):
        shutil.copyfile(args.study / "configs" / config, provenance / config)
    shutil.copyfile(args.study / "SOURCE_MANIFEST.json", provenance / "source_manifest.json")
    for source in ("docs/ALGORITHMS.md", "specs/SLIDING_WINDOW_IMPLEMENTATION_SPEC.md"):
        path = args.study / source
        if path.is_file():
            shutil.copyfile(path, provenance / path.name)
    if args.simulation_receipt:
        shutil.copyfile(args.simulation_receipt, provenance / "pbs_simulation_submission.txt")
    if args.reference:
        shutil.copyfile(args.reference, provenance / "bb72_reference_receipt.json")
    records = {}
    for name, stage in stages.items():
        component = provenance / name
        component.mkdir()
        shutil.copyfile(stage.manifest.directory / "manifest.json", component / "manifest.json")
        if not args.pilot_blocks:
            for filename in ("completion_ledger.json", "resource_summary.json"):
                shutil.copyfile(stage.manifest.directory / filename, component / filename)
        digest = hashlib.sha256()
        for shard in stage.shards:
            receipt = [shard.start, shard.stop, shard.receipt["sha256"]]
            digest.update(
                (json.dumps(receipt, sort_keys=True, separators=(",", ":")) + "\n").encode()
            )
        records[name] = {
            **scope(stage),
            "original_manifest_sha256": stage.manifest.sha256,
            "ordered_shard_receipts_sha256": digest.hexdigest(),
            "shards": len(stage.shards),
            "manifest": f"provenance/{name}/manifest.json",
            "physical_profile": stage.manifest.document["identity"]["profile"]["physical"],
            "sampling_seed": stage.manifest.document["identity"]["sampling_seed"],
        }
    return records


def validation_rows(path, directory):
    if not path:
        return 0
    reference = read_json(path)
    rows = []
    for stage, data in reference["stages"].items():
        for metric, result in data["counts_and_intervals"].items():
            rows.append(
                {
                    "validation_stage": stage,
                    "sample_set_id": data.get("sample_set_id", reference["sample_set_id"]),
                    "code": "BB72",
                    "p": reference["point"]["p"],
                    "repetitions": reference["point"]["num_repeat"],
                    "window": data["W"],
                    "stride": data["F"],
                    "metric": metric,
                    "N": result["shots"],
                    "events": result["events"],
                    "block_rate": result["block"],
                    "block_ci_low": result["block_ci95"][0],
                    "block_ci_high": result["block_ci95"][1],
                    "per_round_rate": result["per_round"],
                    "per_round_ci_low": result["per_round_ci95"][0],
                    "per_round_ci_high": result["per_round_ci95"][1],
                }
            )
    write_csv(directory / "validation_summary.csv", rows)
    return len(rows)


def write_notes(args, directory, stages, benchmark, audit_arms, elapsed):
    details = [
        "# Sliding-window aggregation report",
        "## Scope",
        "| Stage | Audited physical shots | Decoder arms | Decoder evaluations |",
        "| --- | ---: | ---: | ---: |",
    ]
    for stage in stages.values():
        counts = scope(stage)
        details.append(
            f"| {counts['stage']} | {counts['physical_shots']:,} | {counts['arms']} | {counts['decoder_evaluations']:,} |"
        )
    details.extend(
        [
            "",
            (
                "The stage manifests identify the physical circuit, raw DEM, detector view, clocks, decoder arms and seeds. "
                "Main and diagnostics share physical IDs. Smoke, pilot and BB72 validation remain separate samples."
            ),
            "",
            "## Audits",
            (
                f"The export reproduced the original benchmark implementation's endpoint, work and window counts for "
                f"all {len(benchmark)} stage/arm rows. The reader checked every input Parquet SHA-256, validated full "
                "physical-ID coverage and matching observable truth, and reconciled window frequencies, retiring-check "
                "counts, capped-window semantics and edge-work counters to shot totals."
            ),
        ]
    )
    if audit_arms:
        details.append(
            f"The bounded pilot additionally verified {audit_arms} stage/arm rows with independent "
            "Python-integer calculations directly from Arrow endpoint and histogram rows."
        )
    if args.pilot_receipt:
        details.append(
            "The independent pilot receipt is preserved in `provenance/aggregation_pilot_manifest.json`."
        )
    result = [row for row in benchmark if row["stage"] == "main"]
    if result:
        details.extend(
            [
                "",
                "## Main performance and work",
                "| Family | Transfer | N | E | U | F | Mean actual edge outputs per shot |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in result:
            details.append(
                f"| {row['decoder_family']} | {row['transfer_mode']} | {row['N']:,} | {row['E']:,} | "
                f"{row['U']:,} | {row['F']:,} | {row['mean_edge_outputs_per_stream']:,.0f} |"
            )
        details.extend(
            [
                "",
                (
                    "The paired tables report gains and losses on the same physical IDs. Whole-shot work differences "
                    "are stratified by operational outcome. Window-position and intervention tables describe the "
                    "observed exposure and convergence on the fixed-stride decoder."
                ),
            ]
        )
    details.extend(
        [
            "",
            "## Availability and cost",
            (
                "See `data_availability.csv` for measurements that require source fields beyond the stored endpoints "
                "and aggregated window histograms. The archive prioritizes exact aggregate tables, compact work "
                "histograms and verification receipts. The endpoint records total more than 20 million decoder rows "
                "at full scale, so raw endpoint or trajectory files are excluded from this transfer."
            ),
            "",
            (
                f"Aggregation took {elapsed:.1f} s through the table and figure generation step on {args.cpus} CPU slots "
                f"with up to {args.workers} shard-audit lanes. The parent and largest child peak RSS values are "
                "recorded in the manifest. These are process peaks with shared pages and different lifetimes."
            ),
        ]
    )
    (directory / "AGGREGATION_REPORT.md").write_text("\n".join(details) + "\n", encoding="utf-8")
    dictionary = [
        "# Data dictionary",
        (
            "CSV uses UTF-8 and a header. Empty cells denote unavailable or undefined values. Rates and probabilities "
            "use fractions. Shot ranges count physical IDs and have an exclusive upper end. IDs are stage-local "
            "unless the physical sample-set hash matches. All windows within a shot share its physical noise draw."
        ),
    ]
    dictionary.extend(
        module.data_dictionary() for module in (export_points, export_pairs, export_dynamics)
    )
    if args.reference:
        dictionary.append(
            "## validation_summary.csv\n\n"
            "`validation_stage` is the independent BB72 reference comparison label. `sample_set_id` is its "
            "physical sampling identity. `code`, `p`, `repetitions`, `window`, and `stride` describe the "
            "reference settings. `metric` is E, U, W, or F. `N` is physical shots, `events` their observed "
            "metric count, and `block_rate` is events/N. `block_ci_low/high` bound the 95% binomial interval. "
            "`per_round_rate` and `per_round_ci_low/high` apply the survival normalization to these block values."
        )
    (directory / "DATA_DICTIONARY.md").write_text("\n\n".join(dictionary) + "\n", encoding="utf-8")


def copy_code(directory):
    package = directory / "code" / "mero_bp_sliding_ablation"
    package.mkdir(parents=True)
    source = Path(__file__).parent
    for name in (
        "__init__.py",
        "compact_export.py",
        "export_reader.py",
        "export_points.py",
        "export_pairs.py",
        "export_dynamics.py",
        "analysis_reader.py",
        "analysis.py",
        "analysis_stats.py",
        "export_plots.py",
    ):
        shutil.copyfile(source / name, package / name)
    (directory / "RUN.md").write_text(
        """# Reproduction

Use Python 3.12 with NumPy, SciPy, PyArrow, Matplotlib and rsmf.
See `manifest.json` for the exact installed versions and invocation.

Generate the rsmf figures from the compact tables alone:

```bash
PYTHONPATH=code python -m mero_bp_sliding_ablation.export_plots . --output ./recreated_figures
```

To reproduce the aggregation where the original committed shards are accessible:

```bash
PYTHONPATH=code python -m mero_bp_sliding_ablation.compact_export \\
  --source /path/to/outputs --study /path/to/sliding_window_state_reuse \\
  --destination /path/to/new/export-parent --scratch /path/to/scratch \\
  --cpus 12 --workers 10 --memory-gib 24 \\
  --reference /path/to/reference_receipt.json --revision GIT_SHA
```

Use `--pilot-blocks 2` to validate a bounded prefix with an independent calculation
before a full run. The CSV files and provenance receipts contain the data needed
to reproduce the exported statistical comparisons and generate further figures.
""",
        encoding="utf-8",
    )


def perform_export(args):
    from .export_plots import render

    start = monotonic()
    available = sorted(os.sched_getaffinity(0))
    if not 1 <= args.workers <= args.cpus <= len(available) or args.memory_gib < 3 + args.workers:
        raise ValueError(
            "CPU affinity or memory budget cannot admit the requested shard-audit lanes"
        )
    os.sched_setaffinity(0, available[: args.cpus])
    args.destination.mkdir(parents=True, exist_ok=True)
    args.scratch.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(args.scratch).free < (128 if args.pilot_blocks else 2048) * 2**20:
        raise OSError("Insufficient disk space for the bounded endpoint memmaps")
    final_dir = args.destination / NAME
    archive = args.destination / (NAME + ".tar.gz")
    if final_dir.exists() or archive.exists():
        raise FileExistsError(f"An export already exists under {args.destination}")
    with (
        TemporaryDirectory(prefix=".export-", dir=args.destination) as pending,
        TemporaryDirectory(prefix="sliding-export-", dir=args.scratch) as temp,
    ):
        work = Path(pending) / NAME
        work.mkdir()
        scratch = Path(temp)
        names = [
            stage for stage in KNOWN_STAGES if (args.source / stage / "manifest.json").is_file()
        ]
        if not args.pilot_blocks and names != list(KNOWN_STAGES):
            raise ValueError(
                "A full export requires completed smoke, pilot, main and diagnostic datasets"
            )
        if args.pilot_blocks:
            names = [
                name
                for name in names
                if all(
                    (args.source / name / "shards" / f"{start:09d}").is_dir()
                    for start in range(
                        0,
                        min(
                            args.pilot_blocks * SOURCE_BLOCK,
                            read_json(args.source / name / "manifest.json")["target_shots"],
                        ),
                        SOURCE_BLOCK,
                    )
                )
            ]
        stages = {
            stage: load_stage(
                args.source / stage, scratch, args.workers, pilot_blocks=args.pilot_blocks
            )
            for stage in names
        }
        if not stages:
            raise ValueError("No contiguous committed data are available")
        check_stage_identity(list(stages.values()))
        print("Writing per-arm accuracy, work, position and W/B tables", flush=True)
        export_points.write_points(stages, work)
        print("Writing physical-shot paired comparisons", flush=True)
        pair_audit = export_pairs.write_pairs(stages, work)
        print("Writing intervention, invalid-commit and workload tables", flush=True)
        export_dynamics.write_dynamics(stages, work)
        rows, audited = benchmark_recount(stages, work, pilot=bool(args.pilot_blocks))
        source = write_provenance(args, work, stages)
        if args.pilot_receipt:
            pilot = read_json(args.pilot_receipt)
            if (
                not pilot["aggregation"]["pilot_blocks"]
                or pilot["validation"]["independent_pilot_arm_rows"] <= 0
                or pilot["aggregation_revision"] != args.revision
            ):
                raise ValueError("The provided pilot receipt lacks an independent pilot check")
            shutil.copyfile(args.pilot_receipt, work / "provenance/aggregation_pilot_manifest.json")
        bb72_rows = validation_rows(args.reference, work)
        render(work, work / "figures")
        elapsed = monotonic() - start
        write_notes(args, work, stages, rows, audited, elapsed)
        copy_code(work)
        files = {
            p.relative_to(work).as_posix(): {"bytes": p.stat().st_size, "sha256": sha256(p)}
            for p in sorted(work.rglob("*"))
            if p.is_file()
        }
        payload = {
            "schema_version": 1,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "aggregation_revision": args.revision,
            "source_datasets": source,
            "software": {
                name: version(name) for name in ("numpy", "scipy", "pyarrow", "rsmf", "matplotlib")
            },
            "aggregation": {
                "python": platform.python_version(),
                "python_executable": sys.executable,
                "paired_bootstrap_replicates": BOOTSTRAP_REPLICATES,
                "paired_bootstrap_seed": BOOTSTRAP_SEED,
                "hostname": socket.gethostname(),
                "job_id": args.job_id,
                "cpu_affinity": available[: args.cpus],
                "requested_workers": args.workers,
                "memory_budget_gib": args.memory_gib,
                "pilot_blocks": args.pilot_blocks,
                "elapsed_seconds": elapsed,
                "parent_max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "largest_child_max_rss_kib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                "command": sys.argv,
            },
            "validation": {
                "reconciled_benchmark_arm_rows": len(rows),
                "independent_pilot_arm_rows": audited,
                "bb72_validation_rows": bb72_rows,
                **pair_audit,
            },
            "files": files,
        }
        (work / "manifest.json").write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        pack = Path(pending) / archive.name
        with tarfile.open(pack, "w:gz", compresslevel=6) as handle:
            handle.add(work, arcname=NAME)
        checksum = sha256(pack)
        size = pack.stat().st_size
        work.rename(final_dir)
        pack.rename(archive)
        archive.with_name(archive.name + ".sha256").write_text(
            f"{checksum}  {archive.name}\n", encoding="utf-8"
        )
    print(
        f"Validated and packaged {len(files):,} files: {archive} ({size:,} bytes, sha256={checksum})",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "study", "destination", "scratch"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("reference", "simulation-receipt", "pilot-receipt"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--cpus", type=int, default=4)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--memory-gib", type=int, default=12)
    parser.add_argument("--pilot-blocks", type=int, choices=range(1, 5))
    parser.add_argument("--revision", required=True)
    parser.add_argument("--job-id")
    args = parser.parse_args()
    perform_export(args)


if __name__ == "__main__":
    main()
