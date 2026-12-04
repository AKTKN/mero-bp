"""Recount committed platform smoke results and render a per-family rsmf report."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
from bisect import bisect_left
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np
from mero_bp.benchmark.analyze import BB_METRIC, SURFACE_METRIC, per_round
from scipy.stats import binomtest

DEFAULT_SHOTS = 10_000
MODES = ("xyz", "z_only")
MATRIX_ADAPTERS = ("relay_bp_matrix", "mero_bp_matrix")
MATRIX_CASES = {(adapter, mode) for adapter in MATRIX_ADAPTERS for mode in MODES}
EXPECTED_CASES = {
    "surface": MATRIX_CASES | {("pymatching", mode) for mode in MODES},
    "color": MATRIX_CASES | {("chromobius_stock", "xyz")},
    "bb": MATRIX_CASES,
    "catalog": MATRIX_CASES,
}
FAMILIES = {
    "surface": (
        "Rotated surface code",
        ("Stim rotated_memory_z with all four circuit noise probabilities set to p. "
         "Rounds equal distance."),
        "Logical bit parity error per round",
    ),
    "color": (
        "Superdense color code",
        "Superdense CX schedule, uniform depolarizing circuit noise, rounds equal distance.",
        "Logical bit parity error per round",
    ),
    "bb": (
        "Gong bivariate bicycle code",
        ("Gong IBM circuit noise, noisy initialization, ideal final data measurement, and "
         "hzh=false. BB72 uses 6 rounds and BB144 uses 12, including the initial extraction."),
        "Logical block error per round",
    ),
    "catalog": (
        "Catalog Gong BB72 pilot",
        "Catalog Gong all-detector circuit, with 6 rounds including the initial extraction.",
        "Logical block error per round",
    ),
}
MODE_LABELS = {"xyz": "Full detector view", "z_only": "Z-only detector view"}
DECODER_STYLES = {
    "pymatching": ("PyMatching", "-", "o"),
    "chromobius_stock": ("Chromobius stock", "-", "o"),
    "relay_bp_matrix": ("Relay-BP", "--", "s"),
    "mero_bp_matrix": ("MERO-BP", ":", "D"),
}
NATIVE_MODULES = {
    "pymatching": "pymatching._cpp_pymatching",
    "chromobius_stock": "chromobius",
    "relay_bp_matrix": "relay_bp._relay_bp",
    "mero_bp_matrix": "mero_bp._core",
}
COLORS = ("#1d5482", "#a1421d", "#3c6a50", "#76539a")
TRUTH_DIGEST_BYTES = 32


def intervals(errors, shots, rounds, metric):
    rate = errors / shots
    ci = binomtest(errors, shots).proportion_ci(confidence_level=0.95, method="exact")
    transformed = [per_round(value, rounds, metric) for value in (rate, ci.low, ci.high)]
    return {
        "endpoint_ler": rate, "endpoint_ci_low": ci.low, "endpoint_ci_high": ci.high,
        "per_round_rate": transformed[0], "per_round_ci_low": transformed[1],
        "per_round_ci_high": transformed[2],
        "per_round_interval_reason": "Probability above the parity branch"
        if None in transformed else None,
    }


def quantile(histogram, n, fraction):
    """Linearly interpolate order statistics from aggregated integer counts."""
    position = (n - 1) * fraction
    lower_rank, upper_rank = math.floor(position), math.ceil(position)
    lower = None
    seen = 0
    for iteration, count in sorted(histogram.items()):
        seen += count
        if seen > lower_rank and lower is None:
            lower = iteration
        if seen > upper_rank:
            return lower + (iteration - lower) * (position - lower_rank)
    raise ValueError("empty iteration histogram")


def iteration_budget(adapter, parameters):
    if adapter == "mero_bp_matrix":
        return parameters["max_iterations"]
    if adapter == "relay_bp_matrix":
        return parameters["pre_iter"] + parameters["num_sets"] * parameters["set_max_iter"]
    return None


class Tally:
    def __init__(self, case):
        self.case = case
        self.record = case.state.record
        self.roles = dict(self.record["descriptor"].get("metadata_roles", ()))
        self.units = dict(self.record["descriptor"].get("iteration_units", ()))
        self.iterations = {name: Counter() for name in self.units}
        self.budget = iteration_budget(self.record["adapter"], self.record["parameters"])
        width = self.record["view"]["num_observables"]
        self.coverage = []
        self.truth = 0
        self.shots = self.errors = 0
        self.per_observable = [0] * width
        self.syndrome_inconsistent = 0 if "syndrome_consistent" in self.roles else None
        self.logical_or_inconsistent = 0 if self.syndrome_inconsistent is not None else None
        self.native_nonconverged = 0 if "native_converged" in self.roles else None

    def ingest(self, batch):
        case = self.case.row
        if (
            batch.sample_set_id != case["sample_set_id"]
            or batch.progress_generation != case["progress_generation"]
            or not np.array_equal(batch.shot_id, np.arange(batch.shot_start, batch.shot_stop))
        ):
            raise ValueError(f"Changed snapshot or incorrect shot IDs in {case}")
        self._cover(batch.shot_start, batch.shot_stop)
        truth = batch.actual_obs_value
        mismatch = truth ^ batch.decoder.estimated_obs_value
        logical = mismatch.any(axis=1)
        # Each leaf binds truth to an exact global shot. The modular sum remains
        # reproducible if compaction moves earlier row groups behind later groups.
        for shot, observables in zip(batch.shot_id, truth, strict=True):
            digest = hashlib.sha256(int(shot).to_bytes(8, "little") + observables.tobytes())
            self.truth += int.from_bytes(digest.digest(), "little")
        self.shots += batch.count
        self.errors += int(logical.sum())
        self.per_observable = [
            left + int(right) for left, right in zip(
                self.per_observable, mismatch.sum(axis=0), strict=True
            )
        ]
        metadata = batch.decoder.metadata
        if self.syndrome_inconsistent is not None:
            inconsistent = ~metadata[self.roles["syndrome_consistent"]]
            self.syndrome_inconsistent += int(inconsistent.sum())
            self.logical_or_inconsistent += int((logical | inconsistent).sum())
        if self.native_nonconverged is not None:
            self.native_nonconverged += int((~metadata[self.roles["native_converged"]]).sum())
        for name, histogram in self.iterations.items():
            column = metadata.get(name)
            if column is None:
                continue
            if self.budget is not None and np.any(column > self.budget):
                raise ValueError(f"{name} exceeds its resolved iteration budget")
            values, counts = np.unique(column, return_counts=True)
            histogram.update({int(value): int(n) for value, n in zip(values, counts, strict=True)})

    def _cover(self, start, stop):
        """Keep disjoint ranges and reject overlap before reading another batch."""
        index = bisect_left(self.coverage, (start,))
        left, right = index, index
        if left > 0:
            previous = self.coverage[left - 1]
            if previous[1] > start:
                raise ValueError(f"Duplicate committed shot in {self.case.row}")
            if previous[1] == start:
                start = previous[0]
                left -= 1
        if right < len(self.coverage):
            following = self.coverage[right]
            if stop > following[0]:
                raise ValueError(f"Duplicate committed shot in {self.case.row}")
            if stop == following[0]:
                stop = following[1]
                right += 1
        self.coverage[left:right] = [(start, stop)]

    def summarize(self, checked, expected_shots):
        row = self.case.row
        expected_metric = row["analysis_metric"]
        if row["confidence_level"] != 0.95 or row["interval_method"] != "clopper_pearson":
            raise ValueError("The smoke report requires two-sided 95% Clopper-Pearson intervals")
        observed = {
            "shots": self.shots,
            "errors": self.errors,
            "per_observable_errors": self.per_observable,
            "syndrome_inconsistent_count": self.syndrome_inconsistent,
            "logical_or_syndrome_inconsistent_count": self.logical_or_inconsistent,
            "native_nonconverged_count": self.native_nonconverged,
        }
        if (
            not row["complete"] or self.shots != expected_shots
            or self.coverage != [(0, expected_shots)]
            or any(row.get(key) != value or checked.get(key) != value
                   for key, value in observed.items())
        ):
            raise ValueError(f"Committed prefix or independent counts differ for {row}")
        reported = {
            key: row[key] for key in (
                "physical_point_id", "point_store_id", "sample_set_id", "decoder_case_id",
                "adapter", "mode", "construction", "provider", "distance", "rounds", "p",
                "analysis_metric", "memory_basis",
            )
        }
        return {
            **reported, **observed,
            **intervals(self.errors, self.shots, row["rounds"], expected_metric),
            "truth_digest": (self.truth % (1 << (TRUTH_DIGEST_BYTES * 8))).to_bytes(
                TRUTH_DIGEST_BYTES, "little",
            ).hex(),
            "matrix_model_hash": self.record["view"].get("matrix_model_hash"),
            "weight": self.record["descriptor"]["correction_weight"],
        }

    def summarize_metadata(self):
        iterations = {}
        for name, histogram in self.iterations.items():
            n = sum(histogram.values())
            iterations[name] = {
                "unit": self.units[name], "budget": self.budget, "count": n,
                "missing": self.shots - n,
                "mean": sum(value * count for value, count in histogram.items()) / n if n else None,
                **{label: quantile(histogram, n, value) if n else None for label, value in (
                    ("median", 0.5), ("p90", 0.9), ("p95", 0.95), ("p99", 0.99),
                )},
            }
        failures = {
            "syndrome_consistent": self.syndrome_inconsistent,
            "native_converged": self.native_nonconverged,
        }
        return {
            "iterations": iterations,
            "roles": {
                role: {
                    "field": self.roles[role], "success": self.shots - count, "failure": count,
                } if count is not None else None
                for role, count in failures.items()
            },
        }


def case_key(row):
    return row["point_store_id"], row["decoder_case_id"]


def verify_point(rows, family):
    required = EXPECTED_CASES[family]
    cases = {(row["adapter"], row["mode"]): row for row in rows}
    if len(cases) != len(rows) or cases.keys() != required:
        raise ValueError(f"Unexpected case support for {rows[0]['point_store_id']}")
    if len({(row["sample_set_id"], row["truth_digest"]) for row in rows}) != 1:
        raise ValueError(f"Physical sample identities or paired truth vary in {rows[0]}")
    for mode in MODES:
        matrix = [cases[(adapter, mode)] for adapter in MATRIX_ADAPTERS]
        digests = {row["matrix_model_hash"] for row in matrix}
        if len(digests) != 1 or None in digests:
            raise ValueError(f"Matrix decoder inputs differ in {mode}")
        for row in matrix:
            if row["weight"] != {
                "formula": "prior_log_odds_sum", "variable_domain": "dem_matrix_variable",
                "probability_source": "dem_matrix_original_priors",
                "model_hash": row["matrix_model_hash"], "log_base": "e",
            }:
                raise ValueError(f"Unexpected matrix correction cost domain in {row}")
    stock = cases.get(("chromobius_stock", "xyz"))
    if stock is not None:
        weight = stock["weight"]
        if (weight["formula"], weight["variable_domain"], weight["probability_source"]) != (
            "native_matching_weight", "chromobius_mobius_graph_edge", "quantized_mobius_graph"
        ):
            raise ValueError("The color report requires stock quantized Chromobius costs")


def recount(dataset, family, expected_shots):
    from qec_decoder_sim.benchmark import open_dataset

    reader = open_dataset(dataset)
    checked = {case_key(row): row for row in reader.verify(rows_per_batch=512).to_pylist()}
    by_store = defaultdict(dict)
    for case in reader.iter_cases():
        store_id, case_id = case_key(case.row)
        by_store[store_id][case_id] = case
    if not checked or sum(map(len, by_store.values())) != len(checked):
        raise ValueError("Dataset has incomplete or changed case inventory")
    all_rows, metadata, inventories, snapshots = [], {}, {}, {}
    points = groupby(reader.iter_batches(rows_per_batch=512), lambda batch: batch.point_store_id)
    for store_id, batches in points:
        tallies = {case_id: Tally(case) for case_id, case in by_store.pop(store_id).items()}
        for batch in batches:
            tallies[batch.decoder_case_id].ingest(batch)
        rows = [
            tally.summarize(checked[(store_id, case_id)], expected_shots)
            for case_id, tally in tallies.items()
        ]
        verify_point(rows, family)
        all_rows.extend(rows)
        metadata[store_id] = {case_id: tally.summarize_metadata()
                              for case_id, tally in tallies.items()}
        sample_case = next(iter(tallies.values())).case
        snapshots[store_id] = sample_case.progress_sha256
        inventories[store_id] = {
            "point": sample_case.manifest,
            "progress_generation": sample_case.progress_generation,
            "progress_sha256": sample_case.progress_sha256,
            "cases": [tally.record for tally in tallies.values()],
        }
    if by_store:
        raise ValueError("Dataset inventory contains stores without committed rows")
    resources = read_resources(reader.path, snapshots)
    return all_rows, metadata, inventories, resources


def read_resources(root, snapshots):
    resources = {}
    for path in (root / "points").glob("*/progress.json"):
        progress = json.loads(path.read_bytes())
        store_id = progress["run_id"]
        if store_id not in snapshots:
            continue
        if progress["progress_sha256"] != snapshots[store_id]:
            raise ValueError(f"Progress changed after analysis at {path}")
        resources[store_id] = {
            "committed_segments": len(progress["segments"]),
            "committed_bytes": sum(segment["size"] for segment in progress["segments"]),
            "committed_rows": sum(segment["rows"] for segment in progress["segments"]),
            "runtime": progress.get("runtime"),
        }
    if resources.keys() != snapshots.keys():
        raise ValueError("Missing point progress in the verified snapshot")
    return resources


def verify_grid(rows, family, require_full, expected_shots):
    by_store = {row["point_store_id"]: row for row in rows}
    if len(by_store) != len({row["sample_set_id"] for row in by_store.values()}):
        raise ValueError("Sample sets must be unique across the smoke point inventory")
    if family == "catalog":
        if require_full or len(by_store) != 1 or any(
            row["rounds"] != 6 or row["p"] != 0.003 or row["memory_basis"] != "Z"
            or len(row["per_observable_errors"]) != 12 or row["analysis_metric"] != BB_METRIC
            for row in by_store.values()
        ):
            raise ValueError("Catalog smoke reporting requires the one locked BB72 pilot")
        return
    metric = BB_METRIC if family == "bb" else SURFACE_METRIC
    sizes = {"surface": {5, 7, 9}, "color": {3, 5, 7, 9}, "bb": {"bb72", "bb144"}}[family]
    probabilities = {0.0008, 0.001, 0.002, 0.003}
    grid = set()
    for row in by_store.values():
        size = row["construction"] if family == "bb" else row["distance"]
        point = (size, row["p"])
        rounds = {"bb72": 6, "bb144": 12}.get(size) if family == "bb" else size
        if (
            size not in sizes or row["p"] not in probabilities or point in grid
            or row["rounds"] != rounds or row["analysis_metric"] != metric
            or row["memory_basis"] != "Z"
        ):
            raise ValueError(f"Unexpected or duplicate smoke physical point: {row}")
        grid.add(point)
    full_grid = {(size, probability) for size in sizes for probability in probabilities}
    if require_full and (grid != full_grid or expected_shots != DEFAULT_SHOTS):
        raise ValueError(f"Full fixed-budget grid missing these points: {sorted(full_grid - grid)}")


def figure(summary, output):
    import matplotlib

    matplotlib.use("Agg")
    import rsmf
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    from matplotlib.transforms import ScaledTranslation

    family, rows = summary["family"], summary["rows"]
    style = rsmf.setup(r"\documentclass[twocolumn,10pt]{revtex4-2}")
    fig = style.figure(wide=True, aspect_ratio=0.54)
    axes = fig.subplots(1, 2, sharex=True, sharey=True)
    fig.subplots_adjust(left=0.125, right=0.985, bottom=0.24, top=0.91, wspace=0.12)

    def size(row):
        return row["construction"] if family in ("bb", "catalog") else row["distance"]

    sizes = sorted({size(row) for row in rows})
    colors = dict(zip(sizes, COLORS))
    adapter_ids = [adapter for adapter in DECODER_STYLES
                   if any(row["adapter"] == adapter for row in rows)]
    center = (len(adapter_ids) - 1) / 2
    offsets = {
        adapter: ScaledTranslation(5 * (i - center) / 72, 0, fig.dpi_scale_trans)
        for i, adapter in enumerate(adapter_ids)
    }
    ps = sorted({row["p"] for row in rows})
    displayed_rates = []
    for mode, ax in zip(MODES, axes, strict=True):
        selected = [row for row in rows if row["mode"] == mode]
        for code, adapter in dict.fromkeys((size(row), row["adapter"]) for row in selected):
            series = sorted(
                (row for row in selected if size(row) == code and row["adapter"] == adapter),
                key=lambda row: row["p"],
            )
            _, line, marker = DECODER_STYLES[adapter]
            color = colors[code]
            display = ax.transData + offsets[adapter]
            ax.plot(
                [row["p"] for row in series],
                [row["per_round_rate"] or np.nan for row in series],
                color=color, linestyle=line, marker=marker, markersize=3.5,
                markerfacecolor="white", linewidth=1, transform=display,
            )
            for row in series:
                rate, low, high = (row[key] for key in (
                    "per_round_rate", "per_round_ci_low", "per_round_ci_high",
                ))
                if rate:
                    displayed_rates.append(rate)
                if rate and low is not None and high is not None:
                    ax.errorbar(row["p"], rate, yerr=[[rate - low], [high - rate]],
                                fmt="none", color=color, linewidth=0.7, capsize=2,
                                transform=display)
                    displayed_rates.extend((low, high))
                elif rate == 0 and high:
                    ax.errorbar(row["p"], high, yerr=0.35 * high, uplims=True, fmt=marker,
                                color=color, markersize=3.5, markerfacecolor="white",
                                linewidth=0.7, capsize=2, transform=display)
                    displayed_rates.extend((0.65 * high, high))
        ax.set(xscale="log", yscale="log", title=MODE_LABELS[mode])
        ax.xaxis.set_major_locator(FixedLocator(ps))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda p, _: f"{p:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(axis="y", which="major", alpha=0.23)
    axes[0].set_xlim(ps[0] * 0.83, ps[-1] * 1.20)
    if not displayed_rates:
        raise ValueError("The report has no endpoint values in its normalization domain")
    axes[0].set_ylim(min(displayed_rates) * 0.9, max(displayed_rates) * 1.1)
    axes[0].set_ylabel(FAMILIES[family][2])
    fig.supxlabel(r"Physical error probability $p$", y=0.115)
    code_handles = [
        Line2D([], [], color=colors[code], label=rf"$d={code}$" if isinstance(code, int)
               else str(code).upper())
        for code in sizes
    ]
    decoder_handles = [
        Line2D([], [], color="#333333", label=label, linestyle=line, marker=marker,
               markerfacecolor="white", markersize=3.5)
        for adapter in adapter_ids for label, line, marker in (DECODER_STYLES[adapter],)
    ]
    fig.legend(handles=code_handles + decoder_handles, loc="lower center", frameon=False,
               ncol=max(len(sizes), len(adapter_ids)), fontsize=7, columnspacing=1.2)
    fig.savefig(output, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    subprocess.run(
        ["pdftocairo", "-png", "-singlefile", "-r", "180", str(output),
         str(output.with_suffix(""))],
        check=True,
    )


def caption(summary):
    title, protocol, _ = FAMILIES[summary["family"]]
    formula = (
        "q = (1 - (1 - 2 E/N)^(1/r))/2 using the real branch E/N ≤ 1/2"
        if summary["family"] in ("surface", "color")
        else "q = 1 - (1 - E/N)^(1/r) for the logical block"
    )
    engines = ", ".join(
        f"{DECODER_STYLES[adapter][0]} {build['version']} "
        f"({build['profile']}, binary `{build['sha256'][:12]}`)"
        for adapter, build in sorted(summary["decoder_builds"].items())
    )
    stock = (
        " Stock Chromobius 1.1.1 uses its native quantized Möbius matching cost."
        if "chromobius_stock" in summary["decoder_builds"] else ""
    )
    return (
        f"# {title}, Z memory\n\n{protocol} Panels show the full and Z-only detector views. "
        f"Decoders and presets are {engines}. Full build receipts are in provenance.json."
        f"{stock}\n\n"
        f"Each marker represents {summary['expected_shots']:,} paired physical shots. "
        "A logical failure is any tracked observable mismatch. Syndrome inconsistency and "
        "native nonconvergence have their own counts wherever the descriptor supplies a role. "
        f"Here q is the per-round rate, computed as {formula}. "
        "Bars transform two-sided 95% Clopper–Pearson endpoint intervals. Downward limits "
        "mark the transformed upper bound when no failures were observed. Small horizontal "
        "display offsets keep coincident decoder results at the same physical p visible. "
        "The summary preserves raw interval endpoints outside the transformation domain.\n"
    )


def decoder_builds(inventory):
    builds = {}
    for item in inventory.values():
        for case in item["cases"]:
            adapter, implementation = case["adapter"], case["implementation"]
            libraries = implementation["receipt"]["dependencies"]
            binary = next(
                lib for lib in libraries if lib["module"] == NATIVE_MODULES[adapter]
            )
            build = {
                "profile": implementation["profile"],
                "version": binary["version"],
                "sha256": binary["sha256"],
            }
            if builds.setdefault(adapter, build) != build:
                raise ValueError(f"Native build or preset varies across the smoke data for {adapter}")
    return builds


def observable_rows(rows):
    for row in rows:
        shots = row["shots"]
        for observable, count in enumerate(row["per_observable_errors"]):
            interval = binomtest(count, shots).proportion_ci(confidence_level=0.95, method="exact")
            yield {
                "point_store_id": row["point_store_id"], "decoder_case_id": row["decoder_case_id"],
                "adapter": row["adapter"], "mode": row["mode"], "observable": observable,
                "errors": count, "shots": shots, "endpoint_ler": count / shots,
                "endpoint_ci_low": interval.low, "endpoint_ci_high": interval.high,
            }


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _read_lock(lock_path, rows):
    if lock_path is None:
        return None
    lock_bytes = lock_path.read_bytes()
    lock = json.loads(lock_bytes)
    if lock.get("schema_version") != 1 or lock.get("campaign_schema_version") != 4:
        raise ValueError("Expected a prepared v4 campaign lock")
    files = {"benchmark.lock.json": lock_bytes}
    for key in ("plan", "implementations"):
        name = f"{key}.json"
        member = lock[key]
        if member["path"] != name:
            raise ValueError(f"Unexpected lock member path for {key}")
        payload = lock_path.with_name(name).read_bytes()
        if hashlib.sha256(payload).hexdigest() != member["sha256"]:
            raise ValueError(f"Prepared lock digest differs for {name}")
        files[name] = payload
    points = json.loads(files["plan.json"])["points"]
    allowed = {
        (point["point_store_id"], case["record"]["decoder_case_id"]): point["sample_set_id"]
        for point in points for case in point["cases"]
    }
    if any(allowed.get(case_key(row)) != row["sample_set_id"] for row in rows):
        raise ValueError("Dataset case and sample IDs differ from the supplied campaign lock")
    return files


def _copy_lock(files, output):
    if files is None:
        return None
    output.mkdir(exist_ok=True)
    for name, content in files.items():
        (output / name).write_bytes(content)
    return {name: hashlib.sha256(content).hexdigest() for name, content in files.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, nargs="?")
    parser.add_argument("--family", choices=tuple(FAMILIES))
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-shots", type=int, default=DEFAULT_SHOTS)
    parser.add_argument("--full-grid", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--counts-only", action="store_true")
    modes.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    summary_path = args.output / "summary.json"
    if args.plot_only:
        summary = json.loads(summary_path.read_bytes())
    else:
        if args.dataset is None or args.family is None or args.expected_shots <= 0:
            parser.error("provide a dataset, its family, and a positive shot budget")
        rows, metadata, inventory, resources = recount(
            args.dataset, args.family, args.expected_shots
        )
        verify_grid(rows, args.family, args.full_grid, args.expected_shots)
        lock_files = _read_lock(args.lock, rows)
        args.output.mkdir(parents=True, exist_ok=True)
        summary = {
            "schema_version": 1, "family": args.family, "expected_shots": args.expected_shots,
            "physical_shots": len(inventory) * args.expected_shots,
            "decoder_rows": sum(row["shots"] for row in rows), "rows": rows,
            "decoder_builds": decoder_builds(inventory),
        }
        _write_json(summary_path, summary)
        _write_csv(args.output / "summary.csv", [
            {key: value for key, value in row.items() if key not in (
                "per_observable_errors", "weight",
            )}
            for row in rows
        ])
        _write_csv(args.output / "observables.csv", list(observable_rows(rows)))
        _write_json(args.output / "metadata.json", metadata)
        _write_json(args.output / "resources.json", resources)
        _write_json(args.output / "provenance.json", {
            "dataset": str(args.dataset.resolve()), "inventory": inventory,
            "resolved_plan_sha256": _copy_lock(lock_files, args.output / "resolved"),
            "truth_digest_scheme": "sum modulo 2^256 of little-endian SHA-256 shot/truth hashes",
            "renderer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "verification": "Artifact and raw row verification plus independent paired recount",
        })
    if not args.counts_only:
        figure(summary, args.output / "smoke.pdf")
        (args.output / "caption.md").write_text(caption(summary))
        _write_json(args.output / "review.json", {"state": "AWAITING_USER_REVIEW"})
    print(f"{summary['physical_shots']} physical shots, {summary['decoder_rows']} decoder rows")


if __name__ == "__main__":
    main()
