"""Reduce verified native results and plot the standard MERO-BP smoke cases."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

SURFACE_METRIC = "logical_bit_parity_per_round"
BB_METRIC = "logical_block_survival_per_round"


def per_round(probability: float, rounds: int, metric: str) -> float | None:
    if rounds < 1 or not 0.0 <= probability <= 1.0:
        raise ValueError("expected a probability in [0, 1] and positive rounds")
    if metric == SURFACE_METRIC:
        if probability > 0.5:
            return None
        if rounds == 1 or probability in (0.0, 0.5):
            return probability
        return -0.5 * math.expm1(math.log1p(-2.0 * probability) / rounds)
    if metric == BB_METRIC:
        if rounds == 1 or probability in (0.0, 1.0):
            return probability
        return -math.expm1(math.log1p(-probability) / rounds)
    raise ValueError(f"unsupported metric {metric}")


def metrics(errors: int, shots: int, rounds: int, metric: str) -> dict:
    from scipy.stats import binomtest

    if shots == 0:
        return dict.fromkeys((
            "memory_error_rate", "raw_ci_low", "raw_ci_high",
            "per_round_rate", "per_round_ci_low", "per_round_ci_high", "ci_reason",
        ))
    interval = binomtest(errors, shots).proportion_ci(confidence_level=0.95, method="exact")
    rate = errors / shots
    upper = per_round(interval.high, rounds, metric)
    return {
        "memory_error_rate": rate,
        "raw_ci_low": interval.low,
        "raw_ci_high": interval.high,
        "per_round_rate": per_round(rate, rounds, metric),
        "per_round_ci_low": None if upper is None else per_round(interval.low, rounds, metric),
        "per_round_ci_high": upper,
        "ci_reason": "Raw interval exceeds 0.5" if upper is None else None,
    }


@dataclass
class Counts:
    shots: int = 0
    errors: int = 0
    unconverged: int = 0
    valid_wrong: int = 0
    iteration_sum: int = 0
    iteration_min: int | None = None
    iteration_max: int | None = None
    per_observable: list[int] = field(default_factory=list)

    def __iadd__(self, other: Counts):
        if self.shots and other.shots and len(self.per_observable) != len(other.per_observable):
            raise ValueError("observable count changed within an aggregate")
        self.shots += other.shots
        self.errors += other.errors
        self.unconverged += other.unconverged
        self.valid_wrong += other.valid_wrong
        self.iteration_sum += other.iteration_sum
        if other.iteration_min is not None:
            self.iteration_min = (
                other.iteration_min if self.iteration_min is None
                else min(self.iteration_min, other.iteration_min)
            )
            self.iteration_max = (
                other.iteration_max if self.iteration_max is None
                else max(self.iteration_max, other.iteration_max)
            )
        if other.per_observable:
            if not self.per_observable:
                self.per_observable = [0] * len(other.per_observable)
            for index, error_count in enumerate(other.per_observable):
                self.per_observable[index] += error_count
        return self

    @classmethod
    def from_batch(cls, batch):
        import numpy as np
        from qec_decoder_sim.benchmark.statistics import count_batch

        endpoint = count_batch(batch)
        iterations = batch.decoder.metadata["mero_bp.iterations"]
        converged = batch.decoder.metadata["mero_bp.converged"]
        mismatch = batch.logical_mismatch.any(axis=1)
        return cls(
            shots=endpoint.n,
            errors=endpoint.k,
            unconverged=endpoint.n - int(np.count_nonzero(converged)),
            valid_wrong=int(np.count_nonzero(converged & mismatch)),
            iteration_sum=sum(map(int, iterations)),
            iteration_min=int(iterations.min()) if endpoint.n else None,
            iteration_max=int(iterations.max()) if endpoint.n else None,
            per_observable=list(endpoint.per_observable),
        )

    def to_dict(self):
        return {
            **vars(self),
            "iteration_mean": self.iteration_sum / self.shots if self.shots else None,
        }


def _configuration(path: Path, digest: str):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"replica configuration digest differs: {path}")


def campaign_runs(path: Path):
    manifest = json.loads(path.read_text())
    if manifest["schema_version"] != 1 or manifest["kind"] != "independent_replicas_not_offset_chunks":
        raise ValueError(f"unsupported campaign manifest: {path}")
    indices = set()
    seeds = set()
    for replica in manifest["replicas"]:
        index = replica["replica"]
        seed = replica["root_seed"]
        if index in indices or seed in seeds:
            raise ValueError(f"duplicate replica index or seed: {path}")
        indices.add(index)
        seeds.add(seed)
        _configuration(path.parent / replica["config"], replica["config_sha256"])
        yield Path(replica["durable_path"]), {
            **replica, "base_seed": manifest["base_seed"], "campaign": path.name,
        }


def _family_and_metric(point: dict, configuration: dict, observable_count: int) -> tuple[str, str]:
    if (
        "provider" not in point
        and configuration.get("schema_version") == 1
        and configuration.get("generator") == "stim.surface_code.rotated_memory_z"
        and observable_count == 1
    ):
        return "surface", SURFACE_METRIC
    if (
        point.get("provider") == "builtin.gong_bb_memory"
        and point.get("construction") == "bb72"
        and point["parameters"]["memory_basis"] == "Z"
        and configuration.get("analysis", {}).get("metric") == BB_METRIC
        and observable_count == 12
    ):
        return "BB72", BB_METRIC
    raise ValueError(f"unsupported smoke circuit or metric for native point {point['point_id']}")


def aggregate_runs(runs) -> dict:
    from qec_decoder_sim.benchmark import open_run

    groups = {}
    seen_cases = set()
    seen_paths = set()
    seen_indices = set()
    provenance = []
    all_complete = True
    for path, replica in runs:
        run = open_run(path)
        if run.path in seen_paths:
            raise ValueError(f"duplicate native run path: {path}")
        seen_paths.add(run.path)
        manifest = run.manifest
        summary = run.summary
        points = {item["sample_set_id"]: item for item in manifest["points"]}
        declared = {
            (item["sample_set_id"], item["decoder_case_id"]): item
            for item in manifest["cases"] if item["decoder"] == "mero_bp"
        }
        if not declared:
            raise ValueError(f"native result has no MERO cases: {path}")
        if replica:
            if not summary["complete"] or len(declared) != 1:
                raise ValueError("campaign replicas must have exactly one complete case")
            point = next(iter(points.values()))
            identity = (point["point_id"], replica["base_seed"], replica["replica"])
            if identity in seen_indices or point["sampling_identity"]["root_seed"] != replica["root_seed"]:
                raise ValueError(f"duplicate replica index or mismatched physical seed: {path}")
            if summary["decoder_rows"] != replica["shots"]:
                raise ValueError(f"replica shot count differs from native summary: {path}")
            seen_indices.add(identity)
        case_counts = {}
        for key in declared:
            if key in seen_cases:
                raise ValueError(f"duplicate native sample/case coverage: {key}")
            seen_cases.add(key)
            case_counts[key] = Counts()
        for batch in run.iter_batches(decoder="mero_bp"):
            case_counts[(batch.sample_set_id, batch.decoder_case_id)] += Counts.from_batch(batch)
        after = run.summary
        if after["progress_generation"] != summary["progress_generation"]:
            raise ValueError(f"native result changed during aggregation: {path}")
        summary_rows = {
            (item["sample_set_id"], item["decoder_case_id"]): item
            for item in summary["cases"]
        }
        for key, case in declared.items():
            data = case_counts[key]
            check = summary_rows[key]
            if (data.shots, data.errors) != (check["n"], check["k"]):
                raise ValueError(f"native summary counts disagree with committed rows: {key}")
            point = points[key[0]]
            width = len(data.per_observable) if data.shots else len(point.get("observable_table", [None]))
            family, metric = _family_and_metric(point, manifest["configuration"], width)
            group_key = (
                point["point_id"], key[1], case["view_model_hash"],
                case["descriptor"]["correction_weight"]["model_hash"],
                json.dumps(manifest["source_hashes"], sort_keys=True),
            )
            if group_key not in groups:
                fields = {
                    "family": family,
                    "distance": point["distance"],
                    "rounds": point["rounds"],
                    "p": point["p"],
                    "mode": case["mode"],
                    "case_id": key[1],
                    "metric": metric,
                    "point_id": point["point_id"],
                    "view_model_hash": case["view_model_hash"],
                    "weight_model_hash": group_key[3],
                    "sample_set_ids": [],
                }
                groups[group_key] = (fields, Counts())
            fields, total = groups[group_key]
            fields["sample_set_ids"].append(key[0])
            total += data
        all_complete &= summary["complete"]
        provenance.append({
            "directory": path.name,
            "revision": manifest["revision"],
            "science_id": manifest["science_id"],
            "run_id": manifest["run_id"],
            "progress_generation": summary["progress_generation"],
            "complete": summary["complete"],
            "source_hashes": manifest["source_hashes"],
            "environment": manifest["environment"],
            "points": list(points.values()),
            "replica": replica,
        })
    data = [
        {**fields, **counts.to_dict(), **metrics(
            counts.errors, counts.shots, fields["rounds"], fields["metric"],
        )}
        for fields, counts in groups.values()
    ]
    data.sort(key=lambda item: (item["family"], item["distance"], item["mode"], item["case_id"], item["p"]))
    return {"schema_version": 1, "complete": all_complete, "points": data, "runs": provenance}


def write_summary(path: Path, summary: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
    with path.with_suffix(".csv").open("w", newline="") as target:
        records = summary["points"]
        writer = csv.DictWriter(target, fieldnames=list(records[0]) if records else [], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def plot(summary: dict, pdf: Path):
    import matplotlib

    matplotlib.use("Agg")
    import rsmf
    from matplotlib import ticker

    if not summary["complete"]:
        raise ValueError("final figures require complete native runs")
    style = rsmf.setup(r"\documentclass[twocolumn,10pt]{revtex4-2}")
    figure = style.figure(wide=True, aspect_ratio=0.52)
    axes = figure.subplots(1, 2)
    figure.subplots_adjust(left=0.115, bottom=0.19, right=0.975, top=0.875, wspace=0.42)

    for ax, family in zip(axes, ("surface", "BB72"), strict=True):
        series = {}
        for point in summary["points"]:
            if point["family"] == family:
                key = (point["distance"], point["rounds"], point["mode"])
                series.setdefault(key, []).append(point)
        if not series:
            raise ValueError(f"no {family} data")
        for index, ((distance, rounds, mode), points) in enumerate(sorted(series.items())):
            color = ("#175786", "#af4e20", "#4a7658")[index % 3]
            marker = ("o", "s", "D")[index % 3]
            view = "Z-only" if mode == "z_only" else "XYZ"
            code = fr"$d={distance}$, " if family == "surface" else ""
            label = fr"{code}$r={rounds}$, {view}"
            points.sort(key=lambda point: point["p"])
            detected = [point for point in points if point["per_round_rate"]]
            if detected:
                ax.plot([point["p"] for point in detected],
                        [point["per_round_rate"] for point in detected],
                        color=color, marker=marker, markersize=4, linewidth=1, label=label)
            else:
                ax.plot([], [], color=color, marker=marker, markersize=4, label=label)
            for point in points:
                low = point["per_round_ci_low"]
                high = point["per_round_ci_high"]
                rate = point["per_round_rate"]
                if rate and low is not None and high is not None and low > 0:
                    ax.errorbar(point["p"], rate, yerr=[[rate - low], [high - rate]],
                                fmt="none", color=color, linewidth=0.8, capsize=2)
                elif rate == 0 and high:
                    ax.errorbar(point["p"], high, yerr=high * 0.4, uplims=True,
                                fmt="none", color=color, linewidth=0.8, capsize=2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        grid = sorted({point["p"] for points in series.values() for point in points})
        ax.xaxis.set_major_locator(ticker.FixedLocator(grid))
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda p, _: f"{p:g}"))
        ax.xaxis.set_minor_formatter(ticker.NullFormatter())
        ax.set_xlim(grid[0] * 0.87, grid[-1] * 1.15)
        ax.set_xlabel(r"Physical error probability $p$")
        ax.grid(axis="y", which="major", alpha=0.23)
        ax.legend(loc="best", frameon=False)
    axes[0].set_title("Rotated surface code, Z memory")
    axes[0].set_ylabel("Logical bit parity error per round")
    axes[1].set_title("BB72, Z memory")
    axes[1].set_ylabel("Logical block error per round")
    pdf.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(pdf, metadata={"CreationDate": None, "ModDate": None})
    subprocess.run(
        ["pdftocairo", "-png", "-singlefile", "-r", "180", str(pdf), str(pdf.with_suffix(""))],
        check=True,
    )
    return figure.get_size_inches().tolist()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="*")
    parser.add_argument("--campaign", type=Path, action="append", default=[])
    parser.add_argument("--summary", type=Path, default=Path("artifacts/summary/mero_smoke.json"))
    parser.add_argument("--pdf", type=Path, default=Path("artifacts/figures/mero_smoke.pdf"))
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--counts-only", action="store_true")
    args = parser.parse_args()
    if args.plot_only:
        summary = json.loads(args.summary.read_text())
    else:
        from itertools import chain

        if not args.runs and not args.campaign:
            parser.error("specify native runs or campaign manifests")
        summary = aggregate_runs(chain(
            ((path, None) for path in args.runs),
            *(campaign_runs(path) for path in args.campaign),
        ))
        write_summary(args.summary, summary)
    if not args.counts_only:
        print(json.dumps({"figure_inches": plot(summary, args.pdf), "pdf": str(args.pdf)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
