"""Verify committed shared-matrix counts and compare bounded pilot records."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from bisect import bisect_left
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np
from mero_bp.benchmark.analyze import BB_METRIC, SURFACE_METRIC, per_round
from qec_decoder_sim.benchmark import open_dataset
from scipy.stats import binomtest

_ROLE_COUNTS = (
    "syndrome_inconsistent_count",
    "logical_or_syndrome_inconsistent_count",
    "native_nonconverged_count",
)
_WEIGHT = {
    "formula": "prior_log_odds_sum",
    "variable_domain": "dem_matrix_variable",
    "probability_source": "dem_matrix_original_priors",
    "log_base": "e",
}
_INTERVALS = {"clopper_pearson": "exact", "wilson": "wilson"}
_MAX_COMPARE_SHOTS = 128


def _digest(payload):
    return hashlib.sha256(payload).hexdigest()


def _key(row):
    return row["point_store_id"], row["decoder_case_id"]


def _read_lock(path):
    """Authenticate the portable plan and implementation receipts for this report."""
    body = path.read_bytes()
    lock = json.loads(body)
    if lock["schema_version"] != 1 or lock["campaign_schema_version"] != 4:
        raise ValueError("Expected an extended schema-4 benchmark lock")
    files = {}
    for name in ("plan", "implementations"):
        reference = lock[name]
        if reference["path"] != f"{name}.json":
            raise ValueError(f"Unexpected prepared {name} path")
        payload = path.with_name(reference["path"]).read_bytes()
        if _digest(payload) != reference["sha256"]:
            raise ValueError(f"Prepared {name} digest differs from the lock")
        files[name] = json.loads(payload)
    if any(item["schema_version"] != 1 for item in files.values()):
        raise ValueError("Unsupported prepared plan or implementation receipt")
    return (
        _digest(body),
        lock,
        {point["point_store_id"]: point for point in files["plan"]["points"]},
    )


def _snapshots(dataset, points, *, expected_shots=None):
    """Open authenticated case snapshots and require all planned cases per selected point."""
    verified = {_key(row): row for row in dataset.verify(rows_per_batch=512).to_pylist()}
    planned_cases = {
        store: {case["record"]["decoder_case_id"]: case["record"] for case in point["cases"]}
        for store, point in points.items()
    }
    cases = defaultdict(dict)
    for case in dataset.iter_cases():
        store, case_id = key = _key(case.row)
        if key not in verified or verified[key]["progress_sha256"] != case.progress_sha256:
            raise ValueError("The dataset changed between verification and analysis")
        if store not in planned_cases:
            raise ValueError(f"Point store {store} is absent from the supplied lock")
        snapshots = cases[store]
        if case_id not in planned_cases[store]:
            continue
        snapshots[case_id] = case
        if expected_shots is not None and (
            case.row["shots"] != expected_shots
            or not case.row["complete"]
            or case.row["interval_method"] != "clopper_pearson"
            or case.row["confidence_level"] != 0.95
        ):
            raise ValueError(f"Expected {expected_shots} complete fixed-pilot shots for {key}")
    if not cases:
        raise ValueError("The dataset has no verified committed cases")
    for store_id, snapshots in cases.items():
        point = points[store_id]
        planned = planned_cases[store_id]
        if planned.keys() != snapshots.keys():
            raise ValueError(f"The dataset case inventory disagrees with the lock for {store_id}")
        for case_id, snapshot in snapshots.items():
            if snapshot.row["sample_set_id"] != point["sample_set_id"]:
                raise ValueError(f"The dataset sample set disagrees with the lock for {store_id}")
            record = snapshot.state.record
            locked = planned[case_id]
            if any(record[key] != locked[key] for key in ("view", "descriptor", "implementation")):
                raise ValueError(f"Prepared and committed scientific receipts differ for {case_id}")
    return cases


def _extend_coverage(ranges, start, stop):
    """Coalesce disjoint ranges independent of Parquet compaction order."""
    index = bisect_left(ranges, (start,))
    left = right = index
    if left:
        previous_start, previous_stop = ranges[left - 1]
        if previous_stop > start:
            raise ValueError("Duplicate committed shot IDs")
        if previous_stop == start:
            start = previous_start
            left -= 1
    if right < len(ranges):
        next_start, next_stop = ranges[right]
        if next_start < stop:
            raise ValueError("Duplicate committed shot IDs")
        if next_start == stop:
            stop = next_stop
            right += 1
    ranges[left:right] = [(start, stop)]


def _verify_batch(batch, case):
    if (
        batch.sample_set_id != case.row["sample_set_id"]
        or batch.progress_generation != case.progress_generation
        or not np.array_equal(batch.shot_id, np.arange(batch.shot_start, batch.shot_stop))
    ):
        raise ValueError("The committed batch has inconsistent shot IDs or snapshot identity")


def _interval(row, errors, shots, width):
    method = row["interval_method"]
    metric = row["analysis_metric"]
    rounds = row["rounds"]
    if metric == SURFACE_METRIC and width != 1:
        raise ValueError("Parity-per-round analysis requires one tracked observable")
    values = (None, None, None)
    if shots:
        ci = binomtest(errors, shots).proportion_ci(row["confidence_level"], _INTERVALS[method])
        values = errors / shots, ci.low, ci.high
    converted = (
        tuple(per_round(value, rounds, metric) if value is not None else None for value in values)
        if metric in (BB_METRIC, SURFACE_METRIC)
        else (None, None, None)
    )
    return {
        **dict(
            zip(("logical_error_rate", "endpoint_ci_low", "endpoint_ci_high"), values, strict=True)
        ),
        **dict(
            zip(
                ("logical_per_round", "per_round_ci_low", "per_round_ci_high"),
                converted,
                strict=True,
            )
        ),
        "per_round_interval_reason": (
            "Endpoint outside the parity branch"
            if metric == SURFACE_METRIC and shots and any(value is None for value in converted)
            else None
        ),
        "analysis_metric": metric,
        "interval_method": method,
        "confidence_level": row["confidence_level"],
    }


class CaseTally:
    """Count logical outcomes and declared scalar diagnostics from raw batches."""

    def __init__(self, case, paired_prefix):
        self.case = case
        self.record = case.state.record
        self.prefix = paired_prefix
        descriptor = self.record["descriptor"]
        self.roles = dict(descriptor.get("metadata_roles", ()))
        self.fields = {item["name"]: item for item in descriptor["metadata_schema"]["fields"]}
        self.units = dict(descriptor.get("iteration_units", ()))
        self.num_observables = self.record["view"]["num_observables"]
        self.per_observable = [0] * self.num_observables
        self.syndrome = 0 if "syndrome_consistent" in self.roles else None
        self.union = self.syndrome
        self.native = 0 if "native_converged" in self.roles else None
        self.shots = self.errors = self.truth = 0
        self.coverage = []
        self.counters = {}
        self.categories = defaultdict(Counter)
        self.weight_bounds = None
        weight = descriptor["correction_weight"]
        self.model = self.record["view"]["matrix_model_hash"]
        if weight != {**_WEIGHT, "model_hash": self.model}:
            raise ValueError("Expected original-prior cost on the exact common matrix")
        if _digest(case.read_case_artifact("weight.json")) != self.model:
            raise ValueError("The verified matrix artifact disagrees with its model identity")
        self.transport = None
        if "transport.json" in self.record["artifacts"]:
            receipt = json.loads(case.read_case_artifact("transport.json"))
            dem = case.read_case_artifact("transport.dem")
            if receipt["model_hash"] != self.model or receipt["dem_sha256"] != _digest(dem):
                raise ValueError("The decoder transport disagrees with its common matrix receipt")
            self.transport = receipt
        self.execution_policy = None
        if case.row["adapter"] in {"beamsearch_upstream_matrix", "beamsearch_stock_matrix"}:
            self.execution_policy = self.record["parameters"]["native_lifecycle"]
        if case.row["adapter"] == "tesseract_upstream_matrix":
            if self.transport is None:
                raise ValueError("Official Tesseract requires its verified transport receipt")
            self.execution_policy = self.transport["execution_policy"]
            versions = {
                dependency["version"]
                for dependency in self.record["implementation"]["receipt"]["dependencies"]
                if dependency["distribution"] == "tesseract-decoder"
            }
            if versions != {self.transport["native_version"]}:
                raise ValueError("Tesseract transport version differs from the case implementation")

    def ingest(self, batch):
        _verify_batch(batch, self.case)
        _extend_coverage(self.coverage, batch.shot_start, batch.shot_stop)
        difference = batch.actual_obs_value ^ batch.decoder.estimated_obs_value
        mismatch = difference.any(axis=1)
        self.shots += batch.count
        self.errors += int(np.count_nonzero(mismatch))
        self.per_observable = [
            old + int(count)
            for old, count in zip(
                self.per_observable, np.count_nonzero(difference, axis=0), strict=True
            )
        ]
        # The common prefix remains paired even when adaptive cases have unequal counts.
        for shot, truth in zip(batch.shot_id, batch.actual_obs_value, strict=True):
            if shot < self.prefix:
                leaf = hashlib.sha256(int(shot).to_bytes(8, "little") + truth.tobytes())
                self.truth += int.from_bytes(leaf.digest(), "little")
        weights = batch.decoder.correction_weight
        if weights.dtype != np.float64 or not np.isfinite(weights).all() or np.any(weights < 0):
            raise ValueError("Invalid original-prior matrix costs in committed rows")
        low, high = float(weights.min()), float(weights.max())
        if self.weight_bounds is not None:
            low, high = min(low, self.weight_bounds[0]), max(high, self.weight_bounds[1])
        self.weight_bounds = low, high

        metadata = batch.decoder.metadata
        if metadata.keys() != self.fields.keys():
            raise ValueError("Committed metadata fields differ from the descriptor")
        if self.syndrome is not None:
            inconsistent = ~metadata[self.roles["syndrome_consistent"]]
            self.syndrome += int(np.count_nonzero(inconsistent))
            self.union += int(np.count_nonzero(mismatch | inconsistent))
        if self.native is not None:
            self.native += int(np.count_nonzero(~metadata[self.roles["native_converged"]]))
        for name, column in metadata.items():
            field = self.fields[name]
            if column.dtype != np.dtype(field["dtype"]) or column.shape != (
                batch.count,
                *field["trailing_shape"],
            ):
                raise ValueError(f"Invalid shape or dtype for {name}")
            if column.ndim != 1:
                continue
            if column.dtype.kind in "iu" and (name in self.units or field.get("unit")):
                minimum, maximum, total = self.counters.get(name, (None, None, 0))
                low, high = int(column.min()), int(column.max())
                self.counters[name] = (
                    low if minimum is None else min(minimum, low),
                    high if maximum is None else max(maximum, high),
                    total + sum(map(int, column)),
                )
            elif column.dtype.kind in "bu" and column.dtype.itemsize == 1:
                if column.dtype.kind == "b" and name not in self.categories:
                    self.categories[name].update({"true": 0, "false": 0})
                items, counts = np.unique(column, return_counts=True)
                self.categories[name].update(
                    {
                        str(value.item()).lower(): int(n)
                        for value, n in zip(items, counts, strict=True)
                    }
                )

    def summarize(self):
        observed = {
            "shots": self.shots,
            "errors": self.errors,
            "per_observable_errors": self.per_observable,
            **dict(zip(_ROLE_COUNTS, (self.syndrome, self.union, self.native), strict=True)),
        }
        expected = [(0, self.shots)] if self.shots else []
        row = self.case.row
        if self.coverage != expected or any(row.get(key) != val for key, val in observed.items()):
            raise ValueError(
                f"Independent scientific tally disagrees with committed case {_key(row)}"
            )
        identity = {
            key: row[key]
            for key in (
                "physical_point_id",
                "point_store_id",
                "sample_set_id",
                "decoder_case_id",
                "decoder",
                "adapter",
                "mode",
                "construction",
                "provider",
                "rounds",
                "p",
                "complete",
                "progress_generation",
                "progress_sha256",
            )
        }
        summary = {
            **identity,
            **observed,
            **_interval(row, self.errors, self.shots, self.num_observables),
            **{
                name.removesuffix("_count") + "_rate": observed[name] / self.shots
                if observed[name] is not None and self.shots
                else None
                for name in _ROLE_COUNTS
            },
            "common_prefix_shots": self.prefix,
            "paired_truth_digest": (self.truth % (1 << 256)).to_bytes(32, "little").hex(),
            "matrix_model_hash": self.model,
            "view_model_hash": self.record["view"]["model_hash"],
            "correction_weight": self.record["descriptor"]["correction_weight"],
            "correction_weight_range": self.weight_bounds,
            "transport_receipt": self.transport,
            "execution_policy": self.execution_policy,
            "parameters": self.record["parameters"],
            "implementation": self.record["implementation"],
            "metadata_roles": self.roles,
            "metadata_schema": self.record["descriptor"]["metadata_schema"],
            "work_counters": {
                name: {
                    "unit": self.units.get(name, self.fields[name].get("unit")),
                    "description": self.fields[name]["description"],
                    "observations": self.shots,
                    "minimum": low,
                    "maximum": high,
                    "total": total,
                    "mean": total / self.shots,
                }
                for name, (low, high, total) in self.counters.items()
            }
            or (None if self.execution_policy is not None else {}),
            "categorical_metadata": {
                name: {"meaning": self.fields[name]["description"], "counts": counts}
                for name, counts in self.categories.items()
            },
        }
        return summary


def _recount(dataset, snapshots):
    groups = {}
    for point, cases in snapshots.items():
        prefix = min(case.row["shots"] for case in cases.values())
        groups[point] = {case_id: CaseTally(case, prefix) for case_id, case in cases.items()}
    for point, batches in groupby(
        dataset.iter_batches(rows_per_batch=512), lambda batch: batch.point_store_id
    ):
        for batch in batches:
            tally = groups[point].get(batch.decoder_case_id)
            if tally is not None:
                tally.ingest(batch)
    rows = []
    for tallies in groups.values():
        point_rows = [tally.summarize() for tally in tallies.values()]
        if len({row["paired_truth_digest"] for row in point_rows}) != 1:
            raise ValueError("Physical truth differs across the paired cases")
        models = defaultdict(set)
        for row in point_rows:
            models[row["mode"]].add(row["matrix_model_hash"])
        if any(len(values) != 1 for values in models.values()):
            raise ValueError("Decoder cases in one view do not share identical matrix costs")
        rows.extend(point_rows)
    return sorted(rows, key=lambda row: (row["point_store_id"], row["mode"], row["adapter"]))


def _canonical_value(value):
    data = np.asarray(value)
    little = data.dtype.newbyteorder("<")
    return little.str, data.shape, data.astype(little, copy=False).tobytes()


def _canonical_rows(dataset, case, stop):
    """Read exact scientific values by sample, case and shot in a bounded pilot."""
    point, case_id = _key(case.row)
    for batch in dataset.iter_batches(
        rows_per_batch=_MAX_COMPARE_SHOTS, point_store_id=point, decoder_case_id=case_id
    ):
        _verify_batch(batch, case)
        for index, shot_id in enumerate(batch.shot_id):
            if shot_id < stop:
                values = (
                    _canonical_value(batch.actual_obs_value[index]),
                    _canonical_value(batch.decoder.estimated_obs_value[index]),
                    _canonical_value(batch.decoder.correction_weight[index]),
                    tuple(
                        (name, _canonical_value(column[index]))
                        for name, column in sorted(batch.decoder.metadata.items())
                    ),
                )
                yield (batch.sample_set_id, case_id, int(shot_id)), values


def _compare(dataset, snapshots, reference, reference_cases, prefix):
    if snapshots.keys() != reference_cases.keys():
        raise ValueError("Pilot comparison point inventories differ")
    matched = 0
    for point, cases in snapshots.items():
        if cases.keys() != reference_cases[point].keys():
            raise ValueError(f"Pilot comparison case inventories differ for {point}")
        for case_id, case in cases.items():
            other = reference_cases[point][case_id]
            primary_count, other_count = case.row["shots"], other.row["shots"]
            if not (0 < other_count <= primary_count <= _MAX_COMPARE_SHOTS):
                raise ValueError("Comparison supports committed pilots of at most 128 shots")
            if not prefix and primary_count != other_count:
                raise ValueError("The independent full run has a different shot count")
            original = dict(_canonical_rows(reference, other, other_count))
            if len(original) != other_count:
                raise ValueError(
                    "The reference pilot does not have the requested global-shot prefix"
                )
            for key, values in _canonical_rows(dataset, case, other_count):
                if original.pop(key, None) != values:
                    raise ValueError(f"Scientific row mismatch for {key}")
                matched += 1
            if original:
                raise ValueError("The compared dataset is missing committed reference shots")
    return {
        "dataset": str(reference.path),
        "matched_rows": matched,
        "scope": "accepted_prefix" if prefix else "all_committed_rows",
    }


def _resources(dataset, snapshots, lock_sha):
    result = {}
    for path in (dataset.path / "points").glob("*/progress.json"):
        progress = json.loads(path.read_bytes())
        store = progress["run_id"]
        if store not in snapshots:
            continue
        witness = next(iter(snapshots[store].values()))
        if witness.progress_sha256 != progress["progress_sha256"]:
            raise ValueError(f"Point progress changed during recount: {path}")
        runtime = progress.get("runtime")
        segments = progress["segments"]
        rows = sum(segment["rows"] for segment in segments)
        observed = runtime.get("observations", {}) if runtime else {}
        seconds = observed.get("wall_seconds")
        result[store] = {
            "segments": len(segments),
            "parquet_bytes": sum(item["size"] for item in segments),
            "committed_decoder_rows": rows,
            "selected_decoder_rows": sum(case.row["shots"] for case in snapshots[store].values()),
            "stored_other_case_ids": sorted(set(progress["cases"]) - snapshots[store].keys()),
            "runtime": runtime,
            "committed_decoder_rows_per_wall_second": rows / seconds if seconds else None,
        }
    if result.keys() != snapshots.keys():
        raise ValueError("Verified point progress receipts are missing")
    executions = []
    for path in sorted((dataset.path / "executions").glob("*/execution.json")):
        record = json.loads(path.read_bytes())
        if record["campaign_lock_sha256"] == lock_sha:
            executions.append(record)
    return result, executions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-shots", type=int)
    parser.add_argument("--compare", type=Path, help="Uninterrupted run with the same full budget")
    parser.add_argument(
        "--prefix", type=Path, help="Original accepted prefix captured before resume"
    )
    args = parser.parse_args()
    if args.expected_shots is not None and args.expected_shots <= 0:
        parser.error("expected shots must be positive")
    dataset = open_dataset(args.dataset)
    if args.output.resolve().is_relative_to(dataset.path.resolve()):
        parser.error("put the report outside the durable dataset")
    lock_sha, lock, points = _read_lock(args.lock)
    cases = _snapshots(dataset, points, expected_shots=args.expected_shots)
    rows = _recount(dataset, cases)
    comparisons = []
    for name, prefix in ((args.compare, False), (args.prefix, True)):
        if name is None:
            continue
        reference = open_dataset(name)
        if args.output.resolve().is_relative_to(reference.path.resolve()):
            parser.error("put the report outside the reference datasets")
        comparisons.append(
            _compare(
                dataset,
                cases,
                reference,
                _snapshots(
                    reference, points, expected_shots=None if prefix else args.expected_shots
                ),
                prefix,
            )
        )
    resources, executions = _resources(dataset, cases, lock_sha)
    summary = {
        "schema_version": 1,
        "dataset": str(dataset.path),
        "experiment": lock["experiment"],
        "campaign_lock_sha256": lock_sha,
        "points": len(cases),
        "paired_physical_shots": sum(
            min(case.row["shots"] for case in snapshots.values()) for snapshots in cases.values()
        ),
        "decoder_rows": sum(row["shots"] for row in rows),
        "cases": rows,
        "prepared_sources": {
            point: {
                name: points[point][name]
                for name in ("source", "source_id", "input", "sampling", "sampling_identity")
            }
            for point in sorted(cases)
        },
        "resources": resources,
        "executions": executions,
        "comparisons": comparisons,
    }

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    excluded = {
        "parameters",
        "implementation",
        "metadata_schema",
        "work_counters",
        "categorical_metadata",
        "transport_receipt",
    }
    columns = [key for key in rows[0] if key not in excluded]
    with (args.output / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(row[key], sort_keys=True)
                    if isinstance(row[key], (list, tuple, dict))
                    else row[key]
                    for key in columns
                }
            )
    print(
        json.dumps(
            {
                "points": summary["points"],
                "paired_physical_shots": summary["paired_physical_shots"],
                "decoder_rows": summary["decoder_rows"],
                "comparisons": comparisons,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
