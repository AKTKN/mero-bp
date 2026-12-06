"""Independent streaming audit of committed sliding-window Parquet shards."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ARM_ID = ("configuration", "decoder_family", "transfer_mode", "clock_policy")
OBSERVABLES = 12
TOTAL_FIELDS = (
    "total_iterations",
    "invalid_commits",
    "invalid_checks",
    "c2v_outputs",
    "v2c_outputs",
    "total_windows",
    "retired_checks",
    "pulses",
    "relay_resets",
    "real_history_samples",
    "padded_history_samples",
    "marginal_updates",
    "copied_bytes",
)
ENDPOINT_FIELDS = (
    "shot_id",
    "sample_set_id",
    *ARM_ID,
    "truth_mask",
    "predicted_mask",
    "mismatch_mask",
    "E",
    "U",
    "W",
    "F",
    "max_window_iterations",
    *TOTAL_FIELDS,
)
HIST_FIELDS = (
    "sample_set_id",
    *ARM_ID,
    "window_index",
    "window_class",
    "commit_blocks",
    "retiring_checks",
    "iterations",
    "full_success",
    "cap_hit",
    "commit_valid",
    "frequency",
    "invalid_checks_sum",
)
PACKED = np.dtype(
    [
        ("truth", "<u2"),
        ("prediction", "<u2"),
        ("outcome", "u1"),
        ("sweeps", "<u4"),
        ("max_window_sweeps", "<u2"),
        ("c2v", "<u8"),
        ("v2c", "<u8"),
        ("invalid_commits", "<u4"),
        ("invalid_checks", "<u4"),
        ("pulses", "<u4"),
        ("relay_resets", "<u4"),
        ("real_history_samples", "<u8"),
        ("padded_history_samples", "<u8"),
    ]
)
ROWS = 4096
SOURCE_BLOCK = 256
KNOWN_STAGES = ("smoke", "pilot", "main", "diagnostics")


def read_json(path):
    return json.loads(Path(path).read_bytes())


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def merged_ranges(spans):
    result = []
    for start, stop in sorted(spans):
        if result and start < result[-1][1]:
            raise ValueError(f"Duplicate completed shot range beginning at {start}")
        if result and start == result[-1][1]:
            result[-1][1] = stop
        else:
            result.append([start, stop])
    return result


@dataclass(frozen=True)
class Arm:
    configuration: str
    decoder_family: str
    transfer_mode: str
    clock_policy: str

    @classmethod
    def from_record(cls, record):
        return cls(*(record[field] for field in ARM_ID))

    def dictionary(self):
        return dict(
            zip(
                ARM_ID,
                (
                    self.configuration,
                    self.decoder_family,
                    self.transfer_mode,
                    self.clock_policy,
                ),
                strict=True,
            )
        )


def _stream(path, fields):
    parquet = pq.ParquetFile(path)
    if set(fields) - set(parquet.schema_arrow.names):
        raise ValueError(f"{path} is missing required columns")
    for batch in parquet.iter_batches(columns=fields, batch_size=ROWS, use_threads=False):
        if any(column.null_count for column in batch.columns):
            raise ValueError(f"Null values in required scientific fields: {path}")
        yield {field: batch.column(field).to_numpy(zero_copy_only=False) for field in fields}


def _groups(data, manifest):
    if not np.all(data["sample_set_id"] == manifest.sample_set_id):
        raise ValueError("Parquet rows use the wrong physical sample set")
    groups = {}
    for row, identity in enumerate(zip(*(data[field] for field in ARM_ID), strict=True)):
        groups.setdefault(Arm(*identity), []).append(row)
    for arm, rows in groups.items():
        if arm not in manifest.arms:
            raise ValueError(f"Parquet rows reference an undeclared arm: {arm}")
        chosen = np.asarray(rows, dtype=np.intp)
        yield (
            arm,
            {
                key: values[chosen]
                for key, values in data.items()
                if key not in (*ARM_ID, "sample_set_id")
            },
        )


@dataclass(frozen=True)
class StageManifest:
    directory: Path
    document: dict
    sha256: str
    name: str
    target_shots: int
    repetitions: int
    sample_set_id: str
    configurations: dict
    arms: tuple[Arm, ...]

    @classmethod
    def load(cls, stage):
        path = stage / "manifest.json"
        payload = path.read_bytes()
        document = json.loads(payload)
        arms = tuple(Arm.from_record(record) for record in document["arms"])
        configurations = {entry["id"]: entry for entry in document["configurations"]}
        if (
            document["stage"] != stage.name
            or stage.name not in KNOWN_STAGES
            or type(document["repetitions"]) is not int
            or document["repetitions"] < 1
            or type(document["target_shots"]) is not int
            or document["target_shots"] < 0
            or not isinstance(document["sample_set_id"], str)
            or not document["sample_set_id"]
            or len(arms) != len(set(arms))
            or len(configurations) != len(document["configurations"])
            or len({(a.configuration, a.decoder_family, a.transfer_mode) for a in arms})
            != len(arms)
            or any(a.configuration not in configurations for a in arms)
        ):
            raise ValueError(f"Invalid stage identity in {path}")
        return cls(
            stage,
            document,
            hashlib.sha256(payload).hexdigest(),
            stage.name,
            document["target_shots"],
            document["repetitions"],
            document["sample_set_id"],
            configurations,
            arms,
        )


class ArmData:
    """One arm's compact scratch stream and aggregate window counts."""

    def __init__(self, manifest, arm, prefix, scratch, index):
        self.arm = arm
        self.manifest = manifest
        self.config = manifest.configurations[arm.configuration]
        self.prefix = prefix
        self.rollup = Counter()
        self.windows = Counter()
        self.hist = Counter()
        self.hist_invalid_checks = Counter()
        self.win_identity = {}
        self.path = scratch / f"{manifest.name}-{index}.analysis"
        self.shots = (
            np.memmap(self.path, mode="w+", dtype=PACKED, shape=(prefix,))
            if prefix
            else np.empty(0, dtype=PACKED)
        )

    @property
    def identity(self):
        return {
            "stage": self.manifest.name,
            "sample_set_id": self.manifest.sample_set_id,
            **self.arm.dictionary(),
            "window": self.config["window"],
            "stride": self.config["stride"],
            "cap": self.config["cap"],
            "repetitions": self.manifest.repetitions,
        }

    def endpoint_batch(self, data, keep):
        for value in (
            "shot_id",
            "truth_mask",
            "predicted_mask",
            "mismatch_mask",
            "max_window_iterations",
            *TOTAL_FIELDS,
        ):
            column = data[value]
            if column.dtype.kind not in "iu" or (column.dtype.kind == "i" and np.any(column < 0)):
                raise ValueError(f"{value} must be an unsigned count or a nonnegative integer")
        cap = self.config["cap"]
        truth, predicted, mask = (
            data[k] for k in ("truth_mask", "predicted_mask", "mismatch_mask")
        )
        error = truth != predicted
        invalid = data["invalid_commits"] > 0
        mismatch = np.bitwise_xor(truth, predicted)
        if (
            np.any((truth >= 1 << OBSERVABLES) | (predicted >= 1 << OBSERVABLES))
            or not np.array_equal(mismatch, mask)
            or not all(
                np.array_equal(data[name], outcome)
                for name, outcome in (
                    ("E", error),
                    ("U", invalid),
                    ("W", error & ~invalid),
                    ("F", error | invalid),
                )
            )
        ):
            raise ValueError(
                "The stored endpoint disagrees with its truth/correction/commit counts"
            )
        if (
            np.any(data["invalid_commits"] > data["total_windows"])
            or np.any(data["invalid_checks"] < data["invalid_commits"])
            or np.any(data["invalid_checks"] > data["retired_checks"])
            or np.any(data["max_window_iterations"] > cap)
            or np.any(data["max_window_iterations"] == 0)
            or np.any(data["total_iterations"] < data["total_windows"])
            or np.any(data["total_iterations"] > cap * data["total_windows"])
            or np.any(data["max_window_iterations"] > data["total_iterations"])
        ):
            raise ValueError("Stored work or commit counters are outside their admissible range")
        delta = Counter({name: int(data[name].sum(dtype=np.uint64)) for name in TOTAL_FIELDS})
        if keep:
            ids = data["shot_id"]
            self.shots["truth"][ids] = truth
            self.shots["prediction"][ids] = predicted
            self.shots["outcome"][ids] = error.astype(np.uint8) + 2 * invalid
            for source, field in (
                ("total_iterations", "sweeps"),
                ("max_window_iterations", "max_window_sweeps"),
                ("c2v_outputs", "c2v"),
                ("v2c_outputs", "v2c"),
            ):
                self.shots[field][ids] = data[source]
            for field in (
                "invalid_commits",
                "invalid_checks",
                "pulses",
                "relay_resets",
                "real_history_samples",
                "padded_history_samples",
            ):
                self.shots[field][ids] = data[field]
            self.rollup.update(delta)
        return delta

    def histogram_batch(self, data, keep):
        totals = Counter()
        for (
            index,
            cls,
            size,
            checks,
            iterations,
            success,
            capped,
            valid,
            frequency,
            invalid_bits,
        ) in zip(*(data[key] for key in HIST_FIELDS[len(ARM_ID) + 1 :]), strict=True):
            index, size, checks, iterations, frequency, invalid_bits = map(
                int, (index, size, checks, iterations, frequency, invalid_bits)
            )
            if (
                cls not in {"initial", "interior", "terminal"}
                or size < 1
                or checks < 0
                or index < 0
                or frequency < 1
                or not 1 <= iterations <= self.config["cap"]
                or (bool(capped) != (iterations == self.config["cap"]))
                or (bool(success) and not bool(valid))
                or (not success and not capped)
                or ((invalid_bits != 0) == bool(valid))
                or invalid_bits > checks * frequency
                or invalid_bits < frequency * (not valid)
            ):
                raise ValueError(f"Invalid histogram row for {self.arm}: window {index}")
            actual_identity = (cls, size, checks)
            declared = self.config.get("windows")
            if declared is not None and (
                index >= len(declared)
                or (size, checks)
                != (declared[index]["commit_blocks"], declared[index]["retiring_checks"])
            ):
                raise ValueError(f"Window {index} differs from the immutable temporal plan")
            if self.win_identity.setdefault(index, actual_identity) != actual_identity:
                raise ValueError(
                    "The structural identity of a physical window changed across shots"
                )
            totals["total_windows"] += frequency
            totals["total_iterations"] += frequency * iterations
            totals["invalid_commits"] += frequency * (not valid)
            totals["invalid_checks"] += invalid_bits
            totals["retired_checks"] += frequency * checks
            if declared is not None:
                totals["dense_direction_outputs"] += (
                    frequency * iterations * declared[index]["edges"]
                )
            totals[("position", index)] += frequency
            if keep:
                bucket = (index, iterations, bool(success), bool(capped), bool(valid))
                self.hist[bucket] += frequency
                self.hist_invalid_checks[bucket] += invalid_bits
                self.windows[index, "invalid_checks"] += invalid_bits
                self.windows[index, "invalid_commits"] += frequency * (not valid)
                self.windows[index, "windows"] += frequency
                self.windows[index, "full_success"] += frequency * bool(success)
                self.windows[index, "early_success"] += frequency * (
                    bool(success) and not bool(capped)
                )
                self.windows[index, "cap_hits"] += frequency * bool(capped)
        return totals

    def final_check(self):
        if not self.prefix:
            return
        positions = {
            index: counts for (index, key), counts in self.windows.items() if key == "windows"
        }
        if (
            not positions
            or set(positions) != set(range(len(positions)))
            or set(positions.values()) != {self.prefix}
        ):
            raise ValueError(f"Window histograms lack a physical stream position for {self.arm}")
        sizes = [self.win_identity[i][1] for i in range(len(positions))]
        expected = self.manifest.repetitions + 1
        if (
            sum(sizes) != expected
            or any(size != self.config["stride"] for size in sizes[:-1])
            or sizes[-1] > self.config["window"]
            or self.win_identity[len(positions) - 1][0] != "terminal"
            or (len(positions) > 1 and self.win_identity[0][0] != "initial")
            or any(self.win_identity[i][0] != "interior" for i in range(1, len(positions) - 1))
        ):
            raise ValueError(
                f"Unexpected commit plan for {self.arm}: {sizes}; expected {expected} blocks"
            )
        if (
            self.manifest.repetitions == 48
            and (self.config["window"], self.config["stride"]) == (6, 1)
            and sizes != [1] * 43 + [6]
        ):
            raise ValueError(
                "Primary BB144 commit plan differs from 43 one-block commits plus terminal six"
            )
        if not self.hist:
            raise ValueError("Endpoint rows lack window histograms")


@dataclass(frozen=True)
class Shard:
    path: Path
    start: int
    stop: int
    receipt: dict


def read_shards(manifest, *, limit=None):
    shards = []
    paths = sorted((manifest.directory / "shards").glob("[0-9]*"))
    directories = (path for path in paths if path.is_dir() and path.name.isdecimal())
    for directory in islice(directories, limit):
        receipt = read_json(directory / "receipt.json")
        start, stop = receipt["start"], receipt["stop"]
        if (
            type(start) is not int
            or type(stop) is not int
            or f"{start:09d}" != directory.name
            or not 0 <= start < stop <= manifest.target_shots
            or start // SOURCE_BLOCK != (stop - 1) // SOURCE_BLOCK
            or receipt["sample_set_id"] != manifest.sample_set_id
        ):
            raise ValueError(f"Invalid ready-shard receipt: {directory}")
        for filename in ("shot_metrics.parquet", "window_iteration_histograms.parquet"):
            path = directory / filename
            if not path.is_file():
                raise ValueError(f"Receipt has no committed {filename}: {directory}")
            if receipt["sha256"][filename] != sha256(path):
                raise ValueError(f"Stored Parquet SHA-256 mismatch: {path}")
        shards.append(Shard(directory, start, stop, receipt))
    return sorted(shards, key=lambda shard: shard.start)


def audit_shard(shard, manifest, data_by_arm, prefix):
    n = shard.stop - shard.start
    keeps = shard.stop <= prefix
    visited = {arm: np.zeros(n, dtype=bool) for arm in manifest.arms}
    truth = np.empty(n, dtype=np.uint16)
    seen_truth = np.zeros(n, dtype=bool)
    totals = {arm: Counter() for arm in manifest.arms}
    for data in _stream(shard.path / "shot_metrics.parquet", ENDPOINT_FIELDS):
        for arm, block in _groups(data, manifest):
            shots = block["shot_id"]
            if not np.all((shots >= shard.start) & (shots < shard.stop)) or len(
                np.unique(shots)
            ) != len(shots):
                raise ValueError(f"Bad or duplicate physical IDs for {shard.path}/{arm}")
            local = (shots - shard.start).astype(np.intp)
            if np.any(visited[arm][local]):
                raise ValueError(
                    f"Multiple endpoint rows for one physical ID at {shard.path}/{arm}"
                )
            if np.any(seen_truth[local] & (truth[local] != block["truth_mask"])):
                raise ValueError(
                    "Identical sample-set and shot IDs have different observable truth"
                )
            truth[local] = block["truth_mask"]
            seen_truth[local] = True
            visited[arm][local] = True
            totals[arm].update(data_by_arm[arm].endpoint_batch(block, keeps))
    if not all(np.all(mask) for mask in visited.values()):
        raise ValueError(f"One or more arms lack a full physical-ID range in {shard.path}")
    windows = {arm: Counter() for arm in manifest.arms}
    for data in _stream(shard.path / "window_iteration_histograms.parquet", HIST_FIELDS):
        for arm, block in _groups(data, manifest):
            windows[arm].update(data_by_arm[arm].histogram_batch(block, keeps))
    for arm, window_counts in windows.items():
        for noun in (
            "total_windows",
            "total_iterations",
            "invalid_commits",
            "invalid_checks",
            "retired_checks",
        ):
            if window_counts[noun] != totals[arm][noun]:
                raise ValueError(
                    f"Endpoint and window {noun} counts disagree at {shard.path}/{arm}"
                )
        if "dense_direction_outputs" in window_counts:
            dense = window_counts["dense_direction_outputs"]
            for direction in ("c2v_outputs", "v2c_outputs"):
                actual = totals[arm][direction]
                if actual > dense or (arm.transfer_mode != "full_state_active" and actual != dense):
                    raise ValueError(
                        f"Edge-output counter disagrees with the complete-sweep workload: {shard.path}/{arm}"
                    )
            if keeps:
                data_by_arm[arm].rollup["virtual_dense_edge_outputs"] += 2 * dense
        positions = [value for key, value in window_counts.items() if isinstance(key, tuple)]
        if not positions or set(positions) != {n}:
            raise ValueError(
                f"Histogram failed to account for all shots at a position in {shard.path}/{arm}"
            )


@dataclass(frozen=True)
class StageData:
    manifest: StageManifest
    all_ranges: list
    prefix: int
    shards: list
    arms: dict

    @classmethod
    def load(cls, directory, scratch):
        manifest = StageManifest.load(directory)
        shards = read_shards(manifest)
        ranges = merged_ranges((s.start, s.stop) for s in shards)
        prefix = ranges[0][1] if ranges and ranges[0][0] == 0 else 0
        data = {
            arm: ArmData(manifest, arm, prefix, scratch, i) for i, arm in enumerate(manifest.arms)
        }
        for shard in shards:
            audit_shard(shard, manifest, data, prefix)
        for arm in data.values():
            arm.final_check()
        return cls(manifest, ranges, prefix, shards, data)
