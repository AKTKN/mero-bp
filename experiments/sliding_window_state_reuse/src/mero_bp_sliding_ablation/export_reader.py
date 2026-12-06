"""Read and reconcile bounded lanes of committed Parquet shards."""

from __future__ import annotations

import multiprocessing
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import copy

from .analysis_reader import (
    SOURCE_BLOCK,
    ArmData,
    StageData,
    StageManifest,
    audit_shard,
    merged_ranges,
    read_json,
    read_shards,
)


def lane_audit(shards):
    manifest, arms, prefix = LANE_CONTEXT
    local = {arm: copy(data) for arm, data in arms.items()}
    for data in local.values():
        data.rollup = Counter()
        data.windows = Counter()
        data.hist = Counter()
        data.hist_invalid_checks = Counter()
        data.win_identity = {}
    for shard in shards:
        audit_shard(shard, manifest, local, prefix)
    return [
        (arm, data.rollup, data.windows, data.hist, data.hist_invalid_checks, data.win_identity)
        for arm, data in local.items()
    ]


def setup_lane(manifest, arms, prefix):
    global LANE_CONTEXT
    LANE_CONTEXT = manifest, arms, prefix


def merge_lane(arms, result):
    for arm, rollup, windows, hist, invalid, identity in result:
        data = arms[arm]
        data.rollup.update(rollup)
        data.windows.update(windows)
        data.hist.update(hist)
        data.hist_invalid_checks.update(invalid)
        for index, plan in identity.items():
            if data.win_identity.setdefault(index, plan) != plan:
                raise ValueError(f"Window identity changed across shards for {arm}, index {index}")


def load_stage(directory, scratch, workers, *, pilot_blocks=None):
    manifest = StageManifest.load(directory)
    shards = read_shards(manifest, limit=pilot_blocks)
    for shard in shards:
        if shard.start % SOURCE_BLOCK or shard.stop != min(
            shard.start + SOURCE_BLOCK, manifest.target_shots
        ):
            raise ValueError(f"Incomplete physical source block: {shard.path}")
    ranges = merged_ranges((shard.start, shard.stop) for shard in shards)
    if len(ranges) != 1 or ranges[0][0] != 0:
        raise ValueError(
            f"{manifest.name} does not provide a nonempty contiguous prefix from shot zero"
        )
    prefix = ranges[0][1]
    if pilot_blocks is None:
        ledger = read_json(directory / "completion_ledger.json")
        expected_ranges = [[shard.start, shard.stop] for shard in shards]
        if (
            prefix != manifest.target_shots
            or ledger["ranges"] != expected_ranges
            or ledger["common_prefix"] != prefix
            or ledger["completed_shots"] != prefix
            or ledger["target_shots"] != prefix
            or ledger["completed_decoder_streams"] != prefix * len(manifest.arms)
        ):
            raise ValueError(
                f"{manifest.name} is incomplete or its receipts disagree with the ledger"
            )
    arms = {
        arm: ArmData(manifest, arm, prefix, scratch, index)
        for index, arm in enumerate(manifest.arms)
    }
    # Forked audit lanes own disjoint global shot-ID intervals. Their memmap
    # stores are shared and their histogram counters are private until merged.
    lane_count = min(workers, len(shards))
    print(
        f"Auditing {manifest.name}: {len(shards):,} shards, {prefix:,} shots, {lane_count} lanes",
        flush=True,
    )
    if lane_count == 1:
        setup_lane(manifest, arms, prefix)
        merge_lane(arms, lane_audit(shards))
        setup_lane(None, None, None)
    else:
        with ProcessPoolExecutor(
            max_workers=lane_count,
            mp_context=multiprocessing.get_context("fork"),
            initializer=setup_lane,
            initargs=(manifest, arms, prefix),
        ) as pool:
            futures = [
                pool.submit(lane_audit, shards[index::lane_count]) for index in range(lane_count)
            ]
            for completed in as_completed(futures):
                merge_lane(arms, completed.result())
        # Worker writes are visible via the shared mmaps before validation.
    for data in arms.values():
        data.final_check()
    print(f"Audited {manifest.name}: {prefix * len(arms):,} paired endpoint rows", flush=True)
    return StageData(manifest, ranges, prefix, shards, arms)
