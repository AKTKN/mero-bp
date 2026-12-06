"""Independent small count fixtures for the sliding analysis and shard audit."""

import csv
import json
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from mero_bp_sliding_ablation.analysis import (
    FAMILIES,
    MAIN_CONFIGURATION,
    POLICY_ROLES,
    analyze,
    arm_row,
    comparison,
    stage_complete,
)
from mero_bp_sliding_ablation.analysis_reader import StageData, StageManifest, sha256
from mero_bp_sliding_ablation.analysis_stats import exact_interval, nearest_rank_p99, per_round

CONFIG = "W3_F1_B2"
SAMPLE = "sample-1"
ARMS = [
    {
        "configuration": CONFIG,
        "decoder_family": "standard",
        "transfer_mode": mode,
        "clock_policy": "window_local",
    }
    for mode in ("cold", "messages")
]


def write_parquet(path, rows):
    pq.write_table(pa.Table.from_pylist(rows), path)


def stage(root):
    folder = root / "smoke"
    folder.mkdir()
    (folder / "manifest.json").write_text(
        json.dumps(
            {
                "stage": "smoke",
                "target_shots": 8,
                "repetitions": 6,
                "identity": {},
                "sample_set_id": SAMPLE,
                "arms": ARMS,
                "configurations": [{"id": CONFIG, "window": 3, "stride": 1, "cap": 2}],
            }
        )
    )
    return folder


def shard(folder, start, stop, *, corrupt_truth=False, missing_row=False):
    ready = folder / "shards" / f"{start:09d}"
    ready.mkdir(parents=True)
    shots, windows = [], []
    for arm in ARMS:
        for shot in range(start, stop):
            cold = arm["transfer_mode"] == "cold"
            e = (shot % 4) in ((1, 3) if cold else (2, 3))
            u = (shot % 4) in ((2, 3) if cold else (0, 3))
            truth = (shot % 2) + (int(corrupt_truth and not cold) << 1)
            if not (missing_row and not cold and shot == start):
                shots.append(
                    {
                        **arm,
                        "sample_set_id": SAMPLE,
                        "shot_id": shot,
                        "truth_mask": truth,
                        "predicted_mask": truth ^ int(e),
                        "mismatch_mask": int(e),
                        "E": e,
                        "U": u,
                        "W": e and not u,
                        "F": e or u,
                        "total_iterations": 5 + u,
                        "max_window_iterations": 1 + u,
                        "invalid_commits": int(u),
                        "invalid_checks": int(u),
                        "c2v_outputs": 10 * (5 + u),
                        "v2c_outputs": 10 * (5 + u),
                        "total_windows": 5,
                        "retired_checks": 14,
                        "pulses": 0,
                        "relay_resets": 0,
                        "real_history_samples": 0,
                        "padded_history_samples": 0,
                        "marginal_updates": 3 * (5 + u),
                        "copied_bytes": 128 * (not cold),
                    }
                )
            for index in range(5):
                invalid = u and index == 0
                terminal = index == 4
                windows.append(
                    {
                        **arm,
                        "sample_set_id": SAMPLE,
                        "window_index": index,
                        "window_class": "initial"
                        if index == 0
                        else "terminal"
                        if terminal
                        else "interior",
                        "commit_blocks": 3 if terminal else 1,
                        "retiring_checks": 6 if terminal else 2,
                        "iterations": 1 + invalid,
                        "full_success": not invalid,
                        "cap_hit": invalid,
                        "commit_valid": not invalid,
                        "frequency": 1,
                        "invalid_checks_sum": int(invalid),
                    }
                )
    files = ["shot_metrics.parquet", "window_iteration_histograms.parquet"]
    write_parquet(ready / files[0], shots)
    write_parquet(ready / files[1], windows)
    (ready / "receipt.json").write_text(
        json.dumps(
            {
                "start": start,
                "stop": stop,
                "sample_set_id": SAMPLE,
                "wall_seconds": 1.5,
                "cpu_seconds": 1.4,
                "peak_rss_bytes": 10000,
                "sha256": {name: sha256(ready / name) for name in files},
                "arm_decode_seconds": {
                    CONFIG + "/standard/cold": 0.8,
                    CONFIG + "/standard/messages": 0.6,
                },
            }
        )
    )
    return ready


def test_prefix_and_manual_recount(tmp_path):
    folder = stage(tmp_path)
    shard(folder, 0, 4)
    shard(folder, 6, 8)
    report = analyze(tmp_path, figures=False)
    observed = report["stages"]["smoke"]
    assert observed["ranges"] == [[0, 4], [6, 8]]
    assert observed["common_prefix_shots"] == 4
    assert observed["ready_shots_including_out_of_prefix"] == 6
    assert observed["ready_decoder_streams"] == 12
    assert observed["arm_decode_seconds_summed"][CONFIG + "/standard/cold"] == pytest.approx(1.6)
    with (tmp_path / "report/point_summary.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    for row in rows:
        assert [int(row[key]) for key in ("N", "E", "U", "W", "F")] == [4, 2, 2, 1, 3]
        assert float(row["E_per_round"]) == pytest.approx(1 - 0.5 ** (1 / 6))
        assert float(row["F_per_round"]) == pytest.approx(1 - 0.25 ** (1 / 6))
        assert float(row["cap_hit_rate"]) == pytest.approx(2 / 20)
        assert float(row["retiring_check_inconsistency_rate"]) == pytest.approx(2 / 56)
        assert float(row["mean_window_sweeps"]) == pytest.approx(22 / 20)
        assert int(row["p99_shot_sweeps"]) == 6
        assert int(row["terminal_commit_blocks"]) == 3
        assert int(row["edge_outputs_total"]) == 440
    report_file = tmp_path / "report/EXPERIMENT_REPORT.md"
    assert "No verified main paired stream outcomes" in report_file.read_text()


def test_exact_pair_counts_use_complete_physical_ids(tmp_path):
    folder = stage(tmp_path)
    shard(folder, 0, 4)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    loaded = StageData.load(folder, scratch)
    data = {a.transfer_mode: value for a, value in loaded.arms.items()}
    paired = {
        r["metric"]: r
        for r in comparison(
            "main",
            "message_reuse",
            data["messages"],
            data["cold"],
            bootstrap_replicates=100,
            diagnostic_prefix=0,
        )
    }
    assert paired["E"]["left_only"] == paired["E"]["right_only"] == 1
    assert paired["F"]["left_only"] == paired["F"]["right_only"] == 1
    assert paired["F"]["both"] == 2
    assert paired["F"]["mcnemar_exact_p"] == 1
    assert paired["edge_outputs"]["ratio_left_over_right"] == 1.0
    assert arm_row(data["cold"])["U_and_not_E"] == 1


@pytest.mark.parametrize("field", ["corrupt_truth", "missing_row"])
def test_bad_native_identity_cannot_enter_analysis(tmp_path, field):
    folder = stage(tmp_path)
    shard(folder, 0, 4, **{field: True})
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    with pytest.raises(ValueError, match="observable truth|lack a full physical-ID range"):
        StageData.load(folder, scratch)


def test_checksums_verified_before_reading_shards(tmp_path):
    folder = stage(tmp_path)
    ready = shard(folder, 0, 4)
    filename = ready / "shot_metrics.parquet"
    with filename.open("ab") as handle:
        handle.write(b"mismatch")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        StageData.load(folder, scratch)


def test_boundary_statistics():
    lo, hi = exact_interval(0, 10)
    assert lo == 0
    assert hi == pytest.approx(1 - 0.025 ** (1 / 10))
    assert per_round(1, 48) == 1
    assert per_round(0, 48) == 0
    values = np.array([0] * 99 + [256])
    assert nearest_rank_p99(values) == 0
    values[-2] = 256
    assert nearest_rank_p99(values) == 256


@pytest.mark.parametrize(
    ("target", "configured_rows"),
    [(200_000, 2_000_000), (2_000_000, 20_000_000)],
)
def test_main_progress_and_plan_follow_its_manifest(tmp_path, target, configured_rows):
    main = tmp_path / "main"
    main.mkdir()
    primary_arms = [
        {
            "configuration": MAIN_CONFIGURATION,
            "decoder_family": family,
            "transfer_mode": mode,
            "clock_policy": "window_local" if mode in ("cold", "messages") else "persistent",
        }
        for family in FAMILIES
        for mode in (("cold", "messages") if family == "standard" else tuple(POLICY_ROLES))
    ]
    manifest = {
        "stage": "main",
        "target_shots": target,
        "planned_decoder_streams": configured_rows,
        "repetitions": 48,
        "identity": {},
        "sample_set_id": "main-sample",
        "arms": primary_arms,
        "configurations": [{"id": MAIN_CONFIGURATION, "window": 6, "stride": 1, "cap": 256}],
    }
    (main / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    if target == 2_000_000:
        original = tmp_path / "checkpoint_main_manifest.json"
        original.write_text(
            json.dumps({**manifest, "target_shots": 200_000, "planned_decoder_streams": 2_000_000}),
            encoding="utf-8",
        )
        (tmp_path / "checkpoint_origin.json").write_text(
            json.dumps(
                {
                    "manifest_sha256": sha256(original),
                    "common_prefix": 104_960,
                    "completed_shots": 104_960,
                    "completed_decoder_streams": 1_049_600,
                }
            ),
            encoding="utf-8",
        )

    # Reports limited to other stages still display the immutable main workload.
    full = analyze(tmp_path, figures=False)
    selected = analyze(tmp_path, output=tmp_path / "selected", figures=False, stages=("pilot",))
    assert full["stages"]["main"]["common_prefix_shots"] == 0
    assert "main" not in selected["stages"]
    assert (
        full["study_plan"]["main"]
        == selected["study_plan"]["main"]
        == {
            "target_shots": target,
            "arm_count": 10,
            "planned_decoder_streams": configured_rows,
            "from_manifest": True,
        }
    )
    report = (tmp_path / "selected/EXPERIMENT_REPORT.md").read_text(encoding="utf-8")
    assert f"The main manifest specifies {target:,} physical streams" in report
    assert f"or {configured_rows:,} decoder-stream executions." in report
    amendment = full["checkpoint_amendment"]
    if target == 2_000_000:
        assert amendment == selected["checkpoint_amendment"]
        assert amendment["previous_target_shots"] == 200_000
        assert amendment["amended_target_shots"] == 2_000_000
        assert amendment["inherited_common_prefix_shots"] == 104_960
        assert amendment["inherited_decoder_streams"] == 1_049_600
        assert set(amendment["receipts"]) == {
            "checkpoint_main_manifest.json",
            "checkpoint_origin.json",
        }
        assert "after the first 104,960 paired streams had been committed" in report
    else:
        assert amendment is None
    assert not full["primary_complete"]

    locked = StageManifest.load(main)
    assert not stage_complete(SimpleNamespace(manifest=locked, prefix=104_960))
    assert stage_complete(SimpleNamespace(manifest=locked, prefix=200_000)) == (target == 200_000)
    assert stage_complete(SimpleNamespace(manifest=locked, prefix=target))
