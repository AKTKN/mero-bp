"""Exercise paired reports with deliberately distinct initial cohorts."""

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


spec = importlib.util.spec_from_file_location(
    "adaptive_bb144_analysis", Path(__file__).resolve().parents[1] / "analysis.py"
)
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


@pytest.fixture
def run(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "manifest.json").write_text(json.dumps({
        "shots": 6, "physical_error_rate": 0.0025, "decoders": analysis.ARMS,
        "checks": 10, "variables": 25,
    }))
    shape = (6, len(analysis.ARMS))
    sweeps = np.empty(shape, dtype=np.uint16)
    outcome = np.empty(shape, dtype=np.uint8)
    sweeps[:, :6] = np.array([20, 60, 80, 600, 201, 100])[:, None]
    outcome[:, :6] = np.array([0, 1, 1, 2, 0, 0])[:, None]
    sweeps[:, 6:] = np.array([80, 30, 90, 60, 600, 90])[:, None]
    outcome[:, 6:] = np.array([1, 0, 0, 1, 2, 1])[:, None]
    sweeps[2, 3], outcome[2, 3] = 95, 0
    sweeps[4, 3], outcome[4, 3] = 600, 2

    stage_start = {
        "sweep": 61, "error_prone_variables": 1, "active_checks": 2,
        "new_error_prone_variables": 1, "new_active_checks": 2,
        "nonempty_layers": 2, "max_checks_per_layer": 1,
    }
    stage_second = {
        "sweep": 81, "error_prone_variables": 3, "active_checks": 3,
        "new_error_prone_variables": 2, "new_active_checks": 1,
        "nonempty_layers": 2, "max_checks_per_layer": 2,
    }
    diagnostic = {
        "shot_id": 2, "decoder": "MS-LL", "outcome": 0, "stages": [stage_start, stage_second],
    }
    ids = np.arange(6, dtype=np.uint64)
    for name, indices, diagnostics in (
        ("a", [2, 0, 4], [diagnostic]), ("b", [5, 3, 1], [])
    ):
        shard = run / "shards" / name
        shard.mkdir(parents=True)
        np.savez(
            shard / "result.npz", shot_id=ids[indices], iterations=sweeps[indices],
            outcome=outcome[indices], depth=(2 * sweeps[indices]).astype(np.uint32),
            diagnostics_json=json.dumps(diagnostics),
        )
    np.savez(
        run / "baseline.npz", shot_id=ids,
        iterations=np.array([12, 55, 3000, 130, 18080, 500], dtype=np.uint16),
        outcome=np.array([0, 1, 0, 0, 2, 1], dtype=np.uint8),
    )
    np.savez(
        run / "timing.npz", shot_id=ids[[4, 2]], iterations=sweeps[[4, 2]],
        cpu_ns=np.full((2, len(analysis.ARMS)), 50000),
        schedule_cpu_ns=np.full((2, len(analysis.ARMS)), 11000),
    )
    return run


def test_aggregate_budgets_and_conditional_cohorts(run):
    table, manifest, chunks = analysis.aggregate(run)
    assert manifest["shots"] == 6 and chunks == 2
    stats = {row["decoder"]: row for row in table["summary.csv"]}
    layered = stats["MS-LL"]
    assert layered["total_check_updates"] == 14750
    assert layered["median_dependency_depth"] == 195
    assert layered["p99p9_dependency_depth"] == 1200
    assert layered["conditional_wrong_rate"] == 0.25
    assert stats[analysis.BASELINE]["native_sweep_budget"] == 18080
    assert stats[analysis.BASELINE]["non_convergence_count"] == 1
    assert "mean_dependency_depth" not in stats[analysis.BASELINE]

    def budget(table_name, arm, t, **labels):
        return next(
            row for row in table[table_name]
            if row["decoder"] == arm and row["iteration_budget"] == t
            and all(row[key] == value for key, value in labels.items())
        )

    cap = budget("finite_budget_metrics.csv", analysis.BASELINE, 600)
    assert cap["non_convergence_count"] == 2 and cap["hypothetical_fallback_fraction"] == 1 / 3
    own = budget("conditional_after_60.csv", "MS-LL", 100, cohort="own_initial_failure")
    common = budget("conditional_after_60.csv", "MS-LL", 100, cohort="common_initial_failure")
    assert own["eligible_shots"] == 4 and own["correct_convergence_rate"] == 1 / 2
    assert common["eligible_shots"] == 3 and common["correct_convergence_rate"] == 2 / 3
    assert common["wrong_logical_convergence_count"] == 0


def test_paired_families_stage_counters_and_timing(run):
    table, _, _ = analysis.aggregate(run)
    tests = table["paired_mcnemar.csv"]
    within = next(
        row for row in tests if row["candidate"] == "MS-LL" and row["reference"] == "MS-F"
        and row["metric"] == "wrong_logical_convergence"
    )
    assert within["absolute_event_improvement"] == 1
    assert within["reference_only_events"] == 1
    assert within["relative_rate_improvement"] == 0.5
    assert within["holm_family_size"] == 7
    baseline = [row for row in tests if row["family"] == "relay_baseline"]
    assert {row["iteration_budget"] for row in baseline} == set(analysis.BUDGETS)
    assert {row["holm_family_size"] for row in baseline} == {13}
    assert {row["holm_family_size"] for row in tests if row["family"] == "memory"} == {8}

    matrices = [
        row for row in table["paired_transitions.csv"]
        if row["candidate"] == "MS-LL" and row["reference"] == "MS-F"
    ]
    assert len(matrices) == 9
    assert [row["count"] for row in matrices] == [2, 0, 1, 1, 1, 0, 0, 0, 1]
    stage_81 = next(row for row in table["active_region.csv"] if row["stage_first_sweep"] == 81)
    assert stage_81["mean_active_check_fraction"] == 0.3
    assert stage_81["mean_checks_per_nonempty_layer"] == 1.5
    assert stage_81["max_checks_per_layer"] == 2
    assert table["timing.csv"][0]["mean_schedule_cpu_ns_per_shot"] == 11000


def changed(path, **parts):
    with np.load(path, allow_pickle=False) as file:
        original = dict(file)
    np.savez(path, **(original | parts))


def test_rejects_invalid_checkpoint_and_timing(run):
    path = run / "shards/a/result.npz"
    changed(path, shot_id=np.array([2, 2, 4]))
    with pytest.raises(ValueError, match="duplicated"):
        analysis.aggregate(run)
    changed(path, shot_id=np.array([2, 0, 4]))
    timing = run / "timing.npz"
    with np.load(timing, allow_pickle=False) as file:
        sweeps = file["iterations"].copy()
    sweeps[0, 0] += 1
    changed(timing, iterations=sweeps)
    with pytest.raises(ValueError, match="Timing replay used a different stopping sweep"):
        analysis.aggregate(run)


def test_rejects_wrong_baseline_alignment(run):
    changed(run / "baseline.npz", shot_id=np.arange(6)[::-1])
    with pytest.raises(ValueError, match="Historical baseline"):
        analysis.aggregate(run)


def test_writes_portable_tables_and_pdfs(run, tmp_path):
    pytest.importorskip("rsmf")
    report = tmp_path / "report"
    analysis.main([str(run), str(report), "--no-plots"])
    with (report / "summary.csv").open(newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 14
    receipt = json.loads((report / "analysis_manifest.json").read_text())
    assert receipt["chunks_verified"] == 2 and receipt["shots_verified"] == 6
    analysis.main([str(run), str(report), "--plot-only"])
    names = (
        "active_region", "conditional_after_60", "failure_modes_600", "finite_budget",
        "paired_transitions", "runtime_and_depth", "schedule_and_memory",
    )
    for name in names:
        assert (report / f"{name}.pdf").read_bytes().startswith(b"%PDF")
