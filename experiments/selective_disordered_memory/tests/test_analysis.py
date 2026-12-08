"""Tests for finite-budget, paired, and streaming analysis on a disk-backed cohort."""

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "bb144_analysis", Path(__file__).resolve().parents[1] / "analyze.py"
)
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


@pytest.fixture
def run(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    manifest = {"shots": 4, "physical_error_rate": 0.0025, "decoders": analysis.ARMS}
    (run / "manifest.json").write_text(json.dumps(manifest))
    outcome = np.zeros((4, len(analysis.ARMS)), dtype=np.uint8)
    outcome[:, 0] = [1, 2, 0, 1]
    outcome[:, 1] = [0, 1, 0, 2]
    iterations = np.ones_like(outcome, dtype=np.uint16)
    iterations[:, 0] = [40, 18080, 65, 80]
    iterations[:, 1] = [40, 61, 65, 18080]
    diagnostic = {
        "shot_id": 3, "decoder": "DENSE-B", "outcome": 2,
        "diagnostics": {
            "legs": 2, "active_variables": 12, "possible_active_variables": 12,
            "active_updates": 140, "cap_hits": 20,
            "raw_bias_ratio_hist": [1, 2, 3], "raw_bias_ratio_hist_edges": [0.5, 1.0, None],
        },
    }
    for name, ids, diag in (
        ("a", np.array([2, 0]), []), ("b", np.array([3, 1]), [diagnostic])
    ):
        shard = run / "shards" / name
        shard.mkdir(parents=True)
        np.savez(
            shard / "result.npz", shot_id=ids.astype(np.uint64), iterations=iterations[ids],
            outcome=outcome[ids], diagnostics_json=json.dumps(diag),
        )
    np.savez(
        run / "timing.npz", shot_id=np.array([1, 2], dtype=np.uint64),
        iterations=iterations[[1, 2]], cpu_ns=np.full((2, len(analysis.ARMS)), 10),
        workspace_bytes=np.array([1024] * 6 + [np.nan]),
    )
    return run


def test_reports_reconstruct_metrics_and_outcomes(run, tmp_path):
    report = tmp_path / "report"
    analysis.main([str(run), str(report), "--no-plots"])
    record = json.loads((report / "analysis_manifest.json").read_text())
    assert record["shots_verified"] == 4
    assert record["chunks_verified"] == 2

    def rows(name):
        with (report / name).open(newline="") as stream:
            return list(csv.DictReader(stream))

    summary = rows("summary.csv")[0]
    assert summary["decoder"] == "DENSE-U"
    assert int(summary["wrong_logical_convergence_count"]) == 2
    assert int(summary["non_convergence_count"]) == 1
    assert float(summary["conditional_wrong_rate"]) == pytest.approx(2 / 3)
    assert float(summary["median_iterations"]) == 72.5
    assert int(summary["wrong_at_or_before_60_count"]) == 1

    budgets = rows("finite_budget_metrics.csv")
    forty = next(row for row in budgets
                 if row["decoder"] == "DENSE-U" and row["iteration_budget"] == "40")
    assert int(forty["wrong_logical_convergence_count"]) == 1
    assert int(forty["unresolved_count"]) == 3
    assert float(forty["total_failure_rate"]) == 1

    transitions = [row for row in rows("paired_transitions.csv") if
                   row["candidate"] == "DENSE-B" and row["reference"] == "DENSE-U"]
    assert [int(row["count"]) for row in transitions] == [1, 0, 0, 1, 0, 1, 0, 1, 0]

    tests = rows("paired_mcnemar.csv")
    assert tests[0]["reference_only_events"] == "2"
    assert tests[0]["candidate_only_events"] == "1"
    assert float(tests[0]["relative_rate_improvement"]) == 0.5
    assert tests[0]["holm_family_size"] == "3"
    assert [float(row["mcnemar_exact_p"]) for row in tests[:2]] == [1.0, 1.0]

    diagnostic = rows("mechanism_summary.csv")
    assert [row["outcome"] for row in diagnostic] == ["all", "non_convergence"]
    assert all(float(row["cap_hit_fraction"]) == pytest.approx(1 / 7) for row in diagnostic)
    assert diagnostic[0]["raw_bias_ratio_hist_p90_upper_bound"] == "overflow"

    timing = rows("timing.csv")
    assert timing[0]["workspace_bytes"] == "1024"
    assert timing[-1]["workspace_bytes"] == ""
    assert float(timing[0]["mean_cpu_ns_per_executed_iteration"]) == pytest.approx(20 / 18145)


@pytest.mark.parametrize(
    "ids, expected_error",
    [
        ([3, 0], "Missing or duplicate shot IDs"),
        ([1, 1], "duplicate shot ID within"),
        ([3, 4], "shot ID outside cohort"),
    ],
)
def test_rejects_invalid_coverage(run, ids, expected_error):
    np.savez(
        run / "shards/b/result.npz", shot_id=np.array(ids, dtype=np.uint64),
        iterations=np.ones((2, len(analysis.ARMS)), dtype=np.uint16),
        outcome=np.zeros((2, len(analysis.ARMS)), dtype=np.uint8),
    )
    (run / "timing.npz").unlink()
    with pytest.raises(ValueError, match=expected_error):
        analysis.aggregate(run)


def test_holm_preserves_order_and_handles_ties():
    assert analysis.holm([0.05, 0.001, 0.05, 0.9]) == pytest.approx([0.15, 0.004, 0.15, 0.9])


def test_plot_only_uses_saved_tables(run, tmp_path):
    pytest.importorskip("rsmf")
    report = tmp_path / "report"
    analysis.main([str(run), str(report), "--no-plots"])
    analysis.main([str(run), str(report), "--plot-only"])
    names = ("failure_modes", "finite_budget", "paired_transitions")
    for name in names:
        assert (report / f"{name}.pdf").read_bytes().startswith(b"%PDF")
