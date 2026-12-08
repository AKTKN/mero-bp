"""Reproducible analysis of deliberately small, independent result families."""

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
import analysis


def make_run(path, family):
    arms = analysis.FAMILIES[family]
    path.mkdir()
    work = path / "shards" / "00"
    work.mkdir(parents=True)
    ids = np.arange(6, dtype=np.uint64)
    baseline_outcomes = np.array([0, 1, 2, 0, 0, 0], dtype=np.uint8)
    baseline_iters = np.array([1, 60, analysis.CAP, 80, 100, 130], dtype=np.uint16)
    baseline = path / "baseline.npz"
    np.savez(baseline, shot_id=ids, outcome=baseline_outcomes, iterations=baseline_iters)
    candidate_outcomes = np.array([0, 0, 0, 2, 1, 0], dtype=np.uint8)
    candidate_iters = np.array([1, 60, 150, analysis.CAP, 100, 130], dtype=np.uint16)
    outcomes = np.repeat(candidate_outcomes[:, None], len(arms), axis=1)
    iterations = np.repeat(candidate_iters[:, None], len(arms), axis=1)
    executed = iterations.copy()
    formats = {}
    first = arms[0]
    if family == "A":
        diagnostics = [{
            "shot_id": 1, "decoder": first, "outcome": 0, "bias_updates": 20, "bias_values": 60,
            "sum_abs_bias": 120.0, "sum_normalized_bias": 30.0,
            "bias_sign_changes": 4, "bias_sign_comparisons": 10,
            "marginal_sign_changes": 3, "marginal_sign_comparisons": 10,
        }]
    else:
        diagnostics = [{
            "shot_id": 1, "decoder": first, "outcome": 0,
            "v2c_samples": 10, "v2c_zero": 6, "v2c_at_limit": 4, "v2c_clipped": 2,
            "v2c_level_counts": [0] * 7 + [6] + [0] * 6 + [4],
            "c2v_samples": 10, "c2v_at_limit": 1, "c2v_zero": 9,
            "c2v_level_counts": [1] + [0] * 6 + [9] + [0] * 7,
            "marginal_samples": 5, "marginal_zero": 2,
            "marginal_magnitude_edges": [0, 2, 10],
            "marginal_magnitude_counts": [2, 1, 2],
            "overflow_violations": 0, "accumulator_bound_violations": 0,
        }]
        for arm in arms[:-1]:
            bits = int(arm[1])
            nominal = 32 if "-2A0-" in arm else 16
            formats[arm] = {
                "edge_bits": bits + 1, "delta": nominal / (2 ** bits), "max_edge_level": 2 ** bits - 1,
                "max_representable_llr": nominal - nominal / (2 ** bits),
                "prior_count": 20, "prior_shared_count": 16, "integer_additions_per_sweep": 10,
            }
        executed[3, 0] = 120
    expected_leg = np.where(outcomes == 2, 0, 1 + (np.maximum(iterations.astype(int) - 80, 0) + 59) // 60)
    np.savez(
        work / "a.npz", shot_id=ids, outcome=outcomes, iterations=iterations,
        convergence_leg=expected_leg, executed_sweeps=executed, converged=outcomes != 2,
        bias_updates=np.column_stack([analysis.updates_at(iterations[:, i], arm) for i, arm in enumerate(arms)]),
        diagnostics_json=np.asarray(json.dumps(diagnostics)),
    )
    timed = ids[[0, 1, 2]]
    np.savez(path / "timing.npz", shot_id=timed,
             iterations=np.column_stack((iterations[timed], baseline_iters[timed])),
             cpu_ns=np.full((timed.size, len(arms) + 1), 100, dtype=np.int64))
    (path / "manifest.json").write_text(json.dumps({
        "family": family, "shots": 6, "decoders": arms, "physical_error_rate": 0.0025,
        "edges": 40, "variables": 20, "quantization_formats": formats,
        "baseline_sha256": hashlib.sha256(baseline.read_bytes()).hexdigest(),
    }))
    (path / "probes.jsonl").write_text(json.dumps({
        "shot_id": 2, "decoder": first, "trajectory": [
            {"sweep": 1, "max_abs_marginal": 4.0, "mean_abs_bias": 1.0},
            {"sweep": 2, "max_abs_marginal": 2.0, "mean_abs_bias": 2.0},
        ],
    }) + "\n")
    return work / "a.npz"


def test_refresh_clock():
    iterations = [0, 1, 3, 4, 79, 80, 81, 83, 84, 140, 141, 18080]
    np.testing.assert_array_equal(
        analysis.updates_at(iterations, "SH-3"), [0, 1, 1, 2, 27, 27, 28, 28, 29, 47, 48, 6027],
    )
    np.testing.assert_array_equal(
        analysis.updates_at(iterations, "SH-LEG"), [0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 301],
    )
    assert analysis.exact_log10_p(0, 1_000_000, 0.0) == pytest.approx(-999_999 * math.log10(2))


def test_family_a_ledger_and_paired(tmp_path):
    run = tmp_path / "a"
    make_run(run, "A")
    tables, trace, manifest, chunks = analysis.aggregate(run)
    assert chunks == 1 and manifest["shots"] == 6
    summary = {r["decoder"]: r for r in tables["summary.csv"]}
    assert summary["SH-3"]["correct_convergence_count"] == 4
    assert summary["SH-3"]["non_convergence_count"] == 1
    assert summary["SH-3"]["wrong_logical_convergence_count"] == 1
    at_80 = next(row for row in tables["finite_budget_metrics.csv"]
                 if row["decoder"] == "SH-3" and row["iteration_budget"] == 80)
    assert at_80["correct_convergence_count"] == 2
    assert at_80["non_convergence_count"] == 4
    leg1 = next(row for row in tables["convergence_legs.csv"]
                if row["decoder"] == "SH-3" and row["relay_leg"] == 1)
    assert leg1["wrong_logical_convergence_count"] == 1
    transitions = [r for r in tables["paired_transitions.csv"] if r["candidate"] == "SH-3"]
    assert [r["count"] for r in transitions] == [2, 1, 1, 1, 0, 0, 1, 0, 0]
    tests = tables["paired_mcnemar.csv"]
    assert len(tests) == 4 * 3 and all(r["holm_family_size"] == 4 for r in tests)
    assert tables["diagnostics.csv"][0]["mean_normalized_bias"] == 0.5
    assert tables["timing.csv"][-1]["decoder"] == analysis.BASELINE
    assert trace[0]["shot_id"] == 2


def test_quantized_work_and_mechanism(tmp_path):
    run = tmp_path / "b"
    make_run(run, "B")
    tables, _, _, _ = analysis.aggregate(run)
    rates = tables["diagnostics.csv"][0]
    assert rates["v2c_clipped_fraction"] == 0.2
    assert rates["c2v_zero_fraction"] == 0.9
    assert rates["v2c_occupied_levels"] == 2
    assert rates["marginal_zero_fraction"] == 0.4
    assert len(tables["diagnostic_histograms.csv"]) == 33
    work = tables["work.csv"][0]
    assert work["executed_iterations"] == work["logical_iterations"] - analysis.CAP + 120
    assert work["nominal_integer_additions"] == 10 * work["logical_iterations"]
    assert work["executed_integer_additions"] == 10 * work["executed_iterations"]
    assert work["two_edge_buffers_required_bits"] == 320


def test_duplicate_shots_and_changing_timing_rejected(tmp_path):
    run = tmp_path / "bad"
    first = make_run(run, "A")
    duplicate = first.with_name("b.npz")
    duplicate.write_bytes(first.read_bytes())
    with pytest.raises(ValueError, match="Duplicate committed"):
        analysis.aggregate(run)
    duplicate.unlink()
    with np.load(run / "timing.npz") as data:
        timing = dict(data)
    timing["iterations"][0, 0] += 1
    np.savez(run / "timing.npz", **timing)
    with pytest.raises(ValueError, match="timing changed committed"):
        analysis.aggregate(run)


@pytest.mark.parametrize("family,pdfs", [("A", 5), ("B", 6)])
def test_end_to_end_figures(tmp_path, family, pdfs):
    pytest.importorskip("rsmf")
    run, report = tmp_path / "run", tmp_path / "report"
    make_run(run, family)
    analysis.main([str(run), str(report)])
    assert len(list(report.glob("*.pdf"))) == pdfs
    assert all(path.read_bytes().startswith(b"%PDF-") for path in report.glob("*.pdf"))
    assert all(path.stat().st_size > 3000 for path in report.glob("*.pdf"))
    manifest = json.loads((report / "analysis_manifest.json").read_text())
    assert manifest["shots_verified"] == 6
    assert manifest["timing_sha256"] and manifest["probes_sha256"]


def test_matched_nonconvergence_supplement(tmp_path):
    run = tmp_path / "b"
    make_run(run, "B")
    original, _, _, _ = analysis.aggregate(run)
    extra = tmp_path / "extra.jsonl"
    record = {"shot_id": 3, "decoder": "Q3-A0-Q6", "outcome": 2, "marginal_samples": 5, "marginal_zero": 2}
    extra.write_text(json.dumps(record) + "\n")
    updated, _, _, _ = analysis.aggregate(run, extra)
    for key in ("summary.csv", "work.csv", "finite_budget_metrics.csv", "paired_mcnemar.csv", "timing.csv"):
        assert updated[key] == original[key]
    added = next(row for row in updated["diagnostics.csv"] if row["outcome"] == "non_convergence")
    assert added["sampled_shots"] == 1
    assert added["marginal_zero_fraction"] == 0.4
    extra.write_text((json.dumps(record) + "\n") * 2)
    with pytest.raises(ValueError, match="duplicate"):
        analysis.aggregate(run, extra)
    record["shot_id"] = 0
    extra.write_text(json.dumps(record) + "\n")
    with pytest.raises(ValueError, match="stored outcome"):
        analysis.aggregate(run, extra)
