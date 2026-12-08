"""Verify streaming matched records, sparse-event statistics and report figures."""

import csv
import importlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
analysis = importlib.import_module("analyze")
plotter = importlib.import_module("plot")


FORMATS = {
    "FP-IBM": {"arithmetic": "float"},
    "INT4-IBM": {
        "arithmetic": "integer", "magnitude_bits": 4, "llr_scale": 2, "memory_product": "reduced",
        "memory_sampling": "discrete", "beta_alphabet": [10, 9, 8, 7, 6, 5, 4, 3], "memory_scale": 8,
    },
}


def create_point(root, p, name, chunks, *, start=0, expected=8, dataset="S"):
    path = root / "points" / str(p) / name
    path.mkdir(parents=True)
    manifest = {
        "physical_error_rate": p, "configuration": name, "family": "A",
        "families": ["A", "B"] if name == "INT4-IBM" else ["A"], "start": start, "shots": expected,
        "n_observables": 2,
        "graph": {"n_variables": 16, "n_checks": 8, "n_edges": 60, "max_variable_degree": 6,
                  "max_check_degree": 12, "raw_dem_sha256": "abc"},
        "dataset": {"sample_set_id": dataset}, "format": FORMATS[name],
        "prior_quantization": {"prior_saturation_fraction": .25},
    }
    (path / "manifest.json").write_text(json.dumps(manifest))
    for start, chunk in chunks:
        outcomes = np.asarray(chunk, dtype=np.uint8)
        np.savez(
            path / f"chunk-{start:05d}.npz",
            shot_id=np.arange(start, start + len(outcomes), dtype=np.uint64),
            outcome=outcomes,
            iterations=np.asarray([6 if c == 0 else 18080 if c == 2 else 40 for c in outcomes],
                                  dtype=np.uint16),
            leg=np.asarray([0 if c == 2 else 1 for c in outcomes], dtype=np.uint16),
            unsatisfied=np.asarray(outcomes == 2, dtype=np.uint16),
            logical_xor=np.asarray((outcomes == 1) * 2, dtype=np.uint16),
        )
    return path


def table(folder, name):
    with (folder / f"{name}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_misaligned_chunks_and_missing_ranges(tmp_path):
    base = tmp_path / "base"
    fp = create_point(base, .002, "FP-IBM", [(0, [0, 1, 2]), (3, [1, 0, 1, 2, 0])])
    (fp / "diagnostic-00000.jsonl").write_text(json.dumps({
        "shot_id": 0, "outcome": 0, "diagnostics": {"qmax": 0, "c2v_occupancy": [], "v2c_occupancy": []},
    }) + "\n")
    create_point(base, .002, "INT4-IBM", [(0, [1, 0]), (4, [0, 1, 0, 2])])
    report = tmp_path / "report"
    summaries = analysis.analyze([base], report, 10, 2)
    int_point = next(row for row in summaries if row["configuration"] == "INT4-IBM")
    assert int_point["shots"] == 6 and not int_point["run_complete"]
    assert [int_point[f"{name}_count"] for name in ("correct", "wrong", "nonconvergence")] == [3, 2, 1]
    assert int_point["conditional_logical_error_rate"] == .4
    assert int_point["block_logical_error_rate"] == 2 / 6
    assert int_point["relay_legs_executed_mean"] == (5 + 301) / 6

    early = next(row for row in table(report, "finite_budget_summary")
                 if row["budget"] == "20" and row["configuration"] == "INT4-IBM")
    assert [int(early[f"{name}_count"]) for name in ("correct", "wrong", "nonconvergence")] == [3, 0, 3]

    pairs = [row for row in table(report, "paired_comparisons")
             if row["metric"] == "failure" and row["family"] == "B"]
    assert len(pairs) == 1
    pair = pairs[0]
    assert (pair["matched_shots"], pair["comparison_complete"]) == ("6", "False")
    assert [int(pair[key]) for key in ("both_event", "reference_event_only", "candidate_event_only",
                                      "neither_event")] == [1, 2, 2, 1]
    assert float(pair["rate_ratio"]) == 1
    assert float(pair["mcnemar_exact_p"]) == 1
    assert len(table(report, "outcome_transitions")) == 18
    assert len(table(report, "diagnostic_cohorts")) == 5

    observed = next(row for row in table(report, "observable_summary")
                    if row["configuration"] == "INT4-IBM" and row["observable"] == "1")
    assert int(observed["wrong_count"]) == 2


def test_adjacent_stages_and_dataset_identity(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    create_point(a, .002, "INT4-IBM", [(0, [0, 1])], expected=2)
    p = create_point(b, .002, "INT4-IBM", [(2, [2, 0])], start=2, expected=2)
    row = analysis.summarize(analysis.discover([a, b])[0])[0]
    assert row["shots"] == 4 and row["run_complete"]
    with pytest.raises(ValueError, match="Nonadjacent"):
        analysis.discover([a, a])
    manifest = p / "manifest.json"
    doc = json.loads(manifest.read_text())
    doc["dataset"]["sample_set_id"] = "different"
    manifest.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="Dataset identity"):
        analysis.discover([a, b])


def test_sparse_proportions_and_memory_response(tmp_path):
    low, upper = analysis.exact_interval(0, 1_000_000)
    assert low == 0
    assert upper == pytest.approx(1 - .05 ** (1 / 1_000_000))
    assert analysis.memory_product(15, 7, 8, "reduced") == 11
    assert analysis.memory_product(-15, 7, 8, "reduced") == -11
    assert analysis.memory_product(15, 7, 8, "exact") == 13

    point_path = create_point(tmp_path, .001, "INT4-IBM", [(0, [0] * 8)])
    create_point(tmp_path, .002, "INT4-IBM", [(0, [1] + [0] * 7)], dataset="T")
    np.savez(point_path / "timing.npz", shot_id=np.array([0], dtype=np.uint64),
             iterations=np.array([6]), seconds=np.array([.0002]))
    diagnostics = {"variable_updates": 12, "c2v_occupancy": [0] * 15 + [6] + [0] * 15,
                   "v2c_occupancy": [0] * 15 + [6] + [0] * 15,
                   "qmax": 15, "beta_counts_initial": {"8:7": 12}, "beta_counts_subsequent": {"8:9": 4},
                   "effective_prior_saturated": 3}
    (point_path / "diagnostic-00000.jsonl").write_text(
        json.dumps({"shot_id": 0, "outcome": 0, "diagnostics": diagnostics}) + "\n"
    )
    (point_path / "probes.jsonl").write_text(
        json.dumps({"shot_id": 0, "outcome": 0, "trajectory": [{"iteration": 1}]}) + "\n"
    )
    report = tmp_path / "report"
    analysis.analyze([tmp_path], report, 20, 2)
    row = next(row for row in table(report, "scaling_summary") if row["metric"] == "failure")
    assert row["exponent"] == "" and float(row["exponent_high95"]) == math.inf
    point = table(report, "hardware_formats")[0]
    assert point["edge_message_bits"] == "5"
    assert point["accumulator_bits"] == "8"
    assert point["v2c_logical_payload_bits"] == "300"
    assert len((report / "diagnostic_trajectories.jsonl").read_text().splitlines()) == 1
    case = next(row for row in table(report, "quantization_diagnostics") if row["kind"] == "summary")
    assert float(case["effective_prior_saturation_rate"]) == .25
    empirical = [row for row in table(report, "memory_diagnostics") if row["kind"] == "empirical_beta"]
    assert {(row["relay_phase"], row["beta"], row["count"]) for row in empirical} == {
        ("initial", "7", "12"), ("subsequent", "9", "4"),
    }
    status = plotter.plot(report, tmp_path / "figures")
    assert "message_level_occupancy" in status["A"]["generated"]
    assert "failure_rate_ratios" in status["B"]["awaiting_data"]
    assert (tmp_path / "figures/experiment_a/failure_versus_physical_error_rate.pdf").stat().st_size > 1000
