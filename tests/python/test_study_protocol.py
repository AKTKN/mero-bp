"""Independent controls for postselection accounting, paired tests, and the freeze."""

import json
from pathlib import Path

import numpy as np
import pytest
from mero_bp.study import StudyDecoder


@pytest.fixture
def tools(monkeypatch):
    driver = Path(__file__).resolve().parents[2] / "benchmarks/serial_layered_study"
    monkeypatch.syspath_prepend(str(driver))
    import analyze
    import contrast
    import freeze
    import run
    import timing_summary

    return analyze, contrast, freeze, run, timing_summary


def test_commuting_splits_and_round_order(tools):
    _, contrast, _, _, _ = tools
    times = np.repeat(np.arange(3), 2)
    H = np.zeros((6, 8), np.uint8)
    for i in range(6):
        H[i, i] = H[i, i + 2] = 1
    O = np.eye(8, dtype=np.uint8)
    greedy = [[0, 1, 4, 5], [2, 3]]
    pure = [[0, 1], [2, 3], [4, 5]]
    schedules = contrast.temporal_controls(greedy, pure, times)
    assert len(schedules["split_greedy"]) == 3
    assert schedules["even_first"] == [[0, 1], [4, 5], [2, 3]]
    d = StudyDecoder(H, O, np.linspace(0.01, 0.14, 8), memory="adaptive", tilt=1)
    a, b = (d.plan(x, "alternating") for x in (greedy, schedules["split_greedy"]))
    for plan in (a, b):
        d.reset(np.array([1, 0, 1, 1, 0, 1], np.uint8), 45)
        d.run(plan, 128, False)
        if plan is a:
            left = d.marginal()
        else:
            np.testing.assert_array_equal(left, d.marginal())


def test_paired_gate_reference_and_pareto(tools):
    analysis, _, _, run, timing = tools
    data = np.zeros(4, dtype=run.DTYPE)
    data["mc"][0] = True
    data["score"] = [4, 3, 2, 1]
    data["min_abs"] = [0.2, 1.5, 2.0, 3.0]
    selected = data.copy()
    selected["mc"][0] = False
    rows = {"v2": selected, "v2_nc": data}
    meta = {
        "model": {
            "code": "toy",
            "basis": "X",
            "p": 0.01,
            "distance": 2,
            "rounds": 2,
            "split": "test",
        }
    }
    assert analysis.first_pass(meta, "v2", rows) == "v2_nc"
    summary = analysis.summarize(meta, "v2", selected, "v2_nc", data)
    assert summary["failed"] == 0 and summary["first_mc"] == 1
    assert summary["min_abs_auroc"] == summary["dynamic_auroc"] == 1
    assert summary["gate_accepted"] == 3 and summary["gate_mc"] == 0
    selected["score"][2] = 0
    with pytest.raises(ValueError):
        analysis.first_pass(meta, "v2", rows)
    assert timing.nondominated([[1, 3], [2, 2], [1, 4], [3, 1], [2, 2]]) == [
        True,
        True,
        False,
        True,
        True,
    ]


def test_low_noise_test_uses_same_threshold(tools, tmp_path):
    _, _, freeze, _, _ = tools
    path = tmp_path / "frozen.json"
    path.write_text(
        json.dumps(
            {
                "design_version": 1,
                "source": "timeblock",
                "target": "serial",
                "memory": "pulse",
                "cap": 256,
                "switch_at": 128,
                "hold": 128,
                "primary_percent": 2,
                "seed": 2026120101,
                "dev_seed": 2026121301,
                "test_seed": 2026121302,
                "thresholds": {"bb144": {"1": 4, "2": 3, "5": 2}},
            }
        )
    )
    meta = {"code": "bb144", "basis": "X", "root_seed": 2026121302, "p": 0.004, "split": "test"}
    for p in (0.002, 0.003, 0.004):
        arms = freeze.test_arms({**meta, "p": p}, path)
        assert next(a for a in arms if a.name == "v2").policy.threshold == 3
        assert len({a.name for a in arms}) == len(arms)
        assert "greedy_adaptive" in {a.name for a in arms}
    with pytest.raises(ValueError):
        freeze.test_arms({**meta, "split": "dev"}, path)


def test_postselection_recall_and_work(tools):
    analysis, _, _, run, _ = tools
    before = np.zeros(5, dtype=run.DTYPE)
    before["mc"][:2] = True
    before["nc"][-1] = True
    before["cost"] = 4
    before["sweeps"] = 5
    after = before.copy()
    after["mc"][[0, 2]] = [False, True]
    after["continued"][[0, 2, 3]] = True
    after["sweeps"][[0, 2, 3]] = [12, 17, 133]
    after["cost"][[0, 2]] = 3
    meta = {"model": dict.fromkeys(analysis.KEYS)}
    rows = {"v2": after, "v2_nc": before}
    (summary,) = analysis.postselection(meta, rows)
    assert summary["mc_recall"] == 0.5 and summary["flagged"] == 3
    assert summary["rescued"] == summary["worsened"] == 1
    assert summary["lower_cost"] == summary["stopped_early"] == 2
    assert summary["saved_sweeps"] == 237 and summary["extra_sweeps"] == 147
    after["cost"][0] = before["cost"][0]
    with pytest.raises(ValueError):
        list(analysis.postselection(meta, rows))


def test_alternatives_partition_recoverable_shots(tools):
    analysis, _, _, run, _ = tools
    example = np.zeros(6, dtype=run.DTYPE)
    example["nc"][:3] = True
    example["solvable"][0] = True
    example["mc"][3:5] = True
    example["cost_order"][3] = 1
    rows = {k: example.copy() for k in ("serial", "greedy", "timeblock")}
    rows["greedy"]["nc"][0] = False
    rows["timeblock"]["nc"][1] = False
    rows["greedy"]["mc"][3:] = False
    rows["timeblock"]["mc"][3] = False
    results = list(analysis.alternatives({"model": dict.fromkeys(analysis.KEYS)}, rows))
    serial = next(r for r in results if r["arm"] == "serial")
    assert serial["nc_recoverable"] == serial["mc_recoverable"] == 2
    assert serial["nc_infeasible_recoverable"] == serial["nc_solvable_recoverable"] == 1
    assert serial["mc_higher_recoverable"] == serial["mc_lower_or_equal_recoverable"] == 1
    assert serial["remaining"] == 1


def test_reject_reused_or_incomplete_input_record(tools, tmp_path):
    from audit_campaign import SEEDS, index_inputs

    manifest = tmp_path / "dev-manifest.jsonl"
    (tmp_path / "dev").mkdir()
    (tmp_path / "dev/tiny.npz").write_bytes(b"test")
    row = {
        "file": "tiny.npz",
        "bytes": 4,
        "root_seed": SEEDS["dev"],
        "split": "dev",
        "truth_mismatches": 0,
        "truth_rows_verified": 3,
        "shots": 3,
    }
    manifest.write_text(json.dumps(row) + "\n")
    assert set(index_inputs(tmp_path, "dev")) == {"tiny.npz"}
    for modified in (
        {"root_seed": SEEDS["test"]},
        {"truth_rows_verified": 1},
        {"bytes": 9},
        {"truth_mismatches": 1},
    ):
        manifest.write_text(json.dumps({**row, **modified}) + "\n")
        with pytest.raises(ValueError):
            index_inputs(tmp_path, "dev")
    manifest.write_text((json.dumps(row) + "\n") * 2)
    with pytest.raises(ValueError):
        index_inputs(tmp_path, "dev")


def test_shared_cohort_deduplicates_interventions(tools):
    analysis, _, _, run, _ = tools
    data = np.zeros(6, dtype=run.H5)
    data["shot"] = [1, 1, 2, 2, 3, 3]
    data["plan"] = ["greedy", "serial"] * 3
    data["hit"] = [True, True, False, True, False, False]
    data["stuck"] = [False, False, True, False, True, True]
    meta = {"model": {**dict.fromkeys(analysis.KEYS), "basis": "X"}}
    (row,) = analysis.shared_cohort(meta, data)
    assert row["first_mc"] == 3
    assert row["any_hit"] == row["switched_hit"] == 2
    assert row["greedy_hit"] == row["switched_only_hit"] == row["stuck_all"] == 1
    assert row["any_hit_rate"] == 2 / 3
