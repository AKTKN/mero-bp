"""Independent small-oracle and real-graph checks for schedule study analyses."""

from itertools import product
from pathlib import Path

import numpy as np
import pytest
from mero_bp import diagnostics as diag
from mero_bp import schedules as sched
from scipy import sparse


def _brute(h, target):
    return any(np.array_equal((h @ x) % 2, target) for x in product([0, 1], repeat=h.shape[1]))


def test_masks_and_gaussian_elimination_match_exhaustive_binary_search():
    # Includes dependent columns, zero columns, zero rows and empty supports.
    for bits in product([0, 1], repeat=6):
        h = np.array(bits).reshape(2, 3)
        model = diag.ModelDiagnostics(h, np.zeros((0, 3)), [0.2] * 3)
        for target in product([0, 1], repeat=2):
            assert diag.solvable(h, target) == _brute(h, target)
            for flags in product([False, True], repeat=3):
                subset = np.array(flags)
                assert model._possible(subset, target) == _brute(h[:, subset], target)
    assert diag.solvable(np.zeros((2, 0)), [0, 0])
    assert not diag.solvable(np.zeros((2, 0)), [0, 1])


def test_boundary_expansion_and_truth_difference():
    h = np.array([[1, 1, 0], [0, 1, 1]])
    model = diag.ModelDiagnostics(h, np.zeros((1, 3)), [0.25] * 3)
    # The third variable is outside the boundary. It agrees with the candidate.
    result = model.nc([1, 0], [0, 0, 1], [0, 1, 1], [1, 0, 0])
    assert not result["solvable"] and result["expanded_solvable"]
    assert result["boundary_size"] == result["boundary_errors"] == result["outside_errors"] == 1
    assert result["residual_errors"] == 1 and result["residual_weight"] == 2
    assert model.nc([1, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0])["solvable"]
    # Two active variables hit check 0. Their even parity must not hide the boundary.
    assert model.nc([0, 0], [0] * 3, [0] * 3, [1, 1, 0])["boundary_size"] == 1


def test_exact_degenerate_triples_preserve_logical_class_on_both_sides():
    h = np.array([[1, 0, 1], [0, 1, 1]])
    o = np.array([[1, 0, 1]])
    model = diag.ModelDiagnostics(h, o, [0.25, 0.25, 0.125])
    # Odds 3 * 3 > 7. The triple has zero syndrome and zero logical word.
    report = model.mc([1, 1, 0], [0, 0, 1])
    assert report["raw_cost_order"] == 1 and report["cost_order"] == 0
    assert report["candidate_contractions"] == 1
    assert model.mc([0, 0, 1], [1, 1, 0])["truth_contractions"] == 1
    assert model.mc([1, 1, 1], [0, 0, 0])["cost_order"] == 0
    # Same H, different O. The apparent 2 -> 1 shortcut changes logical word.
    different = diag.ModelDiagnostics(h, np.array([[1, 0, 0]]), [0.25, 0.25, 0.125])
    assert different.mc([1, 1, 0], [0, 0, 1])["cost_order"] == 1
    # A move from odds 9 to 15 would increase the cost.
    costly = diag.ModelDiagnostics(h, o, [0.25, 0.25, 1 / 16])
    assert costly.mc([1, 1, 0], [0, 0, 1])["cost_order"] == -1


def test_binary64_odds_comparison_has_no_tolerance():
    p = np.array([0.25, np.nextafter(0.25, 0.0)])
    model = diag.ModelDiagnostics(np.ones((1, 2)), np.eye(2), p)
    assert model.mc([1, 0], [0, 1])["cost_order"] == -1
    assert not model.mc([0, 1], [1, 0])["cost_le_true"]


def test_risk_has_whole_ties_and_mcnemar_is_exact():
    labels = [0, 1, 0, 1]
    scores = [0, 1, 1, 2]
    assert diag.auroc(labels, scores) == 0.875
    assert np.isnan(diag.auroc([0, 0], [0, 1]))
    cuts, coverage, risk = diag.risk_coverage(labels, scores)
    np.testing.assert_array_equal(cuts, [0, 1, 2])
    np.testing.assert_allclose(coverage, [0.25, 0.75, 1])
    np.testing.assert_allclose(risk, [0, 1 / 3, 0.5])
    assert diag.mcnemar([1] * 5, [0] * 5) == (5, 0, 1 / 16)
    assert diag.mcnemar(labels, labels) == (0, 0, 1)
    np.testing.assert_allclose(diag.holm([0.5, 0.01, 0.02, 0.021]), [0.5, 0.04, 0.06, 0.06])


def test_schedule_geometry_and_input_rejection():
    h = np.array([[1, 1], [1, 1], [0, 0]])
    layers = sched.build_schedules(h, [0, 1, 1])
    assert layers["greedy"] == [[0, 2], [1]]
    info = sched.structure(h, [0, 1, 1], [[1], [0], [2]])
    assert info["time_inversions"] == 1 and info["dependency_depth"] == 2
    for bad in ([[0, 1], [2]], [[0], [1]], [[0], [1], [2], []]):
        with pytest.raises(ValueError):
            sched.structure(h, [0, 1, 1], bad)
    # A dense round followed by a sparse one must still constrain the frontier.
    irregular = np.array([[1], [1], [1], [0], [0], [0]])
    times = np.array([0, 0, 0, 1, 2, 3])
    front = sched.build_schedules(irregular, times)["wavefront"]
    assert all(np.ptp(times[layer]) <= 1 for layer in front)
    with pytest.raises(ValueError):
        sched.build_schedules(h, [0, 1])
    with pytest.raises(ValueError):
        diag.solvable(h, [0, 1, 2])
    with pytest.raises(ValueError):
        diag.auroc([0, 1], [0, np.nan])


def test_real_bb144_graph_and_factorial_schedule_interventions():
    path = Path(__file__).resolve().parents[1] / "fixtures" / "bb144_graph.npz"
    with np.load(path) as data:
        cols, starts = data["check_indices"], data["check_indptr"]
        h = sparse.csr_matrix((np.ones(len(cols)), cols, starts), shape=(936, 8784))
    times = np.arange(936) // 72
    base = sched.build_schedules(h, times)
    assert len(base["greedy"]) == 20
    assert len(base["timeblock"]) == 172
    assert len(base["wavefront"]) < len(base["timeblock"])
    assert all(np.ptp(times[layer]) <= 1 for layer in base["wavefront"])
    assert len(base["sparse2"]) == len(base["greedy"])
    greedy = sched.structure(h, times, base["greedy"])
    sparser = sched.structure(h, times, base["sparse2"])
    assert sparser["distance2_pairs"] < greedy["distance2_pairs"]
    plans = sched.factorial(h, times)
    assert plans["k172_mix0"] == base["timeblock"]
    assert len(plans) == 12
    for name, layers in (base | plans).items():
        assert sorted(i for layer in layers for i in layer) == list(range(936))
        for layer in layers:
            assert np.max(np.asarray(h[layer].sum(axis=0))) == 1
        if name.endswith("_mix0"):
            assert all(len(set(times[layer])) == 1 for layer in layers)
    reference = list(map(len, base["timeblock"]))
    for pct in (0, 25, 50, 100):
        layers = plans[f"k172_mix{pct}"]
        assert list(map(len, layers)) == reference
        info = sched.structure(h, times, layers)
        assert info["mixed_fraction"] == {0: 0, 25: 44, 50: 86, 100: 172}[pct] / 172
        assert info["layers"] == 172
