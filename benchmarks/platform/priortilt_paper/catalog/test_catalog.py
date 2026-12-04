from types import SimpleNamespace

import numpy as np
import pytest
import stim
from build_snapshot import AUTHOR_REVISION, SNAPSHOT
from qec_benchmark_catalog import Catalog
from qec_benchmark_catalog.errors import ParameterError
from qec_decoder_sim.dem_manager import build_dem_matrices
from scipy.sparse import csc_matrix
from stage import MATRIX_SPEC, compare_conversion, event_supports


def test_exact_joint_domains_and_remote_author_records():
    catalog = Catalog.open(SNAPSHOT, offline=True)
    recipes = {
        "bb/priortilt-paper/bb144": (12, [0.001, 0.002, 0.003, 0.004, 0.005]),
        "bb/priortilt-paper/bb70": (9, [0.0005, 0.0008, 0.001, 0.002]),
        "gb/priortilt-paper/gb102": (9, [0.0005, 0.0008, 0.001, 0.002]),
    }
    assert {recipe.id for recipe in catalog.search()} == set(recipes)
    source_hashes, source_paths = set(), set()
    for recipe, (rounds, ps) in recipes.items():
        info = catalog.describe(recipe)
        assert info.source["revision"] == AUTHOR_REVISION
        assert info.validation_profile == "strict_raw_dem"
        assert catalog.available(recipe) == [
            {"p": p, "memory_basis": basis, "rounds": rounds}
            for p in ps for basis in ("X", "Z")
        ]
        for parameters in catalog.available(recipe):
            artifact = catalog.resolve(recipe, **parameters).artifact
            assert artifact["format"] == "stim"
            assert artifact["license"] == "CC-BY-NC-SA-4.0"
            assert "bundled_path" not in artifact
            source_hashes.add(artifact["sha256"])
            source_paths.add(artifact["locator"]["upstream_path"])
    assert len(source_hashes) == len(source_paths) == 26


@pytest.mark.parametrize("overrides", [
    {"p": 0.001001}, {"memory_basis": "XYZ"}, {"rounds": 9}, {"rounds": 12.0},
])
def test_unpublished_selections_are_rejected(overrides):
    catalog = Catalog.open(SNAPSHOT, offline=True)
    parameters = {"p": 0.001, "memory_basis": "X", "rounds": 12, **overrides}
    with pytest.raises(ParameterError):
        catalog.resolve("bb/priortilt-paper/bb144", **parameters)


def test_logical_only_events_and_boundary_probabilities():
    dem = stim.DetectorErrorModel("""
        error(0) D0
        error(0.25) D0
        error(0.25) L0
        error(0.25) L0
        error(1) D1 L0
        detector D2
        logical_observable L1
    """)
    native = build_dem_matrices(dem, spec=MATRIX_SPEC)
    expected = SimpleNamespace(
        check_matrix=csc_matrix([[1, 0, 0], [0, 0, 1], [0, 0, 0]]),
        observables_matrix=csc_matrix([[0, 1, 1], [0, 0, 0]]),
        priors=np.array([0.25, 0.375, 1.0]),
    )
    assert compare_conversion(dem, native, lambda _: expected) == {
        "empty_detector_support_events": 2, "logical_only_events": 2,
    }
    # This correction has H e = (1, 0, 0), O e = (1, 0) and cost log(5).
    correction = np.array([[1, 1, 0]], dtype=np.uint8)
    np.testing.assert_array_equal((native.H @ correction[0]) % 2, [1, 0, 0])
    prediction, cost = native.evaluate_corrections(correction)
    np.testing.assert_array_equal(prediction, [[True, False]])
    assert cost[0] == pytest.approx(np.log(5), rel=2e-16)
    expected.priors[1] = np.nextafter(expected.priors[1], 1)
    with pytest.raises(ValueError, match="f64 priors differ"):
        compare_conversion(dem, native, lambda _: expected)


def test_noop_is_retained_and_empty_detector_conflicts_are_reported():
    dem = stim.DetectorErrorModel("error(0.5)\nerror(1)\ndetector D0\nlogical_observable L0")
    assert event_supports(dem) == (2, 0)
    model = build_dem_matrices(dem, spec=MATRIX_SPEC)
    assert model.H.shape == model.O.shape == (1, 1)
    assert model.H.nnz == model.O.nnz == 0
    np.testing.assert_array_equal(model.priors, [0.5])

    dem.append("error", 0.25, [stim.target_logical_observable_id(0)])
    assert build_dem_matrices(dem, spec=MATRIX_SPEC).num_mechanisms == 2
    with pytest.raises(ValueError, match=r"detector support \(\).*source error 0.*source error 2"):
        event_supports(dem)
