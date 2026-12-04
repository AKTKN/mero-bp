"""Independent reporting checks for compaction ordering and endpoint conventions."""

from collections import Counter
from math import isclose
from types import SimpleNamespace

import numpy as np
import pytest
from report import SURFACE_METRIC, Tally, intervals, quantile


def case():
    return SimpleNamespace(
        row={
            "sample_set_id": "sample", "progress_generation": 7, "analysis_metric": SURFACE_METRIC,
            "confidence_level": 0.95, "interval_method": "clopper_pearson",
        },
        state=SimpleNamespace(record={
            "adapter": "mero_bp_matrix", "parameters": {"max_iterations": 8},
            "view": {"num_observables": 1},
            "descriptor": {
                "metadata_roles": [
                    ["syndrome_consistent", "test.valid"],
                    ["native_converged", "test.stopped"],
                ],
                "iteration_units": [["test.iteration", "bp_iteration"]],
            },
        }),
    )


def batch(start, stop):
    ids = np.arange(start, stop)
    return SimpleNamespace(
        sample_set_id="sample",
        shot_id=ids,
        progress_generation=7,
        shot_start=start,
        shot_stop=stop,
        count=stop - start,
        actual_obs_value=np.array([[False], [True], [True]])[ids],
        decoder=SimpleNamespace(
            estimated_obs_value=np.array([[False], [False], [True]])[ids],
            metadata={
                "test.valid": np.array([True, True, False])[ids],
                "test.stopped": np.array([False, True, False])[ids],
                "test.iteration": np.array([2, 4, 8], dtype=np.uint32)[ids],
            },
        ),
    )


def test_report_recounts_roles_and_checks_shot_identity_across_compacted_segments():
    normal = Tally(case())
    normal.ingest(batch(0, 3))
    compacted = Tally(case())
    compacted.ingest(batch(2, 3))
    compacted.ingest(batch(0, 2))
    assert compacted.coverage == normal.coverage == [(0, 3)]
    assert compacted.truth == normal.truth
    assert compacted.per_observable == [1]
    assert compacted.errors == 1
    assert compacted.syndrome_inconsistent == 1
    assert compacted.logical_or_inconsistent == 2
    assert compacted.native_nonconverged == 2
    assert compacted.summarize_metadata()["iterations"]["test.iteration"]["median"] == 4
    with pytest.raises(ValueError, match="Duplicate committed shot"):
        compacted.ingest(batch(1, 2))


def test_exact_zero_count_limit_and_invalid_parity_branch():
    zero = intervals(0, 10_000, 5, SURFACE_METRIC)
    assert zero["per_round_rate"] == 0
    assert isclose(zero["endpoint_ci_high"], 1 - 0.025 ** (1 / 10_000), rel_tol=1e-8)
    assert isclose(
        zero["per_round_ci_high"], (1 - (1 - 2 * zero["endpoint_ci_high"]) ** 0.2) / 2,
    )
    outside = intervals(5, 10, 5, SURFACE_METRIC)
    assert outside["endpoint_ci_high"] > 0.5
    assert outside["per_round_ci_low"] is not None
    assert outside["per_round_ci_high"] is None
    assert quantile(Counter({3: 1, 7: 1}), 2, 0.5) == 5
