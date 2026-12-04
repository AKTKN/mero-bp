"""Independent endpoint, interval, and streaming pairing expectations."""

from __future__ import annotations

import hashlib
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture(scope="module")
def analyzer():
    path = Path(__file__).resolve().parents[1] / "scripts" / "analyze.py"
    spec = spec_from_file_location("priortilt_paper_analyzer_tests", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_out_of_order_spans_merge_and_reject_duplicates(analyzer):
    spans = []
    for start, stop in [(6, 8), (2, 4), (0, 2)]:
        analyzer.add_span(spans, start, stop)
    assert spans == [(0, 4), (6, 8)]
    for start, stop in [(0, 4), (3, 5), (4, 7), (6, 8)]:
        with pytest.raises(ValueError, match="Duplicate committed shot IDs"):
            analyzer.add_span(spans, start, stop)
        assert spans == [(0, 4), (6, 8)]
    analyzer.add_span(spans, 4, 6)
    assert spans == [(0, 8)]


def synthetic_case(*, consistency=True, native=True):
    metadata = {}
    if consistency:
        metadata["syndrome"] = np.array([True, True, False, False])
    if native:
        metadata["native"] = np.array([True, False, True, False])
    roles = [
        (role, field) for role, field in (
            ("syndrome_consistent", "syndrome"), ("native_converged", "native")
        ) if field in metadata
    ]
    model = b"{}"
    model_hash = hashlib.sha256(model).hexdigest()
    record = {
        "implementation": {"name": "synthetic"},
        "view": {"num_observables": 2, "matrix_model_hash": model_hash},
        "descriptor": {
            "metadata_schema": {"fields": [
                {"name": field, "trailing_shape": [], "dtype": "bool"} for field in metadata
            ]},
            "metadata_roles": roles,
            "correction_weight": {
                "formula": "prior_log_odds_sum",
                "variable_domain": "dem_matrix_variable",
                "probability_source": "dem_matrix_original_priors",
                "log_base": "e",
                "model_hash": model_hash,
            },
        },
    }
    snapshot = SimpleNamespace(
        state=SimpleNamespace(record=record),
        row={
            "sample_set_id": "test-sample",
            "shots": 4,
            "errors": 2,
            "per_observable_errors": [2, 0],
            "syndrome_inconsistent_count": 2 if consistency else None,
            "logical_or_syndrome_inconsistent_count": 3 if consistency else None,
            "native_nonconverged_count": 2 if native else None,
        },
        progress_generation=7,
        read_case_artifact=lambda _: model,
    )
    actual = np.array([[0, 0], [0, 0], [1, 1], [1, 0]], dtype=bool)
    predictions = np.array([[0, 0], [1, 0], [1, 1], [0, 0]], dtype=bool)

    def batch(start, stop):
        rows = slice(start, stop)
        return SimpleNamespace(
            sample_set_id="test-sample",
            progress_generation=7,
            shot_id=np.arange(start, stop),
            shot_start=start,
            shot_stop=stop,
            count=stop - start,
            actual_obs_value=actual[rows],
            decoder=SimpleNamespace(
                estimated_obs_value=predictions[rows],
                correction_weight=np.zeros(stop - start),
                metadata={field: values[rows] for field, values in metadata.items()},
            ),
        )

    return snapshot, batch


@pytest.mark.parametrize(("consistency", "native"), [(True, True), (True, False), (False, True), (False, False)])
def test_observable_mismatch_union_and_missing_roles(analyzer, consistency, native):
    snapshot, batch = synthetic_case(consistency=consistency, native=native)
    tally = analyzer.CaseTally(snapshot)
    later = tally.ingest(batch(2, 4))
    earlier = tally.ingest(batch(0, 2))
    summary = tally.result()
    assert [summary[key] for key in ("N", "M")] == [4, 2]
    expected = [1, 1, 2, 3] if consistency else [None] * 4
    assert [summary[key] for key in ("C", "W", "U", "F")] == expected
    assert [*earlier, *later] == ([0, 3, 2, 3] if consistency else [0, 1, 0, 1])
    assert summary["endpoint_intervals"]["M"]["estimate"] == 0.5
    assert summary["endpoint_intervals"]["F"]["estimate"] == (0.75 if consistency else None)
    assert summary["native_nonconverged"] == (2 if native else None)
    assert summary["native_consistency_agreement"] == (2 if native and consistency else None)
    assert summary["single_shot_latency_seconds"] is None
    assert summary["work"] is None


def test_tally_rejects_bad_prefix_and_missing_declared_field(analyzer):
    snapshot, batch = synthetic_case()
    tally = analyzer.CaseTally(snapshot)
    tally.ingest(batch(1, 4))
    with pytest.raises(ValueError, match="committed prefix"):
        tally.result()
    with pytest.raises(ValueError, match="Duplicate committed shot IDs"):
        tally.ingest(batch(1, 4))
    incomplete = batch(0, 4)
    incomplete.decoder.metadata.pop("syndrome")
    with pytest.raises(ValueError, match="metadata fields differ"):
        analyzer.CaseTally(snapshot).ingest(incomplete)


def test_exact_zero_interval_and_linear_sum_of_unequal_bases(analyzer):
    # With no events the binomial probability of zero yields the exact upper limit.
    assert analyzer.exact_rate(0, 4) == pytest.approx(
        {"estimate": 0, "low": 0, "high": 1 - 0.025**0.25}, abs=1e-12
    )
    assert analyzer.summed_rate(1, 1, 0, 3, 12) == pytest.approx(
        {"estimate": 1 / 12, "low": 0.0125 / 12, "high": (2 - 0.0125**(1 / 3)) / 12},
        abs=1e-12,
    )
    assert analyzer.summed_rate(0, 4, None, 0, 9) == {"estimate": None, "low": None, "high": None}


class TracedFile(BytesIO):
    def __init__(self, truth, flags):
        super().__init__(bytes(value for row in zip(truth, flags, strict=True) for value in row))
        self.reads = []

    def read(self, size):
        self.reads.append(size)
        return super().read(size)


def test_paired_comparison_reads_common_prefix_in_bounded_blocks(analyzer, monkeypatch):
    monkeypatch.setattr(analyzer, "ROWS", 2)
    truth = [3, 0, 2, 1, 1, 3]
    left = TracedFile(truth, [3, 0, 2, 0, 1, 0])
    right = TracedFile([*truth[:5], 0], [0, 3, 0, 0, 1, 3])
    totals = {"left": {"M": 2, "F": 2}, "right": {"M": 3, "F": 2}}
    cases = {"left": left, "right": right}
    [pair] = analyzer.pair_batches(cases, totals, prefix=5, stride=2)
    assert left.reads == right.reads == [4, 4, 2]
    assert pair["shots"] == 5
    assert [pair["M"][field] for field in ("left_only", "right_only", "risk_difference")] == [1, 1, 0]
    assert [pair["F"][field] for field in ("left_only", "right_only", "risk_difference")] == [2, 1, 0.2]
    assert pair["F"]["mcnemar_exact_p"] == 1.0
    totals["right"]["F"] = None
    [partial] = analyzer.pair_batches(cases, totals, prefix=5, stride=2)
    assert partial["F"] is None
    assert partial["M"] == pair["M"]
    with pytest.raises(ValueError, match="truth differs at or after shot 4"):
        analyzer.pair_batches(cases, totals, prefix=6, stride=2)


def test_work_quantiles_use_exact_integer_histogram(analyzer):
    # The six sorted work counts are 1, 1, 3, 5, 9, 11.
    work = analyzer.work_distribution(Counter({1: 2, 3: 1, 5: 1, 9: 1, 11: 1}), "bp_iteration")
    assert work == {
        "unit": "bp_iteration",
        "count": 6,
        "min": 1,
        "max": 11,
        "mean": 5,
        "median": 4,
        "p95": pytest.approx(10.5),
        "p99": pytest.approx(10.9),
        "p99_9": pytest.approx(10.99),
    }
    assert analyzer.work_distribution(Counter(), "bp_iteration") is None


def test_resource_projection_uses_complete_fresh_points(analyzer):
    fresh = {
        "last_attempt_execution_cpus": 2,
        "observations": {
            "attempts": 1, "durable_decoder_rows": 40, "durable_parquet_bytes": 480,
            "wall_seconds": 45.0, "process_cpu_seconds_including_reaped_children": 36.0,
        },
    }
    resumed = {**fresh, "observations": {**fresh["observations"], "attempts": 2}}
    rows = [
        {"N": 10, "native": {"point_store_id": store, "complete": store != "partial" or i != 3}}
        for store in ("fresh", "partial", "resumed") for i in range(4)
    ]
    projection = analyzer.project_resources(rows, {"fresh": fresh, "partial": fresh, "resumed": resumed}, 20)
    assert projection["projected_physical_points"] == 1
    assert projection["points"][0]["point_store_id"] == "fresh"
    assert projection["totals_for_projected_points"] == {
        "cpu_hours": 0.02,
        "allocated_cpu_hours": 0.05,
        "wall_hours_at_measured_geometry": 0.025,
        "parquet_bytes": 960,
    }
