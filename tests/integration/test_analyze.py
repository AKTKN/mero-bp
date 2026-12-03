"""Independent checks of count reductions, native coverage and confidence intervals."""

from __future__ import annotations

import importlib.util
import sys
import tracemalloc
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("qec_decoder_sim.benchmark.api")

from mero_bp.benchmark.analyze import (
    BB_METRIC,
    SURFACE_METRIC,
    Counts,
    _family_and_metric,
    aggregate_runs,
    metrics,
)
from qec_decoder_sim import benchmark
from qec_decoder_sim.benchmark import DecoderBatch, EvaluatedBatch, ExperimentSpec, run

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.integration


@pytest.fixture
def upstream_family(monkeypatch):
    source = ROOT / "build" / "pinned-simulator" / "examples" / "code_family" / "analyze.py"
    if not source.is_file():
        pytest.skip(
            "Extract the exact upstream archive under build/pinned-simulator for this comparison"
        )
    ref = importlib.util.spec_from_file_location("pinned_code_family_analysis", source)
    module = importlib.util.module_from_spec(ref)
    monkeypatch.setitem(sys.modules, ref.name, module)
    ref.loader.exec_module(module)
    return module


@pytest.mark.parametrize("metric", (SURFACE_METRIC, BB_METRIC))
@pytest.mark.parametrize(
    ("errors", "shots", "rounds"), ((0, 50, 5), (1, 50, 1), (1, 2, 3), (12, 12, 6))
)
def test_metric_and_clopper_pearson_match_pinned_analyzer(
    upstream_family, metric, errors, shots, rounds
):
    actual = metrics(errors, shots, rounds, metric)
    expected = upstream_family.summarize({"rounds": rounds}, shots, errors, 0, metric)
    fields = {
        "memory_error_rate": "memory_error_rate",
        "raw_ci_low": "memory_ci_low",
        "raw_ci_high": "memory_ci_high",
        "per_round_rate": "per_round_rate",
        "per_round_ci_low": "per_round_ci_low",
        "per_round_ci_high": "per_round_ci_high",
        "ci_reason": "per_round_interval_reason",
    }
    assert actual == {key: expected[field] for key, field in fields.items()}


def test_counts_keep_unconverged_shots_in_error_denominator():
    truth = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=bool)
    estimates = np.array([[0, 0], [1, 0], [1, 1], [1, 1]], dtype=bool)
    iterations = np.array([0, 3, 18060, 18060], dtype=np.uint32)
    converged = np.array([1, 1, 0, 0], dtype=bool)
    total = Counts()
    for start in (0, 2):
        span = slice(start, start + 2)
        decoder = DecoderBatch(
            estimates[span],
            np.zeros(2),
            {
                "mero_bp.iterations": iterations[span],
                "mero_bp.converged": converged[span],
            },
        )
        batch = EvaluatedBatch("sample", "case", start, decoder, truth[span])
        total += Counts.from_batch(batch)
    assert total.to_dict() == {
        "shots": 4,
        "errors": 2,
        "unconverged": 2,
        "valid_wrong": 1,
        "iteration_sum": 36123,
        "iteration_min": 0,
        "iteration_max": 18060,
        "iteration_mean": 36123 / 4,
        "per_observable": [1, 2],
    }


def test_native_replica_coverage_and_pooling(tmp_path):
    base = ExperimentSpec.from_yaml(ROOT / "configs" / "smoke_surface_minimal.yaml")
    base = replace(
        base,
        points=base.points[:1],
        cases=tuple(case for case in base.cases if case.mode == "z_only"),
        sampling=replace(base.sampling, shots_per_point=32),
        execution=replace(base.execution, cpus=1),
    )

    def replica(name: str, seed: int):
        return run(
            replace(
                base,
                storage=replace(base.storage, path=tmp_path / name),
                sampling=replace(base.sampling, root_seed=seed),
            )
        )

    seed = base.sampling.root_seed
    first = replica("first", seed)
    duplicate = replica("duplicate", seed)
    independent = replica("independent", seed + 1)
    with pytest.raises(ValueError, match="duplicate native run path"):
        aggregate_runs([(first.path, None), (first.path, None)])
    with pytest.raises(ValueError, match="duplicate native sample/case coverage"):
        aggregate_runs([(first.path, None), (duplicate.path, None)])
    summary = aggregate_runs([(first.path, None), (independent.path, None)])
    assert summary["complete"]
    (point,) = summary["points"]
    assert point["shots"] == 64
    assert len(set(point["sample_set_ids"])) == 2
    assert point["errors"] == first.summary["cases"][0]["k"] + independent.summary["cases"][0]["k"]


def test_unknown_native_provider_cannot_inherit_smoke_metric():
    point = {
        "point_id": "unknown-circuit",
        "provider": "other.provider",
        "construction": "bb72",
        "parameters": {"memory_basis": "Z"},
    }
    configuration = {"schema_version": 2, "analysis": {"metric": BB_METRIC}}
    with pytest.raises(ValueError, match="unsupported smoke circuit or metric.*unknown-circuit"):
        _family_and_metric(point, configuration, 12)


def test_aggregate_workspace_does_not_scale_with_total_shots(monkeypatch, tmp_path):
    batch_size = 256
    iteration_cap = 2**32 - 1
    truth = np.zeros((batch_size, 1), dtype=bool)
    estimate = truth.copy()
    estimate[0] = True
    cost = np.zeros(batch_size, dtype=np.float64)
    iterations = np.full(batch_size, 1, dtype=np.uint32)
    iterations[0] = iteration_cap
    convergence = np.ones(batch_size, dtype=bool)
    convergence[0] = False
    directory = tmp_path / "stream"
    point = {
        "point_id": "surface-d3",
        "sample_set_id": "sample",
        "distance": 3,
        "p": 0.001,
        "rounds": 3,
    }
    case = {
        "sample_set_id": "sample",
        "decoder_case_id": "case",
        "decoder": "mero_bp",
        "mode": "z_only",
        "view_model_hash": "view",
        "descriptor": {"correction_weight": {"model_hash": "weight"}},
    }

    class LazyReader:
        path = directory

        def __init__(self, blocks):
            self.blocks = blocks
            self.manifest = {
                "points": [point],
                "cases": [case],
                "configuration": {
                    "schema_version": 1,
                    "generator": "stim.surface_code.rotated_memory_z",
                },
                "revision": None,
                "science_id": "science",
                "run_id": "run",
                "source_hashes": {},
                "environment": {},
            }
            self.summary = {
                "complete": True,
                "progress_generation": 1,
                "cases": [{**case, "n": blocks * batch_size, "k": blocks}],
            }

        def iter_batches(self, *, decoder):
            assert decoder == "mero_bp"
            for index in range(self.blocks):
                result = DecoderBatch(
                    estimate,
                    cost,
                    {
                        "mero_bp.iterations": iterations,
                        "mero_bp.converged": convergence,
                    },
                )
                yield EvaluatedBatch("sample", "case", index * batch_size, result, truth)

    def aggregate(blocks):
        reader = LazyReader(blocks)
        monkeypatch.setattr(benchmark, "open_run", lambda _path: reader)
        return aggregate_runs([(directory, None)])["points"][0]

    aggregate(1)  # Warm imports before measuring Python-managed peak allocations.
    tracemalloc.start()
    try:
        aggregate(16)
        short_peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.reset_peak()
        result = aggregate(4096)
        long_peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert result["shots"] == 1_048_576
    assert result["errors"] == result["unconverged"] == 4096
    assert result["valid_wrong"] == 0 and result["per_observable"] == [4096]
    assert result["iteration_sum"] == 4096 * (iteration_cap + 255)
    assert long_peak < 512 * 1024 and long_peak <= short_peak + 256 * 1024
