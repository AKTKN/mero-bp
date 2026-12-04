"""Roster and bounded native receipts for the paper comparison."""

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
import stim
import yaml
from mero_bp import MeroBPDecoder
from qec_decoder_sim.benchmark import open_dataset
from qec_decoder_sim.benchmark.models import SamplingIdentity
from qec_decoder_sim.benchmark.sampling import DemSampler, unpack_detectors
from qec_decoder_sim.campaign import load_campaign_lock
from qec_decoder_sim.campaign.lock import point_from_lock
from qec_decoder_sim.campaign.spec import load_campaign_spec

BENCHMARK = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((BENCHMARK / "experiment_manifest.json").read_bytes())
RATES = {
    "bb144": ("0.001", "0.002", "0.003", "0.004", "0.005"),
    "bb70": ("0.0005", "0.0008", "0.001", "0.002"),
    "gb102": ("0.0005", "0.0008", "0.001", "0.002"),
}
ADAPTERS = ("mero_bp_matrix", "priortilt_matrix", "relay_bp_matrix", "beamsearch_upstream_matrix")


def test_exact_roster_and_fixed_identity_inputs():
    expected = {(code, p) for code, rates in RATES.items() for p in rates}
    assert len(MANIFEST["points"]) == len(expected) == 13
    assert {(point["code"], point["p"]) for point in MANIFEST["points"]} == expected
    assert set((BENCHMARK / "configs").rglob("*.yaml")) == {
        BENCHMARK / point["config"] for point in MANIFEST["points"]
    }
    seen = set()
    for point in MANIFEST["points"]:
        path = BENCHMARK / point["config"]
        plan = load_campaign_spec(path)
        raw = yaml.safe_load(path.read_bytes())
        assert plan.name == f"priortilt_paper_{point['code']}"
        assert plan.root_seed == 2026120402
        assert (
            plan.policy.max_shots,
            plan.policy.max_errors,
            plan.policy.target_relative_ci_half_width,
        ) == (
            1_000_000,
            None,
            None,
        )
        assert list(plan.analysis) == ["memory_x", "memory_z"]
        for entry, basis in zip(plan.sources, ("X", "Z"), strict=True):
            assert entry.id == f"memory_{basis.lower()}"
            assert entry.spec.snapshot == BENCHMARK / "catalog/snapshot.json"
            assert entry.spec.parameters["memory_basis"] == basis
            assert entry.spec.parameters["p"] == float(point["p"])
            assert entry.spec.parameters["rounds"] == (12 if point["code"] == "bb144" else 9)
            seen.add(point["sources"][entry.id]["sha256"])
        assert [case.spec.adapter for case in plan.decoders] == list(ADAPTERS)
        for case in plan.decoders:
            assert case.sources == ("memory_x", "memory_z")
            assert case.views == ("xyz",)
            assert case.spec.preprocessing.to_dict() == {
                "version": 1,
                "input_dem": "raw",
                "merge_policy": "detector_and_observable",
                "observable_conflicts": "error",
            }
        mero, prior, relay, beam = raw["decoders"]
        default = json.loads((BENCHMARK.parents[2] / "configs/mero_default.json").read_bytes())
        default.pop("schema_version")
        assert mero["parameters"] == default
        assert prior["parameters"]["initial_iters"] + 6 * prior["parameters"]["max_rounds"] == 18060
        assert prior["randomness"]["rng_stream_id"] != mero["randomness"]["rng_stream_id"]
        assert relay["parameters"]["pre_iter"] + relay["parameters"]["num_sets"] * 60 == 18080
        assert beam["parameters"] == {
            "beam_width": 32,
            "initial_iters": 40,
            "iters_per_round": 30,
            "max_rounds": 10,
            "num_results": 1,
        }
    assert len(seen) == 26


@pytest.fixture(scope="module")
def validation():
    root = os.environ.get("MERO_PAPER_VALIDATION")
    if root is None:
        pytest.skip("Set MERO_PAPER_VALIDATION to the dedicated local validation directory")
    return Path(root).resolve(strict=True)


def canonical_rows(dataset, count):
    cases = {}
    for batch in dataset.iter_batches(rows_per_batch=3):
        key = (batch.point_store_id, batch.sample_set_id, batch.decoder_case_id)
        rows = cases.setdefault(key, {})
        for index, shot in enumerate(batch.shot_id):
            if shot < count:
                assert shot not in rows
                rows[int(shot)] = (
                    batch.actual_obs_value[index].tobytes(),
                    batch.decoder.estimated_obs_value[index].tobytes(),
                    batch.decoder.correction_weight[index].tobytes(),
                    tuple(
                        (name, value[index].tobytes())
                        for name, value in sorted(batch.decoder.metadata.items())
                    ),
                )
    assert all(set(rows) == set(range(count)) for rows in cases.values())
    return cases


def test_recorded_continuation_exact_across_workers(validation):
    continued = open_dataset(validation / "resume/bb144")
    prefix = open_dataset(validation / "prefix-bb144")
    fresh = open_dataset(validation / "fresh/bb144")
    assert continued.dataset_id == prefix.dataset_id != fresh.dataset_id
    for dataset, n in ((prefix, 16), (continued, 32), (fresh, 32)):
        cases = dataset.verify(rows_per_batch=7).to_pylist()
        assert len(cases) == 8
        assert all(row["shots"] == row["max_shots"] == n and row["complete"] for row in cases)
        assert len({row["point_store_id"] for row in cases}) == 2
    assert len(canonical_rows(continued, 32)) == 8
    assert canonical_rows(continued, 32) == canonical_rows(fresh, 32)
    assert canonical_rows(continued, 16) == canonical_rows(prefix, 16)


def native_correction(label, model, resolved, syndrome, shot):
    parameters = json.loads(json.dumps(resolved["parameters"]))
    if label == "mero":
        # Scalar verification alone requests the final marginal. Simulation retains endpoints only.
        native = MeroBPDecoder(
            model.H,
            model.O,
            model.priors,
            parameters=parameters,
            prior_format="probability",
            get_detail=True,
        )
        result = native.decode(syndrome, shot_id=shot)
        return (result.marginals <= 0).astype(np.uint8), {"mero_bp.iterations": result.iterations}
    if label == "relay":
        from relay_bp import RelayDecoderF64

        assert parameters.pop("implementation") == "RelayDecoderF64"
        parameters["gamma_dist_interval"] = tuple(parameters["gamma_dist_interval"])
        native = RelayDecoderF64(model.H, model.priors, **parameters)
        result = native.decode_detailed_batch(syndrome[None, :].astype(np.uint8))[0]
        return result.decoding, {"relay_bp.iterations": result.iterations}
    if label == "priortilt":
        from priortilt_rs import PriorTiltDecoder
        from qec_decoder_sim.decoders.adapters.priortilt import derive_priortilt_shot_seed

        assert parameters.pop("precision") == "float64"
        schedule = parameters.pop("schedule")
        order = ("prob_positive", "pos_coef", "neg_coef", "threshold_factor")
        native = PriorTiltDecoder(
            model.H.tocsc(),
            model.priors,
            **parameters,
            **dict(zip(order, schedule["phases"][0], strict=True)),
        )
        native.set_round_schedule(
            np.array(schedule["ends"], dtype=np.int64),
            *np.ascontiguousarray(np.array(schedule["phases"]).T),
        )
        native.seed = derive_priortilt_shot_seed(parameters["seed"], shot)
        result = native.decode(syndrome.astype(np.uint8))
        return result, {
            "priortilt.iterations": native.iterations,
            "priortilt.rounds": native.rounds,
            "priortilt.native_converged": native.converge,
        }
    if label == "beamsearch":
        from qec_decoder_sim.decoders.adapters._beamsearch_upstream_process import BeamSearchProcess

        assert parameters.pop("native_lifecycle") == "isolated-fresh-instance-per-shot-v1"
        sidecar = BeamSearchProcess(model.H, model.priors, parameters, 512 * 1024**2)
        return np.frombuffer(sidecar.decode(syndrome), dtype=np.uint8), {}
    raise AssertionError(f"Unexpected decoder {label}")


@pytest.mark.parametrize(
    ("code", "p", "dataset_dir"),
    (
        ("bb144", "p0p003", "fresh/bb144"),
        ("bb70", "p0p001", "pilot/bb70"),
        ("gb102", "p0p001", "pilot/gb102"),
    ),
)
def test_installed_native_corrections_with_independent_scoring(validation, code, p, dataset_dir):
    path = validation / "prepared" / code / p / "benchmark.lock.json"
    plan = load_campaign_lock(path)
    dataset = open_dataset(validation / dataset_dir)
    for point in plan.points:
        prepared = point_from_lock(plan, point, plan.policy, matrices=True)
        raw = (path.parent / point["sampling"]["artifact"]["path"]).read_text()
        assert hashlib.sha256(raw.encode()).hexdigest() == point["sampling"]["artifact"]["sha256"]
        sampler = DemSampler(raw, SamplingIdentity(**point["sampling_identity"]), 32)
        block = sampler.block(0)
        m = stim.DetectorErrorModel(raw).num_detectors
        syndromes = unpack_detectors(block.packed_detectors, m)
        first_nonzero = int(np.flatnonzero(syndromes.any(axis=1))[0])
        for case in point["cases"]:
            record = case["record"]
            case_id = record["decoder_case_id"]
            view = prepared.plan.prepared_cases[case["local_id"]].view
            roles = dict(record["descriptor"]["metadata_roles"])
            model = view.matrix_model
            assert view.detector_map == tuple(range(m))
            correction, counters = native_correction(
                record["decoder"],
                model,
                case["resolved"],
                syndromes[first_nonzero],
                first_nonzero,
            )
            correction = np.asarray(correction, dtype=np.uint8)
            assert correction.shape == (model.num_mechanisms,) and np.all(correction <= 1)
            expected = (model.O @ correction) % 2
            consistent = np.array_equal((model.H @ correction) % 2, syndromes[first_nonzero])
            cost = math.fsum(math.log((1 - p) / p) for p in model.priors[correction.astype(bool)])
            seen = False
            for batch in dataset.iter_batches(
                point_store_id=point["point_store_id"], decoder_case_id=case_id
            ):
                assert batch.sample_set_id == sampler.sample_set_id
                np.testing.assert_array_equal(
                    batch.actual_obs_value, block.actual_obs_value[batch.shot_id]
                )
                if batch.shot_start <= first_nonzero < batch.shot_stop:
                    offset = first_nonzero - batch.shot_start
                    np.testing.assert_array_equal(
                        batch.decoder.estimated_obs_value[offset], expected
                    )
                    assert (
                        bool(batch.decoder.metadata[roles["syndrome_consistent"]][offset])
                        == consistent
                    )
                    assert math.isclose(
                        batch.decoder.correction_weight[offset], cost, rel_tol=2e-15, abs_tol=1e-14
                    )
                    for name, value in counters.items():
                        assert batch.decoder.metadata[name][offset] == value
                    seen = True
            assert seen
