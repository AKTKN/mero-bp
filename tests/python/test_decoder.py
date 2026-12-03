from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import threading

import numpy as np
import pytest
from scipy import sparse

from mero_bp import IOPolicy, MeroBPDecoder, MeroBPParameters
from mero_bp.decoder import _derive_ids


ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests" / "fixtures"
INTERFACE = json.loads((FIXTURES / "interface_golden_cases.json").read_text(encoding="utf-8"))
TINY = json.loads((FIXTURES / "tiny_golden_cases.json").read_text(encoding="utf-8"))["decode_units"]
RESULT_FIELDS = ("estimated_observables", "correction_weight", "iterations", "converged", "marginals")


def bits(values):
    return np.asarray(values, dtype=np.uint8)


def pair_decoder(**kwargs):
    return MeroBPDecoder(bits([[1, 1]]), bits([[0, 1]]), [0.1, 0.2], **kwargs)


def pulse_decoder(checks=1, observables=1, **kwargs):
    h = np.zeros((checks, 2), dtype=np.uint8)
    h[-1] = [1, 1]
    o = np.zeros((observables, 2), dtype=np.uint8)
    o[np.arange(observables), (np.arange(observables) + 1) % 2] = 1
    return MeroBPDecoder(h, o, [1.0, 1.0], prior_format="llr",
                         parameters={"max_iterations": 67}, **kwargs)


def assert_array_exact(actual, expected):
    np.testing.assert_array_equal(actual, expected)
    if isinstance(actual, np.ndarray) and actual.dtype == np.float64:
        np.testing.assert_array_equal(actual.view(np.uint64), np.asarray(expected).view(np.uint64))


def assert_batch(actual, expected, order=slice(None)):
    for field in RESULT_FIELDS:
        reference = getattr(expected, field)
        if reference is None:
            assert getattr(actual, field) is None
        else:
            assert_array_exact(getattr(actual, field), reference[order])


def test_public_toy_and_result_ownership():
    pair = pair_decoder(get_detail=True)
    odd = pair.decode(bits([1]), shot_id=9)
    assert odd.iterations == 1 and isinstance(odd.iterations, int)
    assert odd.converged is True
    assert odd.estimated_observables.shape == (1,)
    assert odd.estimated_observables.dtype == np.bool_
    assert odd.estimated_observables.tolist() == [True]
    assert odd.correction_weight == math.log(4.0)
    assert isinstance(odd.correction_weight, float)
    assert odd.marginals.dtype == np.float64
    # The core subtracts two separately rounded prior logarithms.
    np.testing.assert_allclose(odd.marginals, [math.log(9 / 4), -math.log(9 / 4)],
                               rtol=0, atol=2 * math.ulp(math.log(9 / 4)))
    saved = odd.marginals.copy()
    even = pair.decode(bits([0]), shot_id=np.uint64(2**64 - 1))
    assert even.iterations == 0 and even.converged is True
    assert even.correction_weight == 0.0 and even.estimated_observables.tolist() == [False]
    assert_array_exact(even.marginals, np.array([math.log(9), math.log(4)]))
    assert_array_exact(odd.marginals, saved)
    for array in (odd.marginals, odd.estimated_observables):
        assert array.flags.owndata and not array.flags.writeable
        with pytest.raises(ValueError):
            array[0] = 0
    with pytest.raises(FrozenInstanceError):
        odd.iterations = 8

    no_detail = pair_decoder().decode(bits([1]), shot_id=9)
    for field in RESULT_FIELDS[:-1]:
        np.testing.assert_array_equal(getattr(no_detail, field), getattr(odd, field))
    assert no_detail.marginals is None


@pytest.mark.parametrize("case", TINY, ids=[case["name"] for case in TINY])
def test_tiny_goldens_public_api(case):
    decoder = MeroBPDecoder(bits(case["H"]), bits(case["O"]), case["prior_llr"], prior_format="llr",
                            parameters={"max_iterations": case["max_iterations"]}, get_detail=True)
    result = decoder.decode(bits(case["syndrome"]), shot_id=0)
    assert result.iterations == case["expected_iterations"]
    assert result.converged == case["expected_converged"]
    assert result.estimated_observables.tolist() == case["expected_prediction"]
    assert_array_exact(result.marginals, np.asarray(case["expected_marginal"], dtype=np.float64))
    assert (result.marginals <= 0).tolist() == case["expected_correction"]


def test_default_snapshot_nested_overrides_and_parameter_types():
    defaults = json.loads((ROOT / "configs" / "mero_default.json").read_text(encoding="utf-8"))
    decoder = pair_decoder()
    assert decoder.parameters.to_dict() == defaults
    canonical = json.dumps(defaults, sort_keys=True, separators=(",", ":"), allow_nan=False)
    assert decoder.parameters.to_json() == canonical
    assert decoder.parameters_sha256 == hashlib.sha256(canonical.encode()).hexdigest()

    overrides = {"memory": {"mean_window": 4}, "offset": {"phases": [
        {"positive_probability": 0.12}, {}, {},
    ]}, "llr_clip": 5.0}
    configured = pair_decoder(parameters=overrides)
    modified = configured.parameters.to_dict()
    defaults["memory"]["mean_window"] = 4
    defaults["offset"]["phases"][0]["positive_probability"] = 0.12
    defaults["llr_clip"] = 5.0
    assert modified == defaults
    assert configured.parameters == MeroBPParameters.from_mapping(defaults)
    assert configured.parameters_sha256 != decoder.parameters_sha256
    modified["memory"]["mean_window"] = 99
    overrides["memory"]["mean_window"] = 99
    assert configured.parameters.memory.mean_window == 4
    with pytest.raises(FrozenInstanceError):
        configured.parameters.memory.mean_window = 1
    with pytest.raises(AttributeError):
        configured.get_detail = True

    rejected = [
        {"mystery": True}, {"memory": {"destination_hstory_weight": 3}},
        {"memory": {"mean_window": True}}, {"memory": {"absolute_window": 0}},
        {"max_iterations": -1}, {"max_iterations": 2**32}, {"max_iterations": 1.5},
        {"rng_seed": -1}, {"rng_seed": 2**64}, {"llr_clip": np.inf},
        {"offset": {"enabled": 1}}, {"offset": {"window": 61}},
        {"offset": {"phases": [{"through_iteration": 781}, {}, {}]}},
        {"offset": {"phases": [{"unknown": 1}, {}, {}]}},
    ]
    for parameters in rejected:
        with pytest.raises((ValueError, TypeError)):
            pair_decoder(parameters=parameters)
    assert pair_decoder(parameters={"max_iterations": 2**32 - 1}).parameters.max_iterations == 2**32 - 1


@pytest.mark.parametrize("format_name", ["dense", "csr", "csc"])
def test_matrix_layout_and_immutable_inputs(format_name):
    dense_h = bits([[1, 1, 0], [0, 1, 1]])
    dense_o = bits([[1, 0, 1], [0, 1, 0]])
    if format_name == "dense":
        h, o = dense_h, np.asfortranarray(dense_o)
    elif format_name == "csr":
        h = sparse.csr_matrix((bits([1, 1, 1, 1, 0]), [1, 0, 2, 1, 0], [0, 2, 5]), shape=(2, 3))
        o = sparse.csr_array(dense_o)
    else:
        h, o = sparse.csc_array(dense_h), sparse.csc_matrix(dense_o)
    prior = np.array([3.0, 1.0, 3.0])
    reference = MeroBPDecoder(dense_h, dense_o, prior, prior_format="llr", get_detail=True)
    actual = MeroBPDecoder(h, o, prior, prior_format="llr", get_detail=True)
    if format_name == "dense":
        h[:] = o[:] = 0
    else:
        h.data[:] = o.data[:] = 0
    prior[:] = 99
    rows = bits([[1, 1], [0, 0]])
    copied_rows = rows.copy()
    expected = reference.decode_batch(rows)
    results = actual.decode_batch(rows)
    assert_batch(results, expected)
    assert actual.working_memory_bytes() == reference.working_memory_bytes()
    assert results.estimated_observables.tolist() == [[False, True], [False, False]]
    assert results.iterations.tolist() == [1, 0]
    assert_array_exact(results.marginals, np.array([[2.0, -5.0, 2.0], [3.0, 1.0, 3.0]]))
    np.testing.assert_array_equal(rows, copied_rows)


def test_reject_matrix_values_duplicates_and_prior_before_narrowing():
    h = bits([[1, 1]])
    o = bits([[0, 1]])
    for invalid in (np.array([[1, 256]]), np.array([[1, np.nan]]), np.array([[1, 0.4]]),
                    np.array([[1, 0]], dtype=complex), h.ravel()):
        with pytest.raises((ValueError, TypeError)):
            MeroBPDecoder(invalid, o, [0.1, 0.2])
    for invalid in (o.T, o.ravel()):
        with pytest.raises(ValueError):
            MeroBPDecoder(h, invalid, [0.1, 0.2])
    for prior in ([0.1, 0], [0.1, 0.5], [0.1, np.inf], [0.1, np.nan], [0.1], [[0.1, 0.2]],
                  [0.1, 1e-320], [True, False], [0.1 + 0j, 0.2 + 0j]):
        with pytest.raises((ValueError, TypeError)):
            MeroBPDecoder(h, o, prior)
    with pytest.raises(ValueError, match="prior_format"):
        MeroBPDecoder(h, o, [0.1, 0.2], prior_format="auto")
    with pytest.raises(ValueError, match="prior"):
        MeroBPDecoder(h, o, [1.0, -0.0], prior_format="llr")

    dup_csr = sparse.csr_matrix((bits([1, 0]), [1, 1], [0, 2]), shape=(1, 2))
    dup_csc = sparse.csc_matrix((bits([0, 1]), [0, 0], [0, 2, 2]), shape=(1, 2))
    for invalid in (dup_csr, dup_csc):
        before = invalid.data.copy()
        with pytest.raises(ValueError, match="duplicate"):
            MeroBPDecoder(invalid, o, [0.1, 0.2])
        np.testing.assert_array_equal(invalid.data, before)
    big = sparse.csr_matrix((1, 2**32), dtype=bool)
    with pytest.raises(ValueError, match="uint32"):
        MeroBPDecoder(big, o, [0.1, 0.2])


def test_batch_explicit_ids_packing_and_layout():
    decoder = pulse_decoder(9, 70, get_detail=True)
    rows = np.zeros((4, 9), dtype=np.uint8)
    rows[[0, 1, 3], -1] = 1
    ids = np.array([0, 4, 2**64 - 1, 0], dtype=np.uint64)
    expected = decoder.decode_batch(rows, shot_ids=ids)
    assert expected.estimated_observables.shape == (4, 70)
    assert expected.estimated_observables.dtype == np.bool_
    assert expected.converged.dtype == np.bool_
    assert expected.iterations.dtype == np.uint32
    assert expected.correction_weight.dtype == np.float64
    assert expected.marginals.shape == (4, 2)
    assert expected.iterations.tolist() == [61, 61, 0, 61]
    assert expected.estimated_observables[0, :4].tolist() == [True, False, True, False]
    assert expected.estimated_observables[1, :4].tolist() == [False, True, False, True]
    for field in RESULT_FIELDS:
        array = getattr(expected, field)
        assert array.flags.owndata and not array.flags.writeable

    order = np.array([1, 3, 2, 0])
    assert_batch(decoder.decode_batch(rows[order], shot_ids=ids[order].tolist()), expected, order)
    reverse = decoder.decode_batch(rows[::-1], shot_ids=ids[::-1], output_bit_packed=True)
    assert reverse.estimated_observables.shape == (4, 9)
    assert reverse.estimated_observables.dtype == np.uint8
    np.testing.assert_array_equal(reverse.estimated_observables,
                                  np.packbits(expected.estimated_observables[::-1], axis=1, bitorder="little"))
    assert reverse.estimated_observables[2, -1] == 42
    assert reverse.estimated_observables[3, -1] == 21
    packed = np.packbits(rows, axis=1, bitorder="little")
    assert_batch(decoder.decode_batch(packed, shot_ids=ids, bit_packed=True), expected)
    segments = tuple(decoder.iter_decode_batches(rows, shot_ids=ids, batch_size=3))
    assert_batch(segments[0], expected, slice(3))
    assert_batch(segments[1], expected, slice(3, None))
    for i in range(len(rows)):
        result = decoder.decode(rows[i].astype(bool), shot_id=int(ids[i]))
        for field in RESULT_FIELDS:
            np.testing.assert_array_equal(getattr(result, field), getattr(expected, field)[i])

    packed[-1, -1] |= 2
    with pytest.raises(ValueError, match="padding"):
        decoder.decode_batch(packed, shot_ids=ids, bit_packed=True)
    assert_batch(decoder.decode_batch(rows, shot_ids=ids), expected)


def test_default_identity_known_vectors_and_independent_process():
    for case in INTERFACE["content_id_cases"]:
        rows = bits(case["syndrome"])[None, :]
        packed = np.packbits(rows, axis=1, bitorder="little")
        payload = case["num_checks"].to_bytes(8, "little") + packed.tobytes()
        expected_digest = hashlib.blake2b(payload, digest_size=8, person=b"MERO-SHOT-v1").digest()
        assert packed.tobytes().hex() == case["packed_hex"]
        assert payload.hex() == case["payload_hex"]
        assert expected_digest.hex() == case["digest_hex"]
        assert int.from_bytes(expected_digest, "little") == case["expected_shot_id"]
        assert _derive_ids(rows, case["num_checks"], False).tolist() == [case["expected_shot_id"]]
        assert _derive_ids(packed, case["num_checks"], True).tolist() == [case["expected_shot_id"]]

    rows = bits([[1], [0], [1]])
    decoder = pulse_decoder(get_detail=True)
    batch = decoder.decode_batch(rows)
    assert_batch(decoder.decode_batch(rows, shot_ids=[9677709026784058914, 2362268184159345397,
                                                       9677709026784058914]), batch)
    assert_batch(decoder.decode_batch(rows, bit_packed=True), batch)
    assert_batch(pulse_decoder(get_detail=True).decode_batch(rows[::-1]), batch)
    with multiprocessing.get_context("spawn").Pool(1) as process:
        other = process.apply(_decode_content_in_process, (rows,))
    assert_batch(other, batch)


def _decode_content_in_process(rows):
    return pulse_decoder(get_detail=True).decode_batch(rows)


def test_empty_zero_observables_and_input_rejections():
    decoder = pulse_decoder(9, 0, get_detail=True)
    no_rows = np.zeros((0, 9), dtype=np.uint8)
    result = decoder.decode_batch(no_rows, shot_ids=np.empty(0, dtype=np.uint64))
    assert result.estimated_observables.shape == (0, 0)
    assert result.marginals.shape == (0, 2)
    assert result.iterations.shape == result.correction_weight.shape == result.converged.shape == (0,)
    assert list(decoder.iter_decode_batches(no_rows)) == []
    packed = decoder.decode_batch(bits([[0, 1], [0, 0]]), bit_packed=True, output_bit_packed=True)
    assert packed.estimated_observables.shape == (2, 0)
    assert packed.estimated_observables.dtype == np.uint8
    dense = pulse_decoder()
    for invalid in (np.array([[1]], dtype=np.int64), np.array([[1.0]]), bits([1]), bits([[1, 0]]), bits([[2]])):
        with pytest.raises((TypeError, ValueError)):
            dense.decode_batch(invalid)
    for invalid in (-1, 2**64, 1.5, True):
        with pytest.raises((TypeError, ValueError)):
            dense.decode(bits([1]), shot_id=invalid)
    for invalid in (np.array([1.0]), np.array([-1]), bits([[1]]), [], [1, 2], [True]):
        with pytest.raises((TypeError, ValueError)):
            dense.decode_batch(bits([[1]]), shot_ids=invalid)
    with pytest.raises(TypeError, match="packed"):
        dense.decode_batch(np.array([[True]], dtype=bool), bit_packed=True)
    assert dense.decode(bits([0])).converged


def test_bounded_requests_and_noncontiguous_memmap(tmp_path, monkeypatch):
    store = np.memmap(tmp_path / "syndromes", dtype=np.uint8, mode="w+", shape=(5, 18))
    store[:] = 0
    store[::2, 16] = 1
    rows = store[:, ::2]
    assert not rows.flags.c_contiguous
    ids = np.array([0, 99, 2**64 - 1, 99, 4, 99, 8, 99, 0, 99], dtype=np.uint64)[::2]
    decoder = pulse_decoder(9, 1, get_detail=True,
                            io_policy=IOPolicy(max_output_bytes=90, max_conversion_bytes=34))
    reference = pulse_decoder(9, 1, get_detail=True).decode_batch(rows, shot_ids=ids)
    with pytest.raises(ValueError, match=r"output requires 150 bytes, limit is 90.*iter_decode_batches"):
        decoder.decode_batch(rows, shot_ids=ids)
    with pytest.raises(ValueError, match=r"conversion requires 51 bytes, limit is 34"):
        decoder.decode_batch(rows[:3], shot_ids=ids[:3])
    chunks = list(decoder.iter_decode_batches(rows, shot_ids=ids, batch_size=5000))
    assert [len(chunk.iterations) for chunk in chunks] == [2, 2, 1]
    for i, chunk in enumerate(chunks):
        assert_batch(chunk, reference, slice(i * 2, (i + 1) * 2))

    tight = pulse_decoder(get_detail=True, io_policy=IOPolicy(max_output_bytes=29))
    with pytest.raises(ValueError, match="output requires 30 bytes, limit is 29"):
        next(tight.iter_decode_batches(bits([[1]])))
    with pytest.raises(ValueError, match="batch_size"):
        next(decoder.iter_decode_batches(rows, batch_size=0, shot_ids=ids))

    # A metadata-only array makes whole-input copies unacceptable. The byte
    # check must reject it before _execute (the conversion/decode boundary).
    huge_rows = np.broadcast_to(bits([[0]]), (2**32, 1))
    monkeypatch.setattr(tight, "_execute", lambda *args: pytest.fail("oversized request was executed"))
    with pytest.raises(ValueError, match=rf"output requires {30 * 2**32} bytes"):
        tight.decode_batch(huge_rows)


def test_exact_workspace_cap_and_numerical_error_reuse():
    decoder = pulse_decoder(checks=9, observables=70)
    size = decoder.working_memory_bytes()
    breakdown = decoder.memory_breakdown()
    assert size == sum(breakdown.values()) and size > 0
    breakdown.clear()
    assert decoder.memory_breakdown()
    assert pulse_decoder(9, 70, max_workspace_bytes=size).working_memory_bytes() == size
    with pytest.raises((ValueError, OverflowError), match="workspace"):
        pulse_decoder(9, 70, max_workspace_bytes=size - 1)
    with pytest.raises((ValueError, OverflowError), match="limit"):
        pair_decoder(max_workspace_bytes=4096, parameters={"memory": {"mean_window": 2**32 - 1}})

    overflow = MeroBPDecoder(bits([[1]]), bits([[1]]), [1e308], prior_format="llr", get_detail=True)
    with pytest.raises((ValueError, OverflowError), match="nonfinite"):
        overflow.decode(bits([1]))
    recovered = overflow.decode(bits([0]))
    assert recovered.converged and recovered.iterations == 0 and recovered.marginals[0] == 1e308


@pytest.fixture(scope="module")
def historical_data():
    with np.load(FIXTURES / "bb144_graph.npz") as graph, np.load(FIXTURES / "bb144_shots.npz") as shots:
        shapes = tuple(int(graph[f"num_{field}"]) for field in ("checks", "variables", "observables"))
        check = sparse.csr_matrix((np.ones(graph["check_indices"].size, dtype=bool),
                                   graph["check_indices"], graph["check_indptr"]),
                                  shape=(shapes[0], shapes[1]))
        observable = sparse.csr_matrix((np.ones(graph["observable_indices"].size, dtype=bool),
                                        graph["observable_indices"], graph["observable_indptr"]),
                                       shape=(shapes[2], shapes[1]))
        # Materialize the decoder inputs, conformance outputs, and evaluation
        # truth separately. Tests pass only syndromes and IDs to the decoder.
        data = {name: shots[name] for name in shots.files if name != "truth_observables_packed"}
        return check, observable, graph["prior_llr"], data


@pytest.mark.regression
def test_full_historical_public_api(historical_data):
    check, observable, prior, shots = historical_data
    decoder = MeroBPDecoder(check, observable, prior, prior_format="llr", get_detail=True)
    batch = decoder.decode_batch(shots["syndromes_packed"], shot_ids=shots["shot_ids"],
                                 bit_packed=True, output_bit_packed=True)
    np.testing.assert_array_equal(batch.estimated_observables, shots["expected_predictions_packed"])
    np.testing.assert_array_equal(batch.iterations, shots["expected_iterations"])
    np.testing.assert_array_equal(batch.converged, shots["expected_converged"])
    assert_array_exact(batch.marginals, shots["expected_final_marginals"])
    hard = batch.marginals <= 0
    np.testing.assert_array_equal(np.packbits(hard, axis=1, bitorder="little"),
                                  shots["expected_corrections_packed"])
    syndrome = np.unpackbits(shots["syndromes_packed"], axis=1, bitorder="little", count=check.shape[0])
    candidate_parity = (check.astype(np.int64) @ hard.astype(np.int64).T).T % 2
    np.testing.assert_array_equal(np.count_nonzero(candidate_parity != syndrome, axis=1),
                                  shots["expected_residual_weight"])
    costs = {case["shot_id"]: float.fromhex(case["prior_weight_hex"])
             for case in INTERFACE["prior_cost_cases"]}
    assert_array_exact(batch.correction_weight, np.array([costs[int(key)] for key in shots["shot_ids"]]))

    with np.load(FIXTURES / "bb144_shots.npz") as archive:
        truth = archive["truth_observables_packed"]
    assert batch.converged[3] and np.any(truth[3] != batch.estimated_observables[3])
    assert not batch.converged[4] and np.all(truth[4] == batch.estimated_observables[4])
    order = [3, 0, 1]
    reversed_chunks = list(decoder.iter_decode_batches(shots["syndromes_packed"][order],
                                                       shot_ids=shots["shot_ids"][order], batch_size=2,
                                                       bit_packed=True, output_bit_packed=True))
    assert_batch(reversed_chunks[0], batch, order[:2])
    assert_batch(reversed_chunks[1], batch, order[2:])
    zeros = decoder.decode(np.zeros(check.shape[0], dtype=bool))
    assert zeros.converged and zeros.iterations == 0
    assert_array_exact(zeros.marginals, prior)


def test_gil_release_and_same_instance_guard(historical_data):
    check, observable, prior, shots = historical_data
    decoder = MeroBPDecoder(check, observable, prior, prior_format="llr")
    row = np.unpackbits(shots["syndromes_packed"][1], bitorder="little", count=check.shape[0])
    key = int(shots["shot_ids"][1])

    def concurrent(first, second):
        start = threading.Barrier(2)

        def decode(instance):
            start.wait(timeout=5)
            return instance.decode(row, shot_id=key)

        with ThreadPoolExecutor(2) as pool:
            futures = [pool.submit(decode, instance) for instance in (first, second)]
        return futures

    shared = concurrent(decoder, decoder)
    successes = [future.result() for future in shared if future.exception() is None]
    failures = [future.exception() for future in shared if future.exception() is not None]
    assert len(successes) == len(failures) == 1
    assert type(failures[0]) is RuntimeError and "already decoding" in str(failures[0])
    assert successes[0].iterations == 860 and successes[0].converged

    second = MeroBPDecoder(check, observable, prior, prior_format="llr")
    parallel = [future.result() for future in concurrent(decoder, second)]
    assert [result.iterations for result in parallel] == [860, 860]
    np.testing.assert_array_equal(parallel[0].estimated_observables, parallel[1].estimated_observables)


def test_malformed_sparse_offsets_rejected_before_sort():
    from scipy.sparse import csr_matrix

    malformed = csr_matrix(np.array([[1, 0]], dtype=np.uint8))
    malformed.indptr[-1] = -1
    with pytest.raises(ValueError, match="offsets"):
        MeroBPDecoder(malformed, np.array([[1, 0]], dtype=np.uint8), [0.1, 0.2])
