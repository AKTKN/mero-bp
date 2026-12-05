"""Independent parity and causal access tests for the temporal graph layer."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from mero_bp_sliding_ablation.circuit_profile import prepare_profile
from mero_bp_sliding_ablation.temporal_model import CommitOracle, TemporalModel, plan_windows


def chain(blocks=4, *, extra=0):
    H = np.zeros((blocks, blocks + 1 + extra), dtype=np.uint8)
    rows = np.arange(blocks)
    H[rows, rows] = 1
    H[rows, rows + 1] = 1
    O = np.zeros((1, H.shape[1]), dtype=np.uint8)
    O[0, [1, blocks]] = 1
    if extra:
        O[0, -1] = 1
    return TemporalModel.build(H, O, np.full(H.shape[1], 0.1), rows, rows * 12 + 5)


@pytest.mark.parametrize(
    "candidate,first_residual,expected_invalid",
    [
        ([0, 1, 0, 1, 0], [0, 0, 1, 1], False),
        ([0, 0, 1, 0, 1], [1, 1, 1, 1], True),
    ],
)
def test_hand_commit_and_sticky_invalid(candidate, first_residual, expected_invalid):
    model = chain()
    syndrome = np.ones(4, dtype=np.uint8)
    candidate = np.array(candidate, dtype=np.uint8)
    windows = plan_windows(model, 3, 1)
    assert model.owners.tolist() == [0, 0, 1, 2, 3]
    assert [w.committed_blocks for w in windows] == [1, 3]
    assert windows[0].commit_variable_ids.tolist() == [0, 1]
    decoder = CommitOracle(model, windows)
    head, tail = windows
    assert decoder.observe(syndrome[head.check_ids]).tolist() == [1, 1, 1]
    decoder.commit(candidate[head.variable_ids])
    np.testing.assert_array_equal(syndrome ^ decoder.pending, first_residual)
    assert decoder.observables.tolist() == [int(not expected_invalid)]
    decoder.observe(syndrome[tail.check_ids])
    assert not decoder.commit(candidate[tail.variable_ids]).any()
    correction, observed, invalid = decoder.finish()
    np.testing.assert_array_equal(correction, candidate)
    assert decoder.invalid_check_count == int(expected_invalid)
    assert observed.tolist() == [1]
    assert invalid is expected_invalid


@pytest.mark.parametrize("n,W,F,blocks", [(7, 3, 1, [1, 1, 1, 1, 3]),
                                         (7, 4, 1, [1, 1, 1, 4]),
                                         (7, 3, 2, [2, 2, 3]),
                                         (6, 3, 2, [2, 2, 2]),
                                         (6, 5, 4, [4, 2]),
                                         (7, 9, 1, [7]), (3, 3, 3, [3])])
def test_terminal_commit_uses_actual_detector_blocks(n, W, F, blocks):
    model = chain(n)
    windows = plan_windows(model, W, F)
    assert [w.committed_blocks for w in windows] == blocks
    assert windows[-1].terminal
    assert windows[-1].stop == n
    assert not any(w.terminal for w in windows[:-1])
    assert sorted(np.concatenate([w.commit_variable_ids for w in windows])) == list(range(n + 1))
    for w in windows:
        for full_detector_id, variable in w.edge_ids(model):
            detector = np.flatnonzero(model.detector_map == full_detector_id).item()
            assert model.H[detector, variable] == 1
            assert w.start <= model.blocks[detector] < w.stop


@pytest.mark.parametrize("W,F", [(1, 1), (3, 3), (3, 0), (3, 4)])
def test_invalid_stride_or_causal_buffer_rejected(W, F):
    with pytest.raises(ValueError):
        plan_windows(chain(), W, F)


def test_future_values_and_observable_only_mechanism():
    model = chain(extra=1)
    windows = plan_windows(model, 3, 1)
    assert model.empty_columns.tolist() == [5]
    assert all(5 not in w.variable_ids for w in windows)
    a, b = CommitOracle(model, windows), CommitOracle(model, windows)
    head, tail = windows
    values = np.array([1, 1, 1, 0], dtype=np.uint8)
    changed = values.copy()
    changed[-1] ^= 1
    np.testing.assert_array_equal(a.observe(values[head.check_ids]), b.observe(changed[head.check_ids]))
    e = np.array([0, 1, 0, 1, 0, 0])
    np.testing.assert_array_equal(a.commit(e[head.variable_ids]), b.commit(e[head.variable_ids]))
    np.testing.assert_array_equal(a.pending, b.pending)
    assert a.seen[-1] == b.seen[-1] == -1
    a.observe(values[tail.check_ids])
    a.commit(e[tail.variable_ids])
    correction, prediction, invalid = a.finish()
    assert correction[-1] == 0
    assert invalid
    actual = prediction ^ model.O[:, 5].toarray().ravel()
    assert (actual != prediction).any()  # Observable-only sampled truth survives evaluation.

    probabilities = model.priors.copy()
    probabilities[-1] = 0.8
    variant = TemporalModel.build(model.H, model.O, probabilities, model.blocks)
    decoder = CommitOracle(variant, plan_windows(variant, 3, 1))
    assert decoder.correction[-1] == 1 and decoder.observables.tolist() == [1]


@pytest.mark.parametrize("seed", range(15))
def test_random_shuffled_ids_match_direct_gf2(seed):
    rng = np.random.default_rng(seed)
    blocks, rows_per_block, columns = 7, 3, 50
    row_order = rng.permutation(blocks * rows_per_block)
    row_blocks = np.repeat(np.arange(blocks), rows_per_block)[row_order]
    H = np.zeros((len(row_blocks), columns), dtype=np.uint8)
    O = rng.integers(0, 2, size=(3, columns), dtype=np.uint8)
    for i in range(columns - 1):
        start = rng.integers(blocks)
        can_touch = np.flatnonzero((row_blocks >= start) & (row_blocks <= start + 1))
        H[rng.choice(can_touch, size=2, replace=False), i] = 1
    probabilities = rng.uniform(0.001, 0.2, columns)
    model = TemporalModel.build(H, O, probabilities, row_blocks, row_order + 101)
    windows = plan_windows(model, 3, 2)
    original_bits = rng.integers(0, 2, columns, dtype=np.uint8)
    original_bits[-1] = 0
    syndrome = rng.integers(0, 2, len(row_blocks), dtype=np.uint8)
    direct = (H @ original_bits) & 1
    decoder = CommitOracle(model, windows)
    for w in windows:
        before = (H @ decoder.correction) & 1
        np.testing.assert_array_equal(decoder.observe(syndrome[w.check_ids]),
                                      (before ^ syndrome)[w.check_ids])
        retired = decoder.commit(original_bits[w.variable_ids])
        np.testing.assert_array_equal(retired, (direct ^ syndrome)[w.retiring_check_ids])
        np.testing.assert_array_equal(model.priors.view(np.uint64), probabilities.view(np.uint64))
    correction, prediction, invalid = decoder.finish()
    np.testing.assert_array_equal(correction, original_bits)
    np.testing.assert_array_equal(prediction, (O @ original_bits) & 1)
    assert invalid == bool(np.any(direct ^ syndrome))


def test_bb144_reuses_full_pinned_sampler_and_semantic_view():
    profile = prepare_profile(12, 0.003, 48)
    assert profile.H.shape == (3528, 34704) and profile.O.shape == (12, 34704)
    assert profile.num_detectors == 6912 and profile.num_observables == 12
    assert profile.model.max_span == 2 and profile.model.block_count == 49
    assert profile.detector_metadata[0].boundary == "initial"
    assert profile.detector_metadata[-1].boundary == "final"
    assert all(info.round == b for b, info in zip(profile.blocks, profile.detector_metadata, strict=True))
    assert profile.model.priors.flags.writeable is False
    plan = plan_windows(profile.model, 6, 1)
    assert [w.committed_blocks for w in plan] == [1] * 43 + [6]
    sampler = profile.make_sampler(2026120602, 512)
    b1 = sampler.block(1)
    b0 = sampler.block(0)
    replay = profile.make_sampler(2026120602, 512)
    for first, stop in [(491, 512), (250, 271)]:
        draws = [
            profile.project_packed(block.packed_detectors[span])
            for block, span in replay.spans(first, stop)
        ]
        expected = profile.project_packed(
            np.concatenate([b0.packed_detectors, b1.packed_detectors])[first:stop],
        )
        np.testing.assert_array_equal(np.concatenate(draws), expected)


def test_saved_reference_fixture_is_checked_and_small():
    root = Path(__file__).resolve().parents[1] / "fixtures/reference"
    receipt = json.loads((root / "reference_bb72_fixture_manifest.json").read_text())
    for file, expected in receipt["files"].items():
        assert sha256((root / file).read_bytes()).hexdigest() == expected
    with np.load(root / "reference_bb72_pairs.npz") as data:
        np.testing.assert_array_equal(data["shot_ids"], np.arange(1024))
        assert data["detectors"].shape == (1024, 32)
        assert data["observables"].shape == (1024, 2)
    with np.load(root / "reference_bb72_model.npz") as data:
        assert data["H_shape"].tolist() == [252, 2232]
        assert data["O_shape"].tolist() == [12, 2232]
        assert sorted(data["source_column_ids"]) == list(range(2232))
