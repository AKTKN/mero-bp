"""Independent checks on the study's physical inputs and replay archives."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix


@pytest.fixture
def models(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from benchmarks.serial_layered_study import models

    return models


def test_truth_checks_both_syndrome_and_logical_bits(models):
    model = models.Model(
        csr_matrix([[1, 1, 0]], dtype=np.uint8),
        csr_matrix([[0, 1, 1]], dtype=np.uint8),
        np.array([0.05, 0.15, 0.3]),
        np.array([0]),
        {},
    )
    truth = np.array([[1, 1, 0], [1, 0, 0]], dtype=np.uint8)
    s, o = np.array([[0], [1]], dtype=np.uint8), np.array([[1], [0]], dtype=np.uint8)
    models.verify_truth(model, s, o, truth)
    for det, obs in ((s ^ 1, o), (s, o ^ 1)):
        with pytest.raises(ValueError, match="sparse parity"):
            models.verify_truth(model, det, obs, truth)


@pytest.mark.integration
def test_native_replay_and_split_isolation_on_tiny_dem(models, tmp_path):
    stim = pytest.importorskip("stim")
    pytest.importorskip("qec_decoder_sim.benchmark.sampling")
    from qec_decoder_sim.benchmark.models import SamplingIdentity
    from qec_decoder_sim.benchmark.sampling import DemSampler

    # Include a detectorless mechanism, non-byte-aligned widths and a parity cancellation.
    raw = "error(0.125) D0 D8\nerror(0.25) D0 L0\nerror(0.375) L1"
    dem = stim.DetectorErrorModel(raw)
    h = np.zeros((9, 3), dtype=np.uint8)
    h[0, :2] = 1
    h[8, 0] = 1
    o = np.array([[0, 1, 0], [0, 0, 1]], dtype=np.uint8)
    meta = {"raw_dem_sha256": sha256(raw.encode()).hexdigest(), "stim_version": stim.__version__}
    fresh = models.Model(
        csr_matrix(h),
        csr_matrix(o),
        np.array([0.125, 0.25, 0.375]),
        np.arange(9, dtype=np.int32),
        meta,
        _dem=dem,
    )
    meta["model_hash"] = models._fingerprint(fresh.arrays())
    archives = []
    for split, root in (("dev", 2026121301), ("test", 2026121302)):
        path = tmp_path / f"{split}.npz"
        fresh.save(path, split=split, shots=512)
        replay = models.load_model(path)
        archives.append(replay)
        identity = SamplingIdentity(meta["raw_dem_sha256"], root, stim.__version__)
        native = DemSampler(raw, identity, shots=512)
        assert native.sample_set_id == replay.meta["sample_set_id"]
        assert replay.meta["truth_rows_verified"] == 512
        assert replay.meta["truth_mismatches"] == 0
        for b in (1, 0, 1):
            s, obs, truth = models.sample_block(replay, split, b)
            assert all(x.dtype == np.uint8 and x.flags.c_contiguous for x in (s, obs, truth))
            np.testing.assert_array_equal(
                np.packbits(s, axis=1, bitorder="little"), native.block(b).packed_detectors
            )
            np.testing.assert_array_equal(obs, native.block(b).actual_obs_value)
            np.testing.assert_array_equal(s[:, 0], truth[:, 0] ^ truth[:, 1])
            np.testing.assert_array_equal(s[:, 8], truth[:, 0])
            np.testing.assert_array_equal(obs, truth[:, 1:])
            assert not s[:, 1:8].any()
        for bad in (-1, 2):
            with pytest.raises(ValueError):
                models.sample_block(replay, split, bad)

    dev, test = archives
    assert dev.meta["sample_set_id"] != test.meta["sample_set_id"]
    assert dev.meta["data_sha256"] != test.meta["data_sha256"]
    with pytest.raises(ValueError, match="Split"):
        models.sample_block(dev, "test", 0)
    with np.load(tmp_path / "dev.npz", allow_pickle=False) as f:
        data = dict(f)
    data["prior"][0] = 0.3
    np.savez(tmp_path / "wrong.npz", **data)
    with pytest.raises(ValueError, match="integrity"):
        models.load_model(tmp_path / "wrong.npz")


@pytest.mark.integration
@pytest.mark.parametrize(
    ("code", "p", "basis", "m", "n", "k", "rounds"),
    [
        ("bb72", 0.004, "X", 252, 2232, 12, 6),
        ("gb102", 0.003, "X", 510, 6528, 22, 9),
        ("bb144", 0.004, "X", 936, 8784, 12, 12),
        ("bb144", 0.004, "Z", 936, 8784, 12, 12),
    ],
)
def test_physical_model_and_epochs(models, code, p, basis, m, n, k, rounds):
    pytest.importorskip("stim")
    pytest.importorskip("qec_decoder_sim.benchmark.dem")
    try:
        model = models.build_model(code, p, basis)
    except FileNotFoundError as err:
        if "QEC_PAPER_PORTABLE_ROOT" not in str(err):
            raise
        pytest.skip("Author artifacts require the optional offline catalog")
    assert model.H.shape == (m, n)
    assert model.O.shape == (k, n)
    assert model.prior.shape == (n,)
    assert np.all((model.prior > 0) & (model.prior < 0.5))
    np.testing.assert_array_equal(model.times, np.repeat(np.arange(rounds + 1), m // (rounds + 1)))
    if code == "gb102":
        assert model.meta["source_p"] == 0.002
        assert model.meta["noise"] == "uniform-at-existing-GB-locations"
    if code == "bb144":
        assert model.meta["raw_dem_sha256"] == model.meta["audited_dem_sha256"]
        if basis == "X":
            # Same incidence under relabeling, despite different author priors and logical bases.
            with np.load(models.ROOT / "tests/fixtures/bb144_graph.npz") as ref:
                fixture = csr_matrix(
                    (
                        np.ones(len(ref["check_indices"]), dtype=np.int32),
                        ref["check_indices"],
                        ref["check_indptr"],
                    ),
                    shape=(m, n),
                )
            physical = np.arange(m).reshape(13, 6, 12).transpose(0, 2, 1).ravel()
            reordered = model.H[physical].astype(np.int32)
            assert (reordered @ reordered.T != fixture @ fixture.T).nnz == 0
            assert sorted(tuple(row.indices) for row in reordered.T.tocsr()) == sorted(
                tuple(row.indices) for row in fixture.T.tocsr()
            )
