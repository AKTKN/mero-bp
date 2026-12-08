import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
from campaign import arms, limits, plan  # noqa: E402
from run_benchmark import Worker, atomic_write, checkpoint_valid  # noqa: E402


def test_versioned_plan():
    assert len(list(plan("smoke"))) == 19
    assert len(list(plan("pilot"))) == len(list(plan("primary"))) == 95
    assert sum(row[1] == "INT4-IBM" for row in plan("primary")) == 5
    assert len(list(plan("smoke", family="B"))) == 7
    assert limits("extended", 10000000) == (1000000, 10000000)
    assert limits("extended", 100000000) == (10000000, 100000000)
    with pytest.raises(ValueError, match="Select a physical rate"):
        list(plan("extended", total=10000000))
    updated = arms({"magnitude_bits": 2, "llr_scale": 0.4})
    assert updated["INT2-S0.4-DYADIC-G2"]["memory_scale"] == 4
    assert updated["INT2-S0.4-G1"]["beta_alphabet"] == [7]
    assert updated["INT4-IBM"]["llr_scale"] == 2


def test_evaluator_keeps_logical_truth_outside_decoder():
    data = Worker.__new__(Worker)
    data.h = csr_matrix([[1, 1, 0]], dtype=np.uint8)
    data.o = csr_matrix([[0, 1, 1]], dtype=np.uint8)
    syndromes = np.asarray([[1], [1], [0]], dtype=np.uint8)
    truth = np.asarray([[0], [0], [1]], dtype=np.uint8)
    decoded = np.asarray([[1, 0, 0], [0, 1, 0], [1, 0, 1]], dtype=np.uint8)
    values = data.evaluate(syndromes, truth, (decoded, [3, 100, 18080], [1, 2, 301], [0, 0, 1]))
    assert values["outcome"].tolist() == [0, 1, 2]
    assert values["logical_xor"].tolist() == [0, 1, 0]
    assert values["leg"].tolist() == [1, 2, 0]
    with pytest.raises(ValueError, match="disagrees"):
        data.evaluate(syndromes, truth, (decoded, [3, 100, 18080], [1, 2, 301], [0, 0, 0]))


def test_checkpoint_coverage_and_failed_publication(tmp_path):
    result = tmp_path / "chunk-000000000000.npz"
    data = {"shot_id": np.arange(8, dtype=np.uint64)}
    for name in ("iterations", "leg", "unsatisfied", "outcome", "logical_xor"):
        data[name] = np.zeros(8, dtype=np.uint16)
    atomic_write(result, lambda stream: np.savez_compressed(stream, **data))
    checkpoint_valid(result, 0, 8)

    def interrupted(stream):
        stream.write(b"partial")
        raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError):
        atomic_write(result, interrupted)
    checkpoint_valid(result, 0, 8)
    with pytest.raises(ValueError, match="coverage"):
        checkpoint_valid(result, 1, 9)
    assert list(tmp_path.iterdir()) == [result]
