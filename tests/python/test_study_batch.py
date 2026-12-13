import os

import numpy as np
import pytest
from mero_bp.study import StudyDecoder
from mero_bp.study_batch import decode_study_batch


def test_optional_parallel_batch():
    H = np.array([[1, 1, 0], [0, 1, 1]], np.uint8)
    O = np.eye(3, dtype=np.uint8)
    prior = np.array([0.01, 0.03, 0.01])
    layers = [[0], [1]]
    s = np.array([[0, 0], [1, 0], [0, 1], [1, 1]] * 3, np.uint8)
    ids = np.arange(len(s), dtype=np.uint64)
    args = H, O, prior, layers, s, ids
    opts = {"memory": "pulse", "order": "random", "cap": 128, "tilt": 1}
    with pytest.raises((ValueError, RuntimeError)):
        decode_study_batch(*args, workers=0, **opts)
    try:
        from mero_bp import _study_parallel
    except ImportError:
        with pytest.raises(RuntimeError, match="MERO_STUDY_OPENMP"):
            decode_study_batch(*args, workers=1, **opts)
        return
    assert hasattr(_study_parallel, "study_batch")
    workers = min(2, len(os.sched_getaffinity(0))) if hasattr(os, "sched_getaffinity") else 1
    y, it, valid, cost = decode_study_batch(*args, workers=workers, **opts)
    d = StudyDecoder(H, O, prior, memory="pulse", tilt=1)
    plan = d.plan(layers, "random")
    for i, row in enumerate(s):
        d.reset(row, i)
        r = d.run(plan, 128)
        np.testing.assert_array_equal(y[i], d.candidate()[0])
        assert (it[i], valid[i], cost[i]) == (r.iterations, r.valid, r.cost)
    s[3, 0] = 3
    with pytest.raises(ValueError):
        decode_study_batch(*args, workers=workers, **opts)
