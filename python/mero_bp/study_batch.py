"""Optional shot-parallel interface for a single study arm without a switch."""

from __future__ import annotations

import os

import numpy as np

from .study import StudyDecoder


def decode_study_batch(
    H, O, prior, layers, syndromes, ids, *, workers, order="fixed", cap=256, **options
):
    """Return predictions, sweeps, validity and costs, in input order.

    Build with MERO_STUDY_OPENMP=ON. Choose workers explicitly within the
    allocation. Never combine this driver with a multiprocessing pool.
    """
    try:
        from . import _study_parallel
    except ImportError as exc:
        raise RuntimeError("rebuild the study extension with MERO_STUDY_OPENMP=ON") from exc
    if type(workers) is not int or workers <= 0 or workers > len(syndromes):
        raise ValueError("workers must be between one and the number of shots")
    if not isinstance(syndromes, np.ndarray) or syndromes.dtype != np.uint8:
        raise TypeError("syndromes must be a C-contiguous uint8 matrix")
    if not isinstance(ids, np.ndarray) or ids.dtype != np.uint64:
        raise TypeError("ids must be a C-contiguous uint64 vector")

    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    if available is None or workers > available:
        raise ValueError("worker count exceeds available CPUs")
    decoders = [StudyDecoder(H, O, prior, **options) for _ in range(workers)]
    plans = [d.plan(layers, order) for d in decoders]
    return _study_parallel.study_batch([d._engine for d in decoders], plans, syndromes, ids, cap)
