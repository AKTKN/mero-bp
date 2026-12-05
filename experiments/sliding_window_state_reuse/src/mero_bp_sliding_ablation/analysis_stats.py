"""Whole-stream estimands and bounded exact empirical paired bootstrap."""

from __future__ import annotations

import hashlib
import math

import numpy as np
from scipy.special import betainccinv, betaincinv
from scipy.stats import binomtest

CONFIDENCE = 0.95
BOOTSTRAP_SEED = 2026120605
BOOTSTRAP_REPLICATES = 1024


def exact_interval(events: int, shots: int, confidence: float = CONFIDENCE):
    """Two-sided Clopper–Pearson, including zero-count and all-count cases."""
    if not 0 <= events <= shots:
        raise ValueError("event count exceeds the supplied denominator")
    if not shots:
        return None, None
    tail = (1 - confidence) / 2
    low = 0.0 if events == 0 else float(betaincinv(events, shots - events + 1, tail))
    high = 1.0 if events == shots else float(betainccinv(events + 1, shots - events, tail))
    return low, high


def per_round(probability, repetitions):
    """Normalize block survival by the number of physical extraction repetitions."""
    if repetitions < 1:
        raise ValueError("the source requires at least one extraction repetition")
    if probability is None or probability == 1.0:
        return probability
    return -math.expm1(math.log1p(-probability) / repetitions)


def nearest_rank_p99(values):
    """Nearest-rank integer empirical quantile, including ties and capped values."""
    n = len(values)
    if not n:
        return None
    index = (99 * n + 99) // 100 - 1
    return int(np.partition(values, index)[index])


def histogram_p99(indices, counts):
    totals = np.zeros(int(indices.max(initial=0)) + 1, dtype=np.int64)
    np.add.at(totals, indices, counts)
    n = int(totals.sum())
    return int(np.searchsorted(totals.cumsum(), (99 * n + 99) // 100)) if n else None


def stable_rng(key):
    token = hashlib.sha256(f"{BOOTSTRAP_SEED}/{key}".encode()).digest()[:8]
    return np.random.default_rng(int.from_bytes(token, "little"))


def paired_binary(left, right, *, key, replicates=BOOTSTRAP_REPLICATES):
    """Resample paired categorical outcomes with the exact 2×2 multinomial law."""
    n = len(left)
    if len(right) != n or not n:
        raise ValueError("paired binary inputs must represent the same nonempty stream sample")
    counts = np.bincount(2 * left.astype(np.int8) + right, minlength=4)
    neither, right_only, left_only, both = map(int, counts)
    draws = stable_rng(key).multinomial(n, counts / n, size=replicates)
    low, high = np.quantile((draws[:, 2] - draws[:, 1]) / n, [0.025, 0.975])
    # The exact conservative interval stays nondegenerate when both discordant counts are zero.
    a_low, a_high = exact_interval(left_only, n, 0.975)
    b_low, b_high = exact_interval(right_only, n, 0.975)
    return {
        "left_only": left_only,
        "right_only": right_only,
        "both": both,
        "neither": neither,
        "estimate_left": (left_only + both) / n,
        "estimate_right": (right_only + both) / n,
        "difference": (left_only - right_only) / n,
        "difference_ci_low": float(low),
        "difference_ci_high": float(high),
        "exact_conservative_ci_low": a_low - b_high,
        "exact_conservative_ci_high": a_high - b_low,
        "mcnemar_exact_p": (
            float(binomtest(left_only, right_only + left_only).pvalue)
            if right_only + left_only
            else 1.0
        ),
    }


def paired_stream_means(left, right, *, key, replicates=BOOTSTRAP_REPLICATES):
    """Use the same resampled physical IDs for both arms and every work column.

    The temporary index batch is limited to one million indices to bound peak RAM.
    A ratio is the quotient of the mean work across the full resampled streams.
    """
    if left.shape != right.shape or left.ndim != 2 or len(left) == 0:
        raise ValueError("work matrices must share a nonempty ordered physical-ID axis")
    n, metrics = left.shape
    draws_left = np.empty((replicates, metrics), dtype=np.float64)
    draws_right = np.empty_like(draws_left)
    step = max(1, min(64, 1_000_000 // n))
    rng = stable_rng(key)
    identical = [np.array_equal(left[:, k], right[:, k]) for k in range(metrics)]
    for start in range(0, replicates, step):
        end = min(replicates, start + step)
        indices = rng.integers(0, n, size=(end - start, n), dtype=np.int32)
        # Read one metric per gather to keep storage linear in the bounded index batch.
        for metric in range(metrics):
            a = left[:, metric]
            b = right[:, metric]
            draws_left[start:end, metric] = a[indices].mean(axis=1)
            draws_right[start:end, metric] = (
                draws_left[start:end, metric] if identical[metric] else b[indices].mean(axis=1)
            )
    means_a, means_b = left.mean(axis=0), right.mean(axis=0)
    results = []
    for metric, (a, b) in enumerate(zip(means_a, means_b, strict=True)):
        low, high = np.quantile(draws_left[:, metric] - draws_right[:, metric], [0.025, 0.975])
        ratio = ratio_low = ratio_high = None
        if b > 0 and np.all(draws_right[:, metric] > 0):
            ratio = float(a / b)
            ratio_low, ratio_high = map(
                float, np.quantile(draws_left[:, metric] / draws_right[:, metric], [0.025, 0.975])
            )
        results.append(
            {
                "estimate_left": float(a),
                "estimate_right": float(b),
                "difference": float(a - b),
                "difference_ci_low": float(low),
                "difference_ci_high": float(high),
                "ratio_left_over_right": ratio,
                "ratio_ci_low": ratio_low,
                "ratio_ci_high": ratio_high,
            }
        )
    return results
