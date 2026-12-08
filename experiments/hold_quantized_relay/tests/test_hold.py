"""Independent scalar Relay hold trajectories and binary64 reference controls."""

from functools import reduce
from math import copysign, floor, log
from operator import add

import numpy as np
import pytest
from relay_bp import RelayDecoderF64
from scipy.sparse import csr_matrix

from _hold_relay import Decoder


# Inconsistent first two checks exercise every forced leg.
GRAPH = np.asarray(
    [[1, 1, 1, 0, 0, 1, 0], [1, 1, 1, 0, 0, 1, 0],
     [0, 1, 0, 1, 1, 0, 0], [1, 0, 1, 1, 0, 0, 1],
     [0, 0, 1, 1, 1, 0, 1]],
    dtype=np.uint8,
)
TARGET = np.asarray((1, 0, 1, 0, 1), np.uint8)
PRIOR = np.asarray((1.0, 1.5, 2.5, 2.0, 1.75, 0.5, 0.75), np.float64)
# rand 0.8.5 / rand_chacha 0.3.1 / rand_core 0.6.4 generated these exact
# Uniform(-.24,.66) binary64 patterns using StdRng::seed_from_u64(0).
GAMMA_BITS = np.asarray(
    [
        [4601201675861727904, 4601888242268571214, 13820348932457121963,
         4598819114239401466, 13794687275961782048, 4601864356063432866,
         13809754711257045780],
        [4602216607735328896, 4601497157247867408, 4603868165549666366,
         4604090117778571231, 13816291462857540142, 13817527217278038582,
         4603834912379453337],
        [13819585126349392522, 4594324889008267930, 4595455826879026026,
         4603506007846907134, 13808672498303538336, 4598416595657547484,
         13815253009438409216],
    ],
    dtype=np.uint64,
)
INTERVALS = (1, 3, 6, 20, 0, 1)


def engine(priors=PRIOR, initial=24, continuation=21, legs=3):
    graph = csr_matrix(GRAPH)
    return Decoder(graph.indptr.astype(np.int64), graph.indices.astype(np.int64),
                   priors, initial, continuation, legs)


def math_reference(arm):
    """Check-edge exclusions and direct sums without native kernels."""
    coords = list(zip(*GRAPH.nonzero(), strict=True))
    marginals = list(PRIOR)
    for leg, length in enumerate((24, 21, 21, 21)):
        gamma = [0.125] * len(PRIOR) if leg == 0 else list(GAMMA_BITS[leg - 1].view(np.float64))
        if arm == 5:
            gamma = [copysign(floor(abs(g) * 64 + 0.5) / 64, g) for g in gamma]
        outgoing = [PRIOR[col] for _, col in coords]
        effective = list(PRIOR)
        for local in range(1, length + 1):
            incoming = []
            for e, (row, _) in enumerate(coords):
                others = [x for i, x in enumerate(outgoing) if coords[i][0] == row and i != e]
                negative = (int(TARGET[row]) + sum(copysign(1.0, x) < 0 for x in others)) % 2
                incoming.append(copysign(min(map(abs, others)), -1.0 if negative else 1.0))
            interval = INTERVALS[arm]
            refresh = local == 1 if interval == 0 else (local - 1) % interval == 0
            if refresh:
                effective = [l * (1.0 - g) + r * g
                             for l, g, r in zip(PRIOR, gamma, marginals, strict=True)]
            marginals = [reduce(add, (v for (_, c), v in zip(coords, incoming) if c == col),
                                effective[col]) for col in range(len(PRIOR))]
            outgoing = []
            for e, (_, col) in enumerate(coords):
                prefix = reduce(add, (v for i, v in enumerate(incoming[:e])
                                      if coords[i][1] == col), effective[col])
                suffix = reduce(add, (incoming[i] for i in range(len(coords) - 1, e, -1)
                                      if coords[i][1] == col), 0.0)
                outgoing.append(prefix + suffix)
            yield leg + 1, local, refresh, effective, marginals, incoming, outgoing, gamma


@pytest.mark.parametrize("arm", range(len(INTERVALS)))
def test_scalar_equations_consecutive_legs_and_hold(arm):
    d = engine()
    trace = d.test_trace(TARGET, arm, 87)
    for sweep, (actual, expected) in enumerate(zip(trace, math_reference(arm), strict=True), 1):
        leg, local, refresh, effective, marginal, incoming, outgoing, gamma = expected
        assert actual["iteration"] == sweep
        assert actual["leg"] == leg
        assert actual["iteration_in_leg"] == local
        assert actual["bias_refreshed"] == refresh
        assert not actual["converged"]
        np.testing.assert_array_equal(actual["gamma"], gamma)
        for name, payload in (
            ("effective_prior", effective), ("marginal", marginal), ("c2v", incoming), ("v2c", outgoing),
        ):
            np.testing.assert_array_equal(actual[name], payload)
        if refresh:
            previous = PRIOR if sweep == 1 else np.asarray(trace[sweep - 2]["marginal"])
            np.testing.assert_allclose(effective, PRIOR + np.asarray(gamma) * (previous - PRIOR),
                                       rtol=0, atol=1e-14)
        else:
            np.testing.assert_array_equal(actual["effective_prior"], trace[sweep - 2]["effective_prior"])
    if arm == 4:
        assert [t["iteration"] for t in trace if t["bias_refreshed"]] == [1, 25, 46, 67]


@pytest.mark.parametrize("arm", range(len(INTERVALS)))
def test_failure_candidate_and_diagnostic_counts(arm):
    d = engine()
    correction, valid, count, info = d.decode(TARGET, arm, True, True)
    trace = d.test_trace(TARGET, arm, 87)
    assert not valid and count == len(trace)
    assert info["convergence_leg"] == 0
    assert info["cpu_ns"] > 0
    np.testing.assert_array_equal(correction, np.asarray(trace[23]["marginal"]) <= 0)
    assert info["bias_updates"] == sum(t["bias_refreshed"] for t in trace)
    assert info["bias_values"] == count * len(PRIOR)
    assert info["bias_sign_comparisons"] == (count - 1) * len(PRIOR)
    assert info["marginal_sign_comparisons"] == count * len(PRIOR)
    for key in ("bias_sign_changes", "marginal_sign_changes", "sum_abs_bias", "sum_normalized_bias"):
        assert info[key] == reduce(add, (t[key] for t in trace))
    for key in ("max_abs_bias", "max_normalized_bias"):
        assert info[key] == max(t[key] for t in trace)
    aggregate = d.trajectory(TARGET, arm, 34)
    assert len(aggregate) == 34
    assert aggregate[-1]["iteration"] == 34
    assert "marginal" not in aggregate[-1]


def test_matches_actual_relay_k1_and_first_stop():
    probabilities = np.asarray((0.1, 0.12, 0.12, 0.15, 0.07, 0.18, 0.09))
    llr = np.asarray([log((1 - float(p)) / float(p)) for p in probabilities])
    native = RelayDecoderF64(
        csr_matrix(GRAPH), probabilities, pre_iter=3, set_max_iter=5, num_sets=3,
        gamma0=0.125, gamma_dist_interval=(-0.24, 0.66), stop_nconv=1, seed=0,
    )
    d = engine(priors=llr, initial=3, continuation=5, legs=3)
    flags = []
    for mask in range(1 << len(GRAPH)):
        syndrome = np.asarray([(mask >> i) & 1 for i in range(len(GRAPH))], np.uint8)
        original = native.decode_detailed(syndrome)
        result, valid, count, info = d.decode(syndrome, 0)
        flags.append(valid)
        assert (valid, count) == (original.success, original.iterations)
        assert info["bias_updates"] == count
        np.testing.assert_array_equal(result, original.decoding)
        trace = d.test_trace(syndrome, 0, count)
        assert not any(t["converged"] for t in trace[:-1])
        assert trace[-1]["converged"] == valid
        if valid:
            np.testing.assert_array_equal(np.asarray(trace[-1]["marginal"]).view(np.uint64),
                                          np.asarray(original.posterior_ratios).view(np.uint64))
    assert any(flags) and not all(flags)
