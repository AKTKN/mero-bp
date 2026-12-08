"""Independent scalar checks for the BB144 integer Relay decoder."""

import math

import numpy as np
import pytest

import _quantized_relay as quant


ARMS = [(3, 1, 6), (3, 2, 6), (4, 1, 6), (4, 2, 6), (5, 1, 6),
        (5, 2, 6), (6, 1, 6), (6, 2, 6), (4, 1, 3), (5, 1, 3)]


def round_away(number):
    return int(math.copysign(math.floor(abs(number) + 0.5), number))


def clamp(value, limit):
    return max(-limit, min(value, limit))


def uniform_draws(count):
    """Reproduce the rand_core zero seed and ChaCha12 using scalar Python."""
    mask32 = (1 << 32) - 1
    mask64 = (1 << 64) - 1
    state = 0
    key = []
    for _ in range(8):
        state = (state * 6364136223846793005 + 11634580027462260723) & mask64
        word = (((state >> 18) ^ state) >> 27) & mask32
        r = state >> 59
        key.append(((word >> r) | (word << (32 - r))) & mask32)
    scale = 0.66 - (-0.24)
    while (1 - 2 ** -52) * scale - 0.24 >= 0.66:
        scale = math.nextafter(scale, 0)
    words = []
    diagonal = [(0, 5, 10, 15), (1, 6, 11, 12), (2, 7, 8, 13), (3, 4, 9, 14)]
    columns = [(i, i + 4, i + 8, i + 12) for i in range(4)]
    for counter in range((count + 7) // 8):
        seed = [0x61707865, 0x3320646E, 0x79622D32, 0x6B206574, *key, counter, 0, 0, 0]
        working = seed.copy()
        for _ in range(6):
            for a, b, c, d in [*columns, *diagonal]:
                for r, left, right, other, change in [
                    (16, a, b, a, d), (12, c, d, c, b),
                    (8, a, b, a, d), (7, c, d, c, b),
                ]:
                    working[left] = (working[left] + working[right]) & mask32
                    x = working[change] ^ working[other]
                    working[change] = ((x << r) | (x >> (32 - r))) & mask32
        words.extend((x + y) & mask32 for x, y in zip(seed, working, strict=True))
    return [
        ((words[2 * i] + (words[2 * i + 1] << 32)) >> 12) * (2 ** -52) * scale - 0.24
        for i in range(count)
    ]


def make_decoder(rows, prior, lengths):
    offsets = np.array([0, *np.cumsum([len(r) for r in rows])], dtype=np.int64)
    columns = np.array([variable for row in rows for variable in row], dtype=np.int64)
    return quant.Decoder(offsets, columns, np.asarray(prior, dtype=np.float64), *lengths)


def scalar_integer(rows, flags, original, scheme, lengths):
    bits, scale_factor, fraction = scheme
    level = 2**bits - 1
    scale = 2 ** math.ceil(math.log2(max(16, (8 / 7) * max(map(abs, original)))))
    delta = (scale * scale_factor) / 2**bits
    prior = [clamp(round_away(x / delta), level) for x in original]
    marginal = prior.copy()
    draws = iter(uniform_draws(len(prior) * lengths[2]))
    records = []
    for leg, leg_length in enumerate([lengths[0]] + [lengths[1]] * lengths[2]):
        gamma = [
            round_away((next(draws) if leg else 0.125) * 2**fraction) for _ in prior
        ]
        v = [[prior[i] for i in row] for row in rows]
        for _ in range(leg_length):
            c = []
            for messages, odd in zip(v, flags, strict=True):
                outgoing = []
                for edge in range(len(messages)):
                    other = messages[:edge] + messages[edge + 1:]
                    product = math.prod(-1 if item < 0 else 1 for item in other)
                    outgoing.append((-1 if odd else 1) * product *
                                    min(map(abs, other), default=level))
                c.append(outgoing)
            incoming = [0] * len(prior)
            for row, messages in zip(rows, c, strict=True):
                for i, update in zip(row, messages, strict=True):
                    incoming[i] += update
            bias = [
                round_away(g * (r - l) / 2**fraction)
                for g, r, l in zip(gamma, marginal, prior, strict=True)
            ]
            marginal = [l + q + b for l, q, b in zip(prior, incoming, bias, strict=True)]
            v = [
                [clamp(marginal[i] - c[a][e], level) for e, i in enumerate(row)]
                for a, row in enumerate(rows)
            ]
            convergence = all(
                sum(marginal[i] <= 0 for i in row) % 2 == flag
                for row, flag in zip(rows, flags, strict=True)
            )
            records.append({
                "marginal": marginal, "bias": bias, "gamma": gamma,
                "c2v": [item for row in c for item in row],
                "v2c": [item for row in v for item in row],
                "sweep": len(records) + 1, "leg": leg, "converged": convergence,
            })
    return records


@pytest.mark.parametrize("value,step,limit,expected", [
    (0, 2, 7, 0), (0.999, 2, 7, 0), (1, 2, 7, 1), (-1, 2, 7, -1),
    (5, 2, 7, 3), (-5, 2, 7, -3), (1e100, 2, 7, 7), (-1e100, 2, 7, -7),
])
def test_prior_quantization_ties_and_saturation(value, step, limit, expected):
    assert quant.quantize(value, step, limit) == expected


@pytest.mark.parametrize("fraction", [3, 6])
def test_signed_round_shift(fraction):
    for value in range(-1024, 1025):
        assert quant.round_shift(value, fraction) == round_away(value / 2**fraction)


@pytest.mark.parametrize("arm", range(len(ARMS)))
def test_against_independent_relay_oracle(arm):
    rows = [[0, 1, 2], [1, 3], [0, 2, 3], [3], []]
    prior = [0.9, 3.9, 5.5, 17.0]
    raw_syndrome = [1, 0, 1, 1, 0]
    syndrome = np.asarray(raw_syndrome, dtype=np.uint8)
    lengths = (4, 3, 3)
    decoder = make_decoder(rows, prior, lengths)
    expected = scalar_integer(rows, raw_syndrome, prior, ARMS[arm], lengths)
    actual = decoder.trace(syndrome, arm)
    assert actual == expected
    assert any(g < 0 for state in actual for g in state["gamma"])
    assert any(b < 0 for state in actual for b in state["bias"])
    fmt = decoder.format(arm)
    delta = fmt["delta"]
    assert fmt["a0"] == 32
    bits, scale_factor, fraction = ARMS[arm]
    assert fmt["nominal_scale"] == 32 * scale_factor
    assert fmt["gamma_fractional_bits"] == fraction
    assert fmt["edge_bits"] == bits + 1
    assert fmt["edge_storage_bits"] == 8
    assert fmt["marginal_storage_bits"] == 16
    assert fmt["arithmetic_bits"] == 32
    assert delta == fmt["nominal_scale"] / 2**bits
    assert all(abs(x) <= fmt["max_edge_level"] for state in actual
               for name in ["v2c", "c2v"] for x in state[name])
    assert all(abs(x) <= fmt["marginal_bound"] for state in actual for x in state["marginal"])
    assert sum(fmt["prior_level_counts"]) == len(prior)


def test_cycles_are_skipped_only_on_matching_complete_state():
    rows = [[0, 1], [0, 1]]
    prior = [3.2, 5.7]
    steps = (80, 60, 3)
    decoder = make_decoder(rows, prior, steps)
    syndrome = np.array([0, 1], dtype=np.uint8)  # contradictory checks
    skipped = []
    for arm in range(len(ARMS)):
        fast = decoder.decode(syndrome, arm)
        literal = decoder.decode(syndrome, arm, False, True)
        detail = decoder.decode(syndrome, arm, True)
        expected = scalar_integer(rows, list(syndrome), prior, ARMS[arm], steps)
        initial_hard = np.asarray([x <= 0 for x in expected[79]["marginal"]], dtype=np.uint8)
        assert fast[1:3] == literal[1:3] == detail[1:3] == (False, 260)
        np.testing.assert_equal(fast[0], initial_hard)
        np.testing.assert_equal(literal[0], initial_hard)
        np.testing.assert_equal(detail[0], initial_hard)
        assert 0 < fast[3]["executed_sweeps"] <= 260
        skipped.append(fast[3]["skipped_sweeps"])
        assert fast[3]["executed_sweeps"] + fast[3]["skipped_sweeps"] == 260
        assert literal[3]["executed_sweeps"] == detail[3]["executed_sweeps"] == 260
        assert detail[3]["accumulator_bound_violations"] == 0
        assert detail[3]["overflow_violations"] == 0
        assert sum(detail[3]["v2c_level_counts"]) == detail[3]["v2c_samples"] == 4 * 260
        assert sum(detail[3]["c2v_level_counts"]) == detail[3]["c2v_samples"] == 4 * 260
        assert sum(detail[3]["marginal_magnitude_counts"]) == detail[3]["marginal_samples"] == 2 * 260
        assert detail[3]["integer_multiplications"] == detail[3]["integer_shifts"] == 2 * 260
    assert any(skipped)
    fixed = make_decoder(rows, [0, 0], steps).decode(syndrome, 0)
    assert fixed[1:3] == (False, 260)
    assert fixed[3]["executed_sweeps"] == 4
    assert fixed[3]["skipped_sweeps"] == 256
    probe = make_decoder(rows, [0, 0], steps).probe(syndrome, 0, 85)
    assert len(probe) == 85
    assert probe[79]["leg"] == 0
    assert probe[80]["leg"] == 1
    assert any(item["cycle_period"] > 0 for item in probe)


def test_first_consistent_correction_and_zero_marginal_tie():
    decoder = make_decoder([[0, 1]], [0.25, 0.25], (3, 2, 1))
    outcome = decoder.decode(np.array([0], dtype=np.uint8), 0)
    np.testing.assert_equal(outcome[0], [1, 1])
    assert outcome[1:3] == (True, 1)


def test_overwide_marginal_proof_fails_before_decoding():
    with pytest.raises(ValueError, match="16-bit marginal"):
        make_decoder([[0]] * 512, [4], (1, 1, 0))


def test_higher_resolution_approaches_float_marginals():
    rows = [[0, 1], [1, 2], [2, 3]]
    prior = [2.2, 3.3, 4.7, 5.1]
    target = [1, 0, 1]
    syndrome = np.asarray(target, dtype=np.uint8)
    decoder = make_decoder(rows, prior, (2, 1, 0))
    marginal = prior.copy()
    v = [[prior[i] for i in row] for row in rows]
    value = []
    for _ in range(2):
        c = [[((-1)**flag) * (-1 if x < 0 else 1) * abs(x) for x in reversed(messages)]
             for messages, flag in zip(v, target, strict=True)]
        marginal = [l + 0.125 * (r - l) +
                    sum(c[a][j] for a, row in enumerate(rows) for j, var in enumerate(row) if var == i)
                    for i, (l, r) in enumerate(zip(prior, marginal, strict=True))]
        v = [[marginal[i] - messages[e] for e, i in enumerate(row)]
             for row, messages in zip(rows, c, strict=True)]
        value.append(marginal)
    errors = []
    for arm in (0, 6):
        delta = decoder.format(arm)["delta"]
        trajectory = np.asarray([step["marginal"] for step in decoder.trace(syndrome, arm)]) * delta
        errors.append(np.abs(trajectory - np.asarray(value)).mean())
    assert errors[1] < errors[0]
