import itertools
import json
import math

import numpy as np
import pytest

from _selective_memory import Decoder


ARMS = tuple(itertools.product(("dense", "prone", "comp"), (False, True)))
FULL_ROWS = ((0, 1, 2), (0, 2, 3), (1, 3, 4), (2, 4), ())
FULL_PRIOR = (1.1, 1.2, 1.6, 2.1, 2.4)
FULL_SYNDROME = (1, 0, 1, 0, 1)
U64_MASK = (1 << 64) - 1


def decoder(rows, prior, selection, bounded, iterations):
    pointers = np.cumsum([0, *map(len, rows)], dtype=np.int64)
    columns = np.array([i for row in rows for i in row], dtype=np.int64)
    return Decoder(pointers, columns, np.array(prior, dtype=np.float64),
                   selection, bounded, iterations)


def keyed_random_field(seed, variable, leg):
    def mix(value):
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & U64_MASK
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & U64_MASK
        return value ^ (value >> 31)

    seed_key = mix(seed ^ 0x53454C4D454D4250)
    domain = mix(seed_key ^ 0x5054524F554E4431)
    draw = (mix(mix(domain ^ variable) ^ leg) >> 11) * 2**-53
    return -0.24 + (0.66 - (-0.24)) * draw


def ordered_sum(values):
    total = 0.0
    for value in values:
        total += value
    return total


def oracle(rows, prior, syndrome, seed, selection, bounded, iterations):
    """Plain exclusion-loop, full-history reference on tiny graphs."""
    columns = [i for row in rows for i in row]
    incident = [[edge for edge, j in enumerate(columns) if i == j] for i in range(len(prior))]
    grouped = []
    start = 0
    for row in rows:
        grouped.append(list(range(start, start + len(row))))
        start += len(row)
    v2c = [prior[i] for i in columns]
    marginal = list(prior)
    gamma = [0.0] * len(prior)
    mask = [False] * len(prior)
    base_history = []
    comp_history = []
    trace = []
    for t in range(1, iterations + 1):
        if t > 60 and (t - 61) % 20 == 0:
            if selection == "dense":
                selected = set(range(len(prior)))
            elif selection == "prone":
                selected = {
                    i for i, value in enumerate(prior)
                    if ordered_sum(x[i] for x in base_history[-6:]) / 6 < 0.5 * value
                }
            else:
                selected = set()
                for row in zip(*comp_history[-6:]):
                    events = [event for event in row if event is not None]
                    if len(events) >= 2:
                        for event in events:
                            selected.update(event)
            mask = [i in selected for i in range(len(prior))]
            leg = (t - 61) // 20 + 1
            gamma = [keyed_random_field(seed, i, leg) if keep else 0.0
                     for i, keep in enumerate(mask)]

        # Each outgoing edge independently excludes itself from the check.
        c2v = [0.0] * len(columns)
        for row, bit in zip(grouped, syndrome):
            for destination in row:
                others = [v2c[edge] for edge in row if edge != destination]
                magnitude = min(map(abs, others), default=128.0)
                parity = (sum(math.copysign(1.0, item) < 0 for item in others) + bit) % 2
                c2v[destination] = math.copysign(magnitude, -1.0 if parity else 1.0)

        base = [prior[i] + ordered_sum(c2v[e] for e in neighbors)
                for i, neighbors in enumerate(incident)]
        base_history.append(base)
        raw = [gamma[i] * (marginal[i] - prior[i]) if gamma[i] else 0.0
               for i in range(len(prior))]
        applied = [min(max(b, -value), value) if bounded else b
                   for b, value in zip(raw, prior)]
        marginal = [b + bias for b, bias in zip(base, applied)]
        v2c = [marginal[i] - message for i, message in zip(columns, c2v)]
        hard = [value < 0 for value in marginal]
        trace.append({"iteration": t, "R": marginal, "v2c": v2c, "c2v": c2v,
                      "gamma": gamma, "active": mask})
        valid = all(sum(hard[i] for i in row) % 2 == bit for row, bit in zip(rows, syndrome))
        if valid:
            break

        events = []
        for row, bit in zip(grouped, syndrome):
            event = None
            if len(row) >= 2 and (sum(v2c[e] < 0 for e in row) + bit) % 2:
                first, second, *_ = sorted(row, key=lambda e: (abs(v2c[e]), columns[e]))
                lo, hi = abs(v2c[first]), abs(v2c[second])
                if (hi - lo) / (hi + 1e-12) <= 0.2:
                    event = (columns[first], columns[second])
            events.append(event)
        comp_history.append(events)
    return hard, valid, t, trace


@pytest.mark.parametrize(("selection", "bounded"), ARMS)
def test_native_matches_independent_updates_across_three_boundaries(selection, bounded):
    seed = 19
    limit = 104
    shot = np.array(FULL_SYNDROME, dtype=np.uint8)
    native = decoder(FULL_ROWS, FULL_PRIOR, selection, bounded, limit)
    actual, valid, iterations, diagnostics = native.decode(
        shot, seed, diagnostics=True, trace_iterations=list(range(1, limit + 1))
    )
    expected, expected_valid, expected_iterations, trace = oracle(
        FULL_ROWS, FULL_PRIOR, FULL_SYNDROME, seed, selection, bounded, limit
    )
    assert actual.tolist() == expected
    assert (valid, iterations) == (expected_valid, expected_iterations)
    assert diagnostics.pop("trace") == trace
    assert diagnostics["legs"] == 3
    assert diagnostics["active_updates"] == sum(sum(state["active"]) for state in trace)
    assert sum(diagnostics["raw_bias_ratio_hist"]) == diagnostics["active_updates"]
    assert sum(diagnostics["applied_bias_ratio_hist"]) == diagnostics["active_updates"]
    assert sum(diagnostics["active_size_hist"]) == diagnostics["legs"]
    assert sum(diagnostics["gap_hist"]) == diagnostics["gap_observations"]
    assert sum(diagnostics["large_bias_run_hist"]) == diagnostics["large_bias_runs"]
    assert diagnostics["negative_effective_prior"] == 0 or not bounded
    assert native.workspace_bytes > native.selection_bytes
    json.dumps(diagnostics, allow_nan=False)

    again, valid_again, iterations_again, _ = native.decode(shot, seed)
    np.testing.assert_array_equal(again, actual)
    assert (valid_again, iterations_again) == (valid, iterations)
    _, _, _, timed = native.decode(shot, seed, timing=True)
    assert timed["cpu_ns"] >= timed["selection_cpu_ns"] > 0
    assert timed["cpu_ns"] >= timed["variable_update_cpu_ns"] > 0


def test_shared_warmup_and_random_field_for_every_matched_active_variable():
    shot = np.array(FULL_SYNDROME, dtype=np.uint8)
    trace_iterations = [*range(1, 61), 61, 62, 80, 81, 82, 100, 101]
    tape = []
    for selection, bounded in ARMS:
        native = decoder(FULL_ROWS, FULL_PRIOR, selection, bounded, 101)
        _, _, _, diagnostics = native.decode(shot, 19, trace_iterations=trace_iterations)
        tape.append(diagnostics["trace"])
    for arm in tape:
        assert arm[:60] == tape[0][:60]
        for probe, dense in zip(arm[60:], tape[0][60:]):
            assert all(a == d if active else a == 0.0
                       for a, d, active in zip(probe["gamma"], dense["gamma"], probe["active"]))
        assert arm[60]["gamma"] == arm[61]["gamma"] == arm[62]["gamma"]
        assert arm[63]["gamma"] == arm[64]["gamma"] == arm[65]["gamma"]


def test_competitive_ties_cavity_parity_and_empty_mask():
    rows = ((0, 1, 2), ())
    shot = np.array([1, 1], dtype=np.uint8)
    tie = decoder(rows, (1.0, 1.0, 1.0), "comp", False, 61)
    _, valid, iterations, diagnostics = tie.decode(
        shot, 19, diagnostics=True, trace_iterations=[60, 61]
    )
    assert not valid and iterations == 61
    assert diagnostics["trace"][0]["R"] == [0.0, 0.0, 0.0]
    assert diagnostics["trace"][0]["v2c"] == [1.0, 1.0, 1.0]
    assert diagnostics["trace"][1]["active"] == [True, True, False]
    assert diagnostics["competitive_checks"] == 1
    assert diagnostics["gap_observations"] == 6

    wide = decoder(rows, (1.0, 2.0, 5.0), "comp", True, 81)
    _, _, _, diagnostics = wide.decode(shot, 19, diagnostics=True, trace_iterations=[61, 81])
    assert diagnostics["competitive_checks"] == 0
    assert diagnostics["empty_legs"] == 2
    assert all(state["gamma"] == [0.0, 0.0, 0.0] for state in diagnostics["trace"])


def test_bias_can_be_positive_or_negative_and_is_clipped_directly():
    rows = ((0,), ())
    shot = np.array([1, 1], dtype=np.uint8)
    for gamma_sign in (-1, 1):
        seed = next(seed for seed in range(100) if gamma_sign * keyed_random_field(seed, 0, 1) > .1)
        for bounded in (False, True):
            current = decoder(rows, (1.0,), "dense", bounded, 61)
            _, _, _, result = current.decode(shot, seed, diagnostics=True, trace_iterations=[60, 61])
            previous, now = result["trace"]
            raw = now["gamma"][0] * (previous["R"][0] - 1.0)
            assert abs(raw) > 1.0
            assert math.copysign(1.0, raw) == -gamma_sign
            applied = math.copysign(1.0, raw) if bounded else raw
            assert now["R"] == [-127.0 + applied]
            assert now["v2c"] == [now["R"][0] + 128.0]
            assert result["cap_hits"] == int(bounded)


def test_first_parity_consistent_solution_uses_strict_negative_hard_decision():
    rows = ((0, 1, 2),)
    native = decoder(rows, (1.0, 2.0, 5.0), "comp", True, 18080)
    actual, valid, iterations, diagnostics = native.decode(
        np.array([1], dtype=np.uint8), 123, diagnostics=True, trace_iterations=[1, 2]
    )
    assert valid and iterations == 1
    assert actual.tolist() == [1, 0, 0]
    assert diagnostics["trace"][0]["R"] == [-1.0, 1.0, 4.0]
    assert len(diagnostics["trace"]) == 1
    assert diagnostics["legs"] == 0


def test_full_schedule_runs_901_legs():
    native = decoder(((0,), ()), (1.0,), "dense", True, 18080)
    _, valid, iterations, diagnostics = native.decode(
        np.array([1, 1], dtype=np.uint8), 1, diagnostics=True
    )
    assert not valid and iterations == 18080
    assert diagnostics["legs"] == 901
    assert diagnostics["active_updates"] == 18020
    assert diagnostics["deactivated"] == 0
    assert diagnostics["active_overlap"] == 900
