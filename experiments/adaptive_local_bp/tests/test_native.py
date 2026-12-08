"""Independent min-sum and schedule tests on small Tanner graphs."""

import math

import numpy as np
import pytest

from _adaptive_local_bp import Decoder


F, GL, GS, LL, LS, LL_LS = range(6)
PDM_INIT = 12
ROWS = ((0, 1), (0, 2, 3), (1, 2), (2, 3), (4, 5), (4, 6), (5, 6), (), (7,))
PRIORS = (1.125, 1.625, 2.875, 3.375, 5.125, 5.625, 5.875, 8.875)
IMPOSSIBLE = (1, 0, 1, 0, 0, 0, 0, 1, 0)
FIXED_GAMMA = (0.125, 0.1875, 0.25, 0.0625, 0.25, 0.125, 0.0625, 0.25)
SEEDS = (123, 456, 789)


def tiny(rows=ROWS, priors=PRIORS, cap=126):
    ptr = np.cumsum([0, *map(len, rows)], dtype=np.int64)
    col = np.array([i for row in rows for i in row], dtype=np.int64)
    return Decoder(ptr, col, np.array(priors, dtype=np.float64), cap)


def record(native, arm, sweeps=126, syndrome=IMPOSSIBLE, gamma=None, seeds=SEEDS):
    fixed = None if gamma is None else np.asarray(gamma, dtype=np.float64)
    return native.trace(np.asarray(syndrome, dtype=np.uint8), *seeds, arm, sweeps, fixed)


def state_matches(a, b, fields=("c2v", "q", "r", "bias", "gamma", "ever_error_prone")):
    for field in fields:
        np.testing.assert_array_equal(a[field], b[field], err_msg=field)


def schedule_for(arm, sweep):
    if sweep <= 60:
        return F
    schedule = LL_LS if arm == PDM_INIT else arm % 6
    return (LL if sweep <= 120 else LS) if schedule == LL_LS else schedule


def assert_valid_groups(rows, colors, schedule, groups, active):
    assert sorted(check for group in groups for check in group) == list(range(len(rows)))
    if schedule == F:
        assert len(groups) == 1
        return

    layers = colors if schedule in (GL, LL) else [{i} for i in range(len(rows))]
    if schedule in (LL, LS):
        inactive = set(range(len(rows))) - active
        if inactive:
            assert set(groups[0]) == inactive
            groups = groups[1:]
        layers = [layer & active for layer in layers]
    assert sorted(sorted(group) for group in groups) == sorted(
        sorted(layer) for layer in layers if layer
    )


def oracle(rows, priors, syndrome, arm, trace, colors, gamma):
    """Recompute all sums from scratch, and use independent edge-exclusion min-sum.

    The trace supplies only the random order of each sweep. The oracle
    verifies the legal partitions, derives active sets and recomputes each
    numerical update from the messages of the preceding group.
    """
    columns = [i for row in rows for i in row]
    offsets = np.cumsum([0, *map(len, rows)])
    edges = [range(offsets[a], offsets[a + 1]) for a in range(len(rows))]
    incident = [[e for e, v in enumerate(columns) if v == i] for i in range(len(priors))]
    messages = [0.0] * len(columns)
    marginal = list(priors)
    active = set()
    ever = np.zeros(len(priors), dtype=bool)
    history = []
    done = []
    for sweep, state in enumerate(trace, 1):
        mode = schedule_for(arm, sweep)
        if mode in (LL, LS) and (sweep - 61) % 20 == 0:
            active = {a for a, row in enumerate(rows) if any(ever[i] for i in row)}
        if mode in (LL, LS):
            assert set(state["active_checks"]) == active
        assert_valid_groups(rows, colors, mode, state["groups"], active)

        strength = np.array(gamma if 6 <= arm < PDM_INIT or arm == PDM_INIT and sweep <= 60
                            else [0.0] * len(priors))
        np.testing.assert_array_equal(state["gamma"], strength)
        bias = [g * (r - p) for g, r, p in zip(strength, marginal, priors)]
        for group in state["groups"]:
            q = [math.fsum(messages[e] for e in neighbors) for neighbors in incident]
            snapshot = [p + x + b for p, x, b in zip(priors, q, bias)]
            replacements = {}
            for a in group:
                for e in edges[a]:
                    neighbors = [snapshot[columns[other]] - messages[other]
                                 for other in edges[a] if other != e]
                    negative = syndrome[a] ^ (sum(math.copysign(1.0, x) < 0 for x in neighbors) % 2)
                    replacements[e] = math.copysign(min(map(abs, neighbors), default=128.0),
                                                    -1.0 if negative else 1.0)
            for e, message in replacements.items():
                messages[e] = message

        q = [math.fsum(messages[e] for e in neighbors) for neighbors in incident]
        base = np.array(priors) + q
        marginal = base + bias
        history.append(base)
        if sweep >= 6:
            ever |= np.mean(history[-6:], axis=0) < 0.5 * np.array(priors)
        np.testing.assert_array_equal(state["ever_error_prone"], ever)
        for key, expected in (("c2v", messages), ("q", q), ("r", marginal), ("bias", bias)):
            np.testing.assert_allclose(state[key], expected, rtol=5e-13, atol=2e-10,
                                       err_msg=f"sweep {sweep} field {key}")
        correction = np.array(marginal) < 0
        valid = all(sum(correction[i] for i in row) % 2 == bit
                    for row, bit in zip(rows, syndrome))
        done.append((correction, valid))
    return done


@pytest.mark.parametrize("arm", range(13))
def test_schedule_and_math_match_independent_oracle(arm):
    native = tiny()
    trace = record(native, arm, gamma=FIXED_GAMMA if arm >= 6 else None)
    colors = [set(layer) for layer in native.check_layers]
    oracle(ROWS, PRIORS, IMPOSSIBLE, arm, trace, colors, FIXED_GAMMA)

    if arm in (LL, LS, LL_LS, 6 + LL, 6 + LS, 6 + LL_LS, PDM_INIT):
        # The hard fixture has both asynchronous and flooding components.
        assert 0 < len(trace[60]["active_checks"]) < len(ROWS)
        active = set(trace[60]["active_checks"])
        for state in trace[61:80]:
            assert set(state["active_checks"]) == active
        for a in set(range(len(ROWS))) - active:
            if ROWS[a]:
                assert a in trace[60]["groups"][0]


def test_coloring_and_equivalence_for_noninterfering_checks():
    rows = ((0, 1), (2, 3), (4,), (5, 6), ())
    priors = (1.125, 1.625, 2.0, 3.0, 2.5, 4.0, 5.0)
    syndrome = (1, 0, 1, 1, 1)
    native = tiny(rows, priors, cap=70)
    colors = native.check_layers
    assert sorted(check for color in colors for check in color) == list(range(len(rows)))
    for color in colors:
        connected = [i for a in color for i in rows[a]]
        assert len(connected) == len(set(connected))

    for memory in (0, 6):
        layered = record(native, memory + GL, 70, syndrome)
        serial = record(native, memory + GS, 70, syndrome)
        assert any(left["groups"] != right["groups"] for left, right in zip(layered, serial))
        for left, right in zip(layered, serial):
            state_matches(left, right)


def test_cumulative_membership_is_checked_from_six_sweeps_and_survives_recovery():
    rows = ((2, 3), (1, 3), (0, 1, 3), (0, 3), (1, 2, 3))
    priors = (1.0, 2.0, 3.0, 4.0)
    trace = record(tiny(rows, priors), F, 80, syndrome=(0, 0, 0, 1, 1))
    assert not any(any(state["ever_error_prone"]) for state in trace[:5])
    found_then_recovers = False
    for i, prior in enumerate(priors):
        classified = [bool(state["ever_error_prone"][i]) for state in trace]
        assert classified == sorted(classified)
        means = [np.mean([prior + state["q"][i] for state in trace[t-5:t+1]])
                 for t in range(5, len(trace))]
        for first, mean in enumerate(means):
            if mean < 0.5 * prior:
                assert classified[first + 5]
                found_then_recovers |= any(m >= 0.5 * prior for m in means[first + 1:])
                break
    assert found_then_recovers


@pytest.mark.parametrize("arm", (LL, LS, LL_LS))
def test_active_region_expands_at_a_stage_boundary(arm):
    # The distant strongly biased variable sends negative evidence down a chain.
    # The empty check prevents stopping before the next active-set rebuild.
    rows = tuple((i, i + 1) for i in range(95)) + ((),)
    priors = (1024.0,) + (1.0,) * 95
    syndrome = (1,) + (0,) * 94 + (1,)
    trace = record(tiny(rows, priors, cap=81), arm, 81, syndrome)
    previous = set(trace[60]["active_checks"])
    next_stage = set(trace[80]["active_checks"])
    assert 0 < len(previous) < len(next_stage) < len(rows)
    assert previous < next_stage
    assert all(set(state["active_checks"]) == previous for state in trace[60:80])
    for at in (60, 80):
        flagged = trace[at - 1]["ever_error_prone"]
        expected = {a for a, row in enumerate(rows) if any(flagged[i] for i in row)}
        assert set(trace[at]["active_checks"]) == expected


def test_empty_active_stage_executes_exactly_the_flooding_snapshot():
    rows = ((0, 1, 2), (0, 2, 3), ())
    priors = (1.0, 2.0, 4.0, 8.0)
    syndrome = (0, 0, 1)
    native = tiny(rows, priors)
    f = record(native, F, 84, syndrome)
    for arm in (LL, LS):
        local = record(native, arm, 84, syndrome)
        for reference, candidate in zip(f, local):
            assert not candidate["active_checks"]
            assert candidate["groups"] == reference["groups"]
            state_matches(reference, candidate)


def test_pdm_f_applies_the_current_bias_to_the_check_snapshot_once():
    rows = ((0, 1), ())
    first, second = record(tiny(rows, (1.0, 2.0), cap=2), 6 + F, 2,
                           syndrome=(1, 1), gamma=(0.5, 0.25))
    np.testing.assert_array_equal(first["bias"], [0.0, 0.0])
    np.testing.assert_array_equal(first["c2v"], [-2.0, -1.0])
    np.testing.assert_array_equal(first["r"], [-1.0, 1.0])

    # From the preceding R, b becomes (-1,-.25). The pre-update
    # R is (-2,.75), giving cavities (0,1.75) for the odd check.
    np.testing.assert_array_equal(second["bias"], [-1.0, -0.25])
    np.testing.assert_array_equal(second["c2v"], [-1.75, -0.0])
    np.testing.assert_array_equal(second["r"], [-1.75, 1.75])


def test_fixed_fields_and_schedule_randomness_are_separated():
    native = tiny()
    base = record(native, 6 + GL, 100)
    gamma = np.array(base[0]["gamma"])
    assert np.all((0.0 <= gamma) & (gamma < 0.66))
    assert len(set(gamma)) > 1
    for state in base:
        np.testing.assert_array_equal(state["gamma"], gamma)

    for arm in (6 + GL, 6 + GS, 6 + F, 6 + LL, 6 + LS, 6 + LL_LS, PDM_INIT):
        tape = record(native, arm, 100)
        for left, right in zip(base[:60], tape[:60]):
            state_matches(left, right)
            assert left["groups"] == right["groups"]
        for state in tape[60:]:
            np.testing.assert_array_equal(state["gamma"], np.zeros_like(gamma) if arm == PDM_INIT else gamma)
            if arm == PDM_INIT:
                np.testing.assert_array_equal(state["bias"], np.zeros_like(gamma))

    def order(tape):
        return [state["groups"] for state in tape[60:]]

    def varies_within_stage(tape):
        return len({tuple(tuple(g) for g in sweep) for sweep in tape[:20]}) > 1

    layer_order = order(base)
    assert varies_within_stage(layer_order)
    assert order(record(native, 6 + GL, 100)) == layer_order
    assert order(record(native, 6 + GL, 100, seeds=(234, 456, 890))) == layer_order
    assert order(record(native, 6 + GL, 100, seeds=(123, 457, 789))) != layer_order
    serial_order = order(record(native, 6 + GS, 100))
    assert varies_within_stage(serial_order)
    assert varies_within_stage(order(record(native, LL, 100)))
    assert varies_within_stage(order(record(native, LS, 100)))
    assert order(record(native, 6 + GS, 100, seeds=(234, 457, 789))) == serial_order
    assert order(record(native, 6 + GS, 100, seeds=(123, 456, 790))) != serial_order


@pytest.mark.parametrize("arm", range(6))
def test_zero_memory_reproduces_each_memoryless_schedule(arm):
    native = tiny()
    ms = record(native, arm)
    pdm = record(native, 6 + arm, gamma=np.zeros(len(PRIORS)))
    for left, right in zip(ms, pdm):
        state_matches(left, right)
        assert left["groups"] == right["groups"]


@pytest.mark.parametrize("rows,priors,syndrome,cap", [
    (ROWS, PRIORS, IMPOSSIBLE, 126),
    (((0, 1), (1, 2)), (1.0, 2.0, 4.0), (1, 0), 600),
    (((0, 1),), (1.0, 1.0), (1,), 600),
])
def test_first_stop_and_shared_prefix_match_independent_decodes(rows, priors, syndrome, cap):
    native = tiny(rows, priors, cap)
    shot = np.asarray(syndrome, dtype=np.uint8)
    joined = native.decode_group(shot, *SEEDS, True)
    assert len(joined) == 13
    for arm, shared in enumerate(joined):
        correction, valid, sweeps, depth, info = shared
        separate = native.decode(shot, *SEEDS, arm, True)
        np.testing.assert_array_equal(correction, separate[0])
        assert shared[1:] == separate[1:]
        trace = record(native, arm, sweeps, syndrome)
        hard = [np.asarray(state["r"]) < 0 for state in trace]
        assert all(not all(sum(bits[i] for i in row) % 2 == bit
                           for row, bit in zip(rows, syndrome)) for bits in hard[:-1])
        assert valid == all(sum(hard[-1][i] for i in row) % 2 == bit
                            for row, bit in zip(rows, syndrome))
        assert valid or sweeps == cap
        np.testing.assert_array_equal(correction, hard[-1])
        assert depth == sum(len(state["groups"]) for state in trace)
        if schedule_for(arm, 61) in (LL, LS):
            stages = info.get("stages", [])
            assert [stage["sweep"] for stage in stages] == list(range(61, sweeps + 1, 20))
            last_active = last_flagged = 0
            for stage in stages:
                start = stage["sweep"]
                active = set(trace[start - 1]["active_checks"])
                flagged = sum(trace[start - 2]["ever_error_prone"])
                layers = [len(active.intersection(layer)) for layer in native.check_layers]
                assert stage["active_checks"] == len(active)
                assert stage["error_prone_variables"] == flagged
                assert stage["new_active_checks"] == len(active) - last_active
                assert stage["new_error_prone_variables"] == flagged - last_flagged
                assert stage["nonempty_layers"] == sum(size > 0 for size in layers)
                assert stage["max_checks_per_layer"] == max(layers, default=0)
                last_active, last_flagged = len(active), flagged
    assert native.workspace_bytes > 0
