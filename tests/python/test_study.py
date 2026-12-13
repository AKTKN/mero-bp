import numpy as np
import pytest
from mero_bp.study import Policy, StudyDecoder

H = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]], dtype=np.uint8)
O = np.eye(4, dtype=np.uint8)
PRIOR = np.array([0.01, 0.1, 0.02, 0.07])
S = np.array([1, 0, 1], dtype=np.uint8)


def check(d, s):
    hard, obs = d.candidate()
    assert np.array_equal((H @ hard) % 2, s) == d.metrics().valid
    np.testing.assert_array_equal((O @ hard) % 2, obs)
    np.testing.assert_array_equal(d.marginal() <= 0, hard)
    assert d.metrics().cost == pytest.approx(np.log((1 - PRIOR) / PRIOR) @ hard)
    assert not hard.flags.writeable
    return (
        d.metrics(),
        d.marginal().tobytes(),
        hard.tobytes(),
        *(x.tobytes() for x in d.diagnostics()),
    )


@pytest.mark.parametrize("mode", ["none", "constant", "adaptive", "track", "pulse"])
@pytest.mark.parametrize("order", ["fixed", "alternating", "random"])
def test_clone_and_layer_permutation(mode, order):
    d = StudyDecoder(H, O, PRIOR, memory=mode, tilt=1, diagnostics=True)
    a = d.plan([[0, 2], [1]], order)
    b = d.plan([[2, 0], [1]], order)
    d.reset(S, 943)
    d.run(a, 59, False)
    source = d.snapshot()
    trace = []
    for _ in range(19):
        d.run(a, 1, False)
        trace.append(check(d, S))
    d.reset(1 - S, 812)
    d.run(b, 11, False)
    d.restore(source)
    for expected in trace:
        d.run(b, 1, False)
        assert expected == check(d, S)
    d.restore(source)
    d.run(a, 19, False)
    assert check(d, S) == trace[-1]


def test_policy_switch_and_cost_selection():
    d = StudyDecoder(H, O, PRIOR)
    a, b = d.plan(), d.plan([[1], [0, 2]])
    for early in (True, False):
        result = d.decode(S, 2, a, Policy(switch_at=1, threshold=0, adaptive=early), b)
        assert result.continued
        assert result.sweeps <= result.first.iterations + 128
        if not early:
            assert result.sweeps == result.first.iterations + 128
        assert d.metrics().cost <= result.first.cost
        assert d.metrics().valid
        check(d, S)

    # Unsatisfiable row forces nonconvergence and allows a depth check.
    d = StudyDecoder(np.vstack([H, np.zeros(4, np.uint8)]), O, PRIOR)
    result = d.decode(
        np.ones(4, np.uint8), 2, d.plan(), Policy(cap=9, switch_at=4), d.plan([[0, 2], [1, 3]])
    )
    assert result.switched and not result.continued and not d.metrics().valid
    assert (result.sweeps, result.depth) == (9, 14)


def test_invalid_study_inputs():
    d = StudyDecoder(H, O, PRIOR)
    with pytest.raises(ValueError):
        d.plan([[0, 1], [2]])
    with pytest.raises(ValueError):
        d.reset(S[:2].copy(), 3)
    with pytest.raises(ValueError):
        d.reset(2 * S, 3)
    with pytest.raises(ValueError):
        StudyDecoder(H, O, PRIOR[:-1])
    with pytest.raises(ValueError):
        StudyDecoder(H, O, PRIOR, memory="bad")
    with pytest.raises(ValueError):
        Policy(cap=5, switch_at=5)
    d.reset(S, 0)
    assert [len(a) for a in d.diagnostics()] == [0, 0]


def test_gate_log_is_independent_of_ambient_precision():
    from decimal import localcontext

    from mero_bp.study import Metrics, _log1p, risk

    # High precision reference for ln(1 + 7) and ln(1 + 5/4).
    m = Metrics(True, 7, 14, 12.0, 0.75, 5)
    expected = 0.5 + 2.07944154167983592825 / 3 + 0.81093021621632876396 / 2
    for prec in (3, 33):
        with localcontext() as c:
            c.prec = prec
            _log1p.cache_clear()
            assert risk(m, 4) == expected
