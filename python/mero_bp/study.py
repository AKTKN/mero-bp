"""Experimental serial and layered min-sum decoding. No observable truth enters this API."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Context, Decimal
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from . import _core
from .decoder import _csr_matrix
from .parameters import MeroBPParameters

SchedulePlan = _core.SchedulePlan
DecoderStateSnapshot = _core.DecoderStateSnapshot


class Metrics(NamedTuple):
    valid: bool
    iterations: int
    depth: int
    cost: float
    min_abs: float
    hist: int


@dataclass(frozen=True)
class Policy:
    """A pre-registered continuation policy. The threshold is calibrated on Dev only."""

    cap: int = 256
    switch_at: int | None = None
    threshold: float | None = None
    hold: int = 128
    adaptive: bool = True

    def __post_init__(self):
        if not 0 < self.cap < 2**32 or not 0 < self.hold < 2**32 - self.cap:
            raise ValueError("invalid sweep budget")
        if self.switch_at is not None and not 0 < self.switch_at < self.cap:
            raise ValueError("switch_at must be inside the sweep budget")
        if self.threshold is not None and not np.isfinite(self.threshold):
            raise ValueError("non-finite risk threshold")


class Outcome(NamedTuple):
    first: Metrics
    sweeps: int
    depth: int
    switched: bool
    continued: bool
    score: float


@lru_cache(maxsize=16384)
def _log1p(value):
    # Native vector log1p differed across the two x86 hosts at the last bits.
    # Round the exact input ratio to binary64 first, then use one fixed software
    # log on the two scalar features. No quantization of the score or threshold.
    ctx = Context(prec=40, rounding=ROUND_HALF_EVEN)
    return float(ctx.ln(ctx.add(Decimal(1), Decimal.from_float(float(value)))))


def risk(metrics, fired):
    """Uncalibrated risk index. Scale by observed syndrome weight, never hidden truth."""
    scale = max(1, fired)
    return (
        metrics.cost / (6 * scale)
        + _log1p(metrics.iterations) / 3
        + _log1p(metrics.hist / scale) / 2
    )


class StudyDecoder:
    """Single-trajectory engine. Plans and snapshots are tied to their creating instance."""

    def __init__(
        self,
        H,
        O,
        prior,
        *,
        memory="none",
        constant=0.15,
        tilt=0.0,
        clip=128.0,
        ramp=False,
        diagnostics=False,
        seed=2026120101,
    ):
        hp, hi, (m, n) = _csr_matrix(H, "check_matrix")
        op, oi, (_, k) = _csr_matrix(O, "observable_flip_matrix")
        prior = np.asarray(prior)
        if n != k or prior.shape != (n,) or prior.dtype.kind not in "iuf":
            raise ValueError("prior and matrix widths must agree")
        if memory not in _core.StudyMemory.__members__:
            raise ValueError("unknown memory mode")
        if not np.isfinite(tilt) or tilt < 0:
            raise ValueError("tilt must be nonnegative")
        params = MeroBPParameters(llr_clip=clip, rng_seed=seed).to_dict()
        for phase in params["offset"]["phases"]:
            phase["positive_scale"] *= tilt
            phase["negative_scale"] *= tilt
        self.checks = m
        self._engine = _core.StudyDecoder(
            hp,
            hi,
            op,
            oi,
            np.require(prior, np.float64, ("C", "A")),
            params,
            _core.StudyMemory.__members__[memory],
            constant,
            bool(tilt),
            ramp,
            diagnostics,
        )

    def plan(self, layers=(), order="fixed"):
        if order not in _core.StudyOrder.__members__:
            raise ValueError("unknown layer order")
        return self._engine.plan(layers, _core.StudyOrder.__members__[order])

    def reset(self, syndrome, shot_id):
        self._engine.reset(syndrome, shot_id)

    def run(self, plan, sweeps, stop_on_valid=True):
        self._engine.run(plan, sweeps, stop_on_valid)
        return self.metrics()

    def metrics(self):
        return Metrics(*self._engine.metrics())

    def snapshot(self):
        return self._engine.snapshot()

    def restore(self, snapshot):
        self._engine.restore(snapshot)

    def candidate(self):
        return self._engine.candidate()

    def diagnostics(self):
        return self._engine.diagnostics()

    def marginal(self):
        return self._engine.marginal()

    def decode(self, syndrome, shot_id, plan, policy=Policy(), alternate=None):
        """Return accounting. candidate() and metrics() describe the selected state."""
        if alternate is None and (policy.switch_at or policy.threshold is not None):
            raise ValueError("missing continuation plan")
        self.reset(syndrome, shot_id)
        first = self.run(plan, policy.switch_at or policy.cap)
        switched = policy.switch_at is not None and not first.valid
        if switched:
            first = self.run(alternate, policy.cap - policy.switch_at)
        score = float(risk(first, np.count_nonzero(syndrome)))
        continued = first.valid and policy.threshold is not None and score >= policy.threshold
        work = (first.iterations, first.depth)
        if continued:
            # A late valid state already uses the NC alternate. Change back to
            # the original order for a flagged trajectory in that case.
            target = plan if switched else alternate
            work = self._engine.continue_valid(target, policy.hold, policy.adaptive)
        return Outcome(first, *work, switched, continued, score)
