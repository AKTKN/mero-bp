"""Immutable scientific parameters and the native default snapshot."""

from __future__ import annotations

import hashlib
import json
import math
import operator
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from numbers import Real

import numpy as np

from . import _core

_DEFAULT = _core.default_parameters()


def _integer(value, name, *, minimum=0, maximum=None):
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer")
    try:
        value = operator.index(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be an integer") from exc
    if value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{name} is outside its supported integer range")
    return value


def _number(value, name):
    if not isinstance(value, Real) or isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _boolean(value, name):
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be boolean")
    return bool(value)


def _uint32(value, name, minimum=0):
    return _integer(value, name, minimum=minimum, maximum=(1 << 32) - 1)


def _merge(defaults, overrides, name):
    if not isinstance(overrides, Mapping):
        raise TypeError(f"{name} must be a mapping")
    unknown = overrides.keys() - defaults.keys()
    if unknown:
        raise ValueError(f"unknown {name} fields: {', '.join(sorted(map(str, unknown)))}")
    return defaults | dict(overrides)


@dataclass(frozen=True)
class MemoryParameters:
    warmup_iterations: int = _DEFAULT["memory"]["warmup_iterations"]
    mean_window: int = _DEFAULT["memory"]["mean_window"]
    absolute_window: int = _DEFAULT["memory"]["absolute_window"]
    recompute_interval: int = _DEFAULT["memory"]["recompute_interval"]
    prior_coefficient: float = _DEFAULT["memory"]["prior_coefficient"]
    oscillation_coefficient: float = _DEFAULT["memory"]["oscillation_coefficient"]
    destination_history_weight: float = _DEFAULT["memory"]["destination_history_weight"]

    def __post_init__(self):
        for name in ("warmup_iterations", "mean_window", "absolute_window", "recompute_interval"):
            value = _uint32(getattr(self, name), name, minimum=int(name != "warmup_iterations"))
            object.__setattr__(self, name, value)
        for name in ("prior_coefficient", "oscillation_coefficient", "destination_history_weight"):
            object.__setattr__(self, name, _number(getattr(self, name), name))


@dataclass(frozen=True)
class OffsetPhase:
    through_iteration: int | None
    threshold: float
    positive_probability: float
    positive_scale: float
    negative_scale: float

    def __post_init__(self):
        if self.through_iteration is not None:
            endpoint = _uint32(self.through_iteration, "through_iteration", minimum=1)
            object.__setattr__(self, "through_iteration", endpoint)
        for name in ("threshold", "positive_probability", "positive_scale", "negative_scale"):
            object.__setattr__(self, name, _number(getattr(self, name), name))
        if not 0 <= self.positive_probability <= 1 or min(self.positive_scale, self.negative_scale) < 0:
            raise ValueError("offset probability or scale is outside its valid range")


_DEFAULT_PHASES = tuple(OffsetPhase(**phase) for phase in _DEFAULT["offset"]["phases"])


@dataclass(frozen=True)
class OffsetParameters:
    enabled: bool = _DEFAULT["offset"]["enabled"]
    first_iteration: int = _DEFAULT["offset"]["first_iteration"]
    period: int = _DEFAULT["offset"]["period"]
    window: int = _DEFAULT["offset"]["window"]
    phases: tuple[OffsetPhase, ...] = _DEFAULT_PHASES

    def __post_init__(self):
        object.__setattr__(self, "enabled", _boolean(self.enabled, "offset.enabled"))
        for name in ("first_iteration", "period", "window"):
            object.__setattr__(self, name, _uint32(getattr(self, name), name, minimum=1))
        if not isinstance(self.phases, Sequence) or isinstance(self.phases, (str, bytes)):
            raise TypeError("offset.phases must be a sequence")
        phases = []
        for index, phase in enumerate(self.phases):
            if isinstance(phase, OffsetPhase):
                phases.append(phase)
                continue
            defaults = (
                asdict(_DEFAULT_PHASES[index])
                if index < len(_DEFAULT_PHASES)
                else dict.fromkeys(OffsetPhase.__dataclass_fields__)
            )
            phases.append(OffsetPhase(**_merge(defaults, phase, "offset phase")))
        object.__setattr__(self, "phases", tuple(phases))


@dataclass(frozen=True)
class MeroBPParameters:
    schema_version: int = _DEFAULT["schema_version"]
    max_iterations: int = _DEFAULT["max_iterations"]
    llr_clip: float = _DEFAULT["llr_clip"]
    memory: MemoryParameters = MemoryParameters()
    offset: OffsetParameters = OffsetParameters()
    rng_seed: int = _DEFAULT["rng_seed"]

    def __post_init__(self):
        for name in ("schema_version", "max_iterations"):
            object.__setattr__(self, name, _uint32(getattr(self, name), name))
        object.__setattr__(self, "llr_clip", _number(self.llr_clip, "llr_clip"))
        object.__setattr__(self, "rng_seed", _integer(self.rng_seed, "rng_seed", maximum=(1 << 64) - 1))
        if not isinstance(self.memory, MemoryParameters):
            overrides = _merge(_DEFAULT["memory"], self.memory, "memory")
            object.__setattr__(self, "memory", MemoryParameters(**overrides))
        if not isinstance(self.offset, OffsetParameters):
            overrides = _merge(_DEFAULT["offset"], self.offset, "offset")
            object.__setattr__(self, "offset", OffsetParameters(**overrides))
        _core.validate_parameters(self.to_dict())

    @classmethod
    def from_mapping(cls, parameters: Mapping) -> MeroBPParameters:
        return cls(**_merge(_DEFAULT, parameters, "MERO-BP parameter"))

    def to_dict(self) -> dict:
        result = asdict(self)
        result["offset"]["phases"] = list(result["offset"]["phases"])
        return result

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.to_json().encode()).hexdigest()
