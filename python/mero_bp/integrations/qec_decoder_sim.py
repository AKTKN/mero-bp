"""Raw DEM adapter for the pinned native benchmark."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from collections.abc import Mapping

import numpy as np
from qec_decoder_sim.benchmark.adapters import DecoderRequirements
from qec_decoder_sim.benchmark.dem import dem_matrices
from qec_decoder_sim.benchmark.models import (
    CorrectionWeightSpec,
    DecoderBatch,
    DecoderDescriptor,
    MetadataField,
    MetadataSchema,
    PreparedView,
)

from mero_bp import MeroBPDecoder

WORKSPACE_ENV = "MERO_MAX_WORKSPACE_BYTES"
ITERATIONS = "mero_bp.iterations"
CONVERGED = "mero_bp.converged"
METADATA = MetadataSchema((MetadataField(ITERATIONS, "uint32"), MetadataField(CONVERGED, "bool")))


def _workspace_limit() -> int | None:
    value = os.environ.get(WORKSPACE_ENV)
    if value is None:
        return None
    if not re.fullmatch(r"[1-9][0-9]{0,18}", value) or int(value) > sys.maxsize:
        raise ValueError(f"{WORKSPACE_ENV} must be a decimal integer in [1, {sys.maxsize}]")
    return int(value)


def _array_hash(array: np.ndarray, dtype: str) -> str:
    contiguous = np.ascontiguousarray(array, dtype=dtype)
    return hashlib.sha256(memoryview(contiguous).cast("B")).hexdigest()


def _weight_artifact(view: PreparedView, matrices) -> dict[str, str | int]:
    H, O, priors = matrices.H, matrices.O, matrices.priors
    return {
        "representation": "mero-bp-raw-dem-prior/v1",
        "variable_order": "flattened_raw_dem_error_instruction_order",
        "view_model_hash": view.model_hash,
        "raw_dem_sha256": hashlib.sha256(view.raw_dem.encode("utf-8")).hexdigest(),
        "num_detectors": H.shape[0],
        "num_mechanisms": H.shape[1],
        "num_observables": O.shape[0],
        "check_nonzeros": H.nnz,
        "observable_nonzeros": O.nnz,
        "check_indptr_u64le_sha256": _array_hash(H.indptr, "<u8"),
        "check_indices_u32le_sha256": _array_hash(H.indices, "<u4"),
        "observable_indptr_u64le_sha256": _array_hash(O.indptr, "<u8"),
        "observable_indices_u32le_sha256": _array_hash(O.indices, "<u4"),
        "mechanism_probability_f64le_sha256": _array_hash(priors, "<f8"),
    }


class _NativeDecoder:
    def __init__(self, view: PreparedView, parameters: Mapping[str, object]):
        workspace_limit = _workspace_limit()
        matrices = dem_matrices(view.raw_dem)
        priors = matrices.priors
        if matrices.H.shape != (view.num_detectors, priors.size) or matrices.O.shape != (
            view.num_observables,
            priors.size,
        ):
            raise ValueError(
                "Raw DEM dimensions disagree with prepared detector/observable dimensions"
            )
        self.decoder = MeroBPDecoder(
            matrices.H,
            matrices.O,
            priors,
            parameters=parameters,
            get_detail=False,
            max_workspace_bytes=workspace_limit,
        )
        self._weight_artifact = _weight_artifact(view, matrices)
        serialized = json.dumps(
            self._weight_artifact, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        self.descriptor = DecoderDescriptor(
            correction_weight=CorrectionWeightSpec(
                formula="prior_log_odds_sum",
                variable_domain="dem_mechanism",
                probability_source="raw_dem",
                model_hash=hashlib.sha256(serialized).hexdigest(),
            ),
            metadata_schema=METADATA,
            dem_kind="raw",
            batch_invariant=True,
        )

    @property
    def weight_artifact(self) -> dict[str, str | int]:
        return self._weight_artifact.copy()

    def decode_batch(self, detectors: np.ndarray) -> DecoderBatch:
        result = self.decoder.decode_batch(detectors)
        return DecoderBatch(
            estimated_obs_value=result.estimated_observables,
            correction_weight=result.correction_weight,
            metadata={ITERATIONS: result.iterations, CONVERGED: result.converged},
        )


def create_decoder(view: PreparedView, parameters: Mapping[str, object]) -> _NativeDecoder:
    """Compile one reusable decoder for the already projected raw DEM view."""
    return _NativeDecoder(view, parameters)


create_decoder.requirements = DecoderRequirements(decomposed=False)
