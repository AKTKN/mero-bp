"""Pinned Gong profile through qec-decoder-sim's preparation and metadata APIs."""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from importlib.metadata import version

import numpy as np
import stim
from qec_decoder_sim.benchmark.config import BB_PROVIDER, CircuitSpec
from qec_decoder_sim.benchmark.models import PreparedView, SamplingIdentity
from qec_decoder_sim.benchmark.prepare import PreparedPoint, ViewSpec, prepare_circuit
from qec_decoder_sim.benchmark.providers import DetectorInfo, build_circuit
from qec_decoder_sim.benchmark.sampling import DemSampler, unpack_detectors
from qec_decoder_sim.dem_manager import DemMatrixSpec, build_dem_matrices

from .temporal_model import TemporalModel

_CODES = {6: "bb72", 12: "bb144", 72: "bb72", 144: "bb144", "bb72": "bb72", "bb144": "bb144"}
MATRIX_POLICY = DemMatrixSpec(
    input_dem="raw", merge_policy="detector_and_observable", observable_conflicts="error",
)


def _digest(text):
    return sha256(text.encode()).hexdigest()


@dataclass(frozen=True, slots=True, eq=False)
class CircuitProfile:
    prepared: PreparedPoint
    view: PreparedView
    model: TemporalModel
    detector_metadata: tuple[DetectorInfo, ...]
    manifest: dict

    @property
    def H(self):
        return self.model.H

    @property
    def O(self):
        return self.model.O

    @property
    def priors(self):
        return self.model.priors

    @property
    def blocks(self):
        return self.model.blocks

    @property
    def detector_map(self):
        return self.model.detector_map

    @property
    def raw_dem(self):
        """Full physical DEM for sampling all detector sectors and logical truth."""
        return self.prepared.sampling_model.raw_dem

    @property
    def view_raw_dem(self):
        return self.view.raw_dem

    @property
    def sample_model_hash(self):
        return self.prepared.sampling_model.model_hash

    @property
    def num_detectors(self):
        """Full DEM width before projection."""
        return self.prepared.sampling_model.num_detectors

    @property
    def num_observables(self):
        return self.view.num_observables

    def make_sampler(self, seed: int, shots: int, *, cache_bytes=256 * 1024) -> DemSampler:
        return DemSampler(
            self.raw_dem, SamplingIdentity(self.sample_model_hash, seed, stim.__version__), shots,
            cache_bytes=cache_bytes,
        )

    def project_packed(self, packed: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(unpack_detectors(packed, self.num_detectors)[:, self.detector_map])


def prepare_profile(distance: int | str, p: float, repeats: int) -> CircuitProfile:
    """Prepare full Gong Z memory and the selected semantic z_only decoder graph."""
    if isinstance(distance, bool) or distance not in _CODES:
        raise ValueError(f"Unsupported Gong code/distance {distance!r}")
    spec = CircuitSpec(BB_PROVIDER, {"code": _CODES[distance], "p": p, "rounds": repeats})
    artifact = build_circuit(spec)
    prepared = prepare_circuit(artifact, (ViewSpec("z_only"),))
    view = prepared.views["z_only"]
    matrix = build_dem_matrices(view.raw_dem, spec=MATRIX_POLICY, detector_map=view.detector_map)
    view = replace(view, matrix_model=matrix)
    prepared = replace(prepared, views={"z_only": view})
    table = tuple(artifact.detectors[index] for index in view.detector_map)
    rounds = sorted({detector.round for detector in table})
    if rounds != list(range(repeats + 1)) or any(
        detector.basis != "Z"
        or detector.boundary != (
            "initial" if detector.round == 0 else "final" if detector.round == repeats else "bulk"
        )
        for detector in table
    ):
        raise ValueError("Gong source detector semantics or initial/final boundary changed")
    time_to_block = {source_round: index for index, source_round in enumerate(rounds)}
    model = TemporalModel.build(
        matrix.H, matrix.O, matrix.priors,
        [time_to_block[detector.round] for detector in table], view.detector_map,
    )
    full = prepared.sampling_model
    if (full.num_detectors != spec.n * repeats or model.H.shape[0] != (spec.n // 2) * (repeats + 1)
            or model.max_span not in (1, 2) or view.num_observables != spec.k):
        raise ValueError("Gong model dimensions or causal span differ from the audited profile")
    source_receipt = artifact.metadata()["provenance"]
    manifest = {
        "version": 1, "physical": spec.to_dict(), "view": "z_only",
        "source": source_receipt, "circuit_sha256": _digest(artifact.circuit),
        "full_raw_dem_sha256": _digest(full.raw_dem), "selected_raw_dem_sha256": _digest(view.raw_dem),
        "sample_model_hash": full.model_hash, "view_hash": view.model_hash,
        "matrix_model_hash": matrix.model_hash, "matrix": matrix.manifest(), "temporal": model.manifest(),
        "full_detectors": full.num_detectors, "selected_detectors": model.H.shape[0],
        "observables": model.O.shape[0], "mechanisms": model.H.shape[1],
        "detector_rounds": rounds, "stim": stim.__version__, "qec_decoder_sim": version("qec-decoder-sim"),
    }
    return CircuitProfile(prepared, view, model, table, manifest)
