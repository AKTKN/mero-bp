"""Prepare a single offline benchmark model from the audited BB144 X circuit."""
import argparse
from dataclasses import asdict
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import numpy as np
import stim
from qec_decoder_sim.benchmark.config import SamplingSpec
from qec_decoder_sim.benchmark.sampling import sample_set_id
from qec_decoder_sim.benchmark.serial import PointPlan
from qec_decoder_sim.dem_manager import DemMatrixSpec
from qec_decoder_sim.inputs import prepare_input, prepare_view
from qec_decoder_sim.inputs._models import PreparedCircuitInput


HERE = Path(__file__).resolve().parent
CONFIG = HERE / "bb144.json"
# Same author artifacts as the earlier Relay studies, verified before conversion.
AUTHOR_002 = "c4cf3bf092a6877a4db8c0d481bf719d5ca3ec63d534aba013a12d14deee7cd2"
AUTHOR_003 = "c22326f0170a657474525acec4eb97b6585bfa9ab512bd543ce6b0f18e7e2ddd"
NOISE = re.compile(rb"(?m)^(\s*(?:DEPOLARIZE[12]|MX?)\()0\.002(?=\))")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def source_bytes(cache, sha):
    path = cache / "sources" / f"{sha}.stim"
    data = path.read_bytes()
    if digest(data) != sha:
        raise ValueError(f"Author artifact failed SHA-256 verification: {path}")
    return data


def retune(circuit, probability):
    return NOISE.sub(lambda match: match[1] + probability, circuit)


def prepare(path, cache):
    config_bytes = CONFIG.read_bytes()
    config = json.loads(config_bytes)
    source = source_bytes(cache, AUTHOR_002)
    reference = source_bytes(cache, AUTHOR_003)
    if retune(source, b"0.003") != reference:
        raise ValueError("Noise substitution did not exactly reproduce the author p=0.003 circuit")
    p = config["physical_error_rate"]
    circuit = retune(source, str(p).encode())
    record = {
        "source_kind": "catalog-derived",
        "source_recipe": "bb/priortilt-paper/bb144",
        "parameters": {"memory_basis": "X", "rounds": 12, "p": p},
        "parent_circuit_sha256": AUTHOR_002,
        "noise_substitution_witness_sha256": AUTHOR_003,
    }
    prepared = PreparedCircuitInput(circuit, record=record)
    raw = prepare_input(prepared)
    view = prepare_view(
        prepared, "xyz", sampling_model=raw, preprocessing=DemMatrixSpec(
            input_dem="raw", merge_policy="detector_and_observable", observable_conflicts="error",
        ),
    )
    model = view.matrix_model
    h = model.H.tocsr().astype(np.uint8)
    o = model.O.tocsr().astype(np.uint8)
    h.sort_indices()
    o.sort_indices()
    if h.shape != (936, 8784) or o.shape != (12, 8784):
        raise ValueError(f"Unexpected BB144 dimensions H={h.shape}, O={o.shape}")
    if tuple(view.detector_map) != tuple(range(h.shape[0])):
        raise ValueError("Decoder view did not retain the original detector order")
    probabilities = np.asarray(model.priors, dtype=np.float64)
    if not np.all((probabilities > 0) & (probabilities < 0.5)):
        raise ValueError("Positive finite prior LLRs are required")
    if np.diff(h.indptr).min() < 2:
        raise ValueError("BB144 experiment expects the degree-one kernel safeguard to be dormant")
    dem_bytes = raw.raw_dem.encode()
    logical_only = sum(
        item.type == "error"
        and all(not target.is_relative_detector_id() for target in item.targets_copy())
        and any(target.is_logical_observable_id() for target in item.targets_copy())
        for item in stim.DetectorErrorModel(raw.raw_dem).flattened()
    )
    identity = PointPlan(
        raw, SamplingSpec(config["shots"], config["sampling_root_seed"]), (),
    ).sampling_identity
    manifest = {
        **record, "stim_version": stim.__version__, "config_sha256": digest(config_bytes),
        "circuit_sha256": digest(circuit), "raw_dem_sha256": digest(dem_bytes),
        "raw_logical_only_mechanisms": logical_only, "matrix_model_hash": model.model_hash,
        "matrix_shape": list(h.shape), "observables": o.shape[0], "edges": h.nnz,
        "detector_degree_range": [int(np.diff(h.indptr).min()), int(np.diff(h.indptr).max())],
        "merged_logical_only_columns": int(((h.getnnz(axis=0) == 0) & (o.getnnz(axis=0) != 0)).sum()),
        "sampling_identity": asdict(identity), "sample_set_id": sample_set_id(identity),
        "source_revision": subprocess.check_output(
            ["git", "-C", str(HERE), "rev-parse", "HEAD"], text=True,
        ).strip(),
        "packages": {
            name: metadata.version(name)
            for name in ("numpy", "scipy", "stim", "qec-decoder-sim", "qec-benchmark-catalog")
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=".prepare-", dir=path.parent))
    try:
        (temp / "raw.dem").write_bytes(dem_bytes)
        np.savez(
            temp / "model.npz", h_indptr=h.indptr, h_indices=h.indices,
            o_indptr=o.indptr, o_indices=o.indices, probabilities=probabilities,
        )
        manifest["matrix_file_sha256"] = digest((temp / "model.npz").read_bytes())
        (temp / "provenance.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
        os.rename(temp, path)
    finally:
        if temp.exists():
            shutil.rmtree(temp)
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("catalog_cache", type=Path)
    arguments = parser.parse_args()
    prepare(arguments.prepared, arguments.catalog_cache)
