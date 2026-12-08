"""Prepare and verify offline BB144 inputs while retaining the full raw physical DEM."""
from dataclasses import asdict
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import re
import tempfile

from campaign import BENCHMARK

NOISE = re.compile(rb"(?m)^(\s*(?:DEPOLARIZE[12]|MX?)\()0\.002(?=\))")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read_source(cache, sha):
    path = cache / "sources" / f"{sha}.stim"
    raw = path.read_bytes()
    if digest(raw) != sha:
        raise ValueError(f"Author circuit hash mismatch: {path}")
    return raw


def retune(raw, p):
    return NOISE.sub(lambda match: match[1] + str(p).encode(), raw)


def acquire(root, p, cache=None):
    path = root / str(p)
    if not path.exists():
        if cache is None:
            raise FileNotFoundError(f"Missing offline BB144 input {path}; provide --catalog-cache")
        prepare(path, p, cache)
    return verify(path, p)


def prepare(path, p, cache):
    import numpy as np
    import stim
    from packed_samples import witness
    from qec_decoder_sim.benchmark.config import SamplingSpec
    from qec_decoder_sim.benchmark.sampling import sample_set_id
    from qec_decoder_sim.benchmark.serial import PointPlan
    from qec_decoder_sim.dem_manager import DemMatrixSpec
    from qec_decoder_sim.inputs import prepare_input, prepare_view
    from qec_decoder_sim.inputs._models import PreparedCircuitInput

    a, b = BENCHMARK["author_p002_sha256"], BENCHMARK["author_p003_sha256"]
    original, author_witness = read_source(cache, a), read_source(cache, b)
    if retune(original, 0.003) != author_witness:
        raise ValueError("Changing circuit-level noise did not reproduce the author's p=.003 circuit")
    circuit = retune(original, p)
    record = {
        "source_kind": "catalog-derived",
        "source_recipe": BENCHMARK["source_recipe"],
        "parameters": {"memory_basis": BENCHMARK["basis"], "rounds": BENCHMARK["rounds"], "p": p},
        "parent_circuit_sha256": a,
        "noise_substitution_witness_sha256": b,
    }
    input_circuit = PreparedCircuitInput(circuit, record=record)
    raw = prepare_input(input_circuit)
    view = prepare_view(
        input_circuit, "xyz", sampling_model=raw, preprocessing=DemMatrixSpec(
            input_dem="raw", merge_policy="detector_and_observable", observable_conflicts="error",
        ),
    )
    model = view.matrix_model
    h, o = (matrix.tocsr().astype(np.uint8) for matrix in (model.H, model.O))
    h.sort_indices()
    o.sort_indices()
    if h.shape != (936, 8784) or o.shape != (12, 8784):
        raise ValueError(f"Unexpected dimensions for the historical BB144 circuit: {h.shape}, {o.shape}")
    if tuple(view.detector_map) != tuple(range(h.shape[0])):
        raise ValueError("Decoder view changed the original detector order")
    probabilities = np.asarray(model.priors, dtype=np.float64)
    if not np.all((probabilities > 0) & (probabilities < 0.5)):
        raise ValueError("BB144 requires finite, positive prior LLRs")
    raw_dem = raw.raw_dem.encode()
    dem = stim.DetectorErrorModel(raw.raw_dem)
    logical_only = sum(
        item.type == "error"
        and all(not x.is_relative_detector_id() for x in item.targets_copy())
        and any(x.is_logical_observable_id() for x in item.targets_copy())
        for item in dem.flattened()
    )
    sample = PointPlan(raw, SamplingSpec(1000000, BENCHMARK["sampling_root_seed"]), ()).sampling_identity
    if sample.block_size != BENCHMARK["sample_block_shots"]:
        raise ValueError("The installed sampler uses an unexpected physical block size")
    cols = np.diff(h.tocsc().indptr)
    rows = np.diff(h.indptr)
    manifest = {
        **record,
        "circuit_sha256": digest(circuit), "raw_dem_sha256": digest(raw_dem),
        "raw_logical_only_mechanisms": logical_only, "matrix_model_hash": model.model_hash,
        "n_checks": h.shape[0], "n_variables": h.shape[1], "n_edges": h.nnz,
        "n_observables": o.shape[0], "max_variable_degree": int(cols.max()),
        "min_check_degree": int(rows.min()), "max_check_degree": int(rows.max()),
        "sampling_identity": asdict(sample), "sample_set_id": sample_set_id(sample),
        "packages": {
            name: metadata.version(name)
            for name in ("numpy", "scipy", "stim", "qec-decoder-sim", "qec-benchmark-catalog")
        },
        "simulator_origin": str(Path(__import__("qec_decoder_sim").__file__).resolve()),
        "terminal_readout": "original author final MX with measurement-noise substitution",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=path.parent) as temp:
        complete = Path(temp) / "dataset"
        complete.mkdir()
        (complete / "circuit.stim").write_bytes(circuit)
        (complete / "raw.dem").write_bytes(raw_dem)
        np.savez_compressed(
            complete / "model.npz", h_indptr=h.indptr, h_indices=h.indices,
            o_indptr=o.indptr, o_indices=o.indices, probabilities=probabilities,
        )
        manifest["sample_witness_sha256"] = witness(complete, manifest)
        manifest["matrix_file_sha256"] = digest((complete / "model.npz").read_bytes())
        (complete / "provenance.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
        verify(complete, p)
        try:
            os.rename(complete, path)
        except OSError:
            if not path.is_dir():
                raise


def verify(path, p):
    import stim
    from qec_decoder_sim.benchmark.models import SamplingIdentity
    from qec_decoder_sim.benchmark.sampling import sample_set_id

    model = json.loads((path / "provenance.json").read_text())
    for filename, key in (
        ("raw.dem", "raw_dem_sha256"),
        ("circuit.stim", "circuit_sha256"),
        ("model.npz", "matrix_file_sha256"),
    ):
        if digest((path / filename).read_bytes()) != model[key]:
            raise ValueError(f"Input file hash mismatch: {path / filename}")
    if (
        model["parameters"] != {"memory_basis": "X", "rounds": 12, "p": p}
        or model["source_recipe"] != BENCHMARK["source_recipe"]
        or model["parent_circuit_sha256"] != BENCHMARK["author_p002_sha256"]
        or model["noise_substitution_witness_sha256"] != BENCHMARK["author_p003_sha256"]
        or stim.__version__ != BENCHMARK["stim_version"]
        or model["sampling_identity"]["stim_version"] != stim.__version__
        or model["sampling_identity"]["block_size"] != BENCHMARK["sample_block_shots"]
        or model["sampling_identity"]["root_seed"] != BENCHMARK["sampling_root_seed"]
        or sample_set_id(SamplingIdentity(**model["sampling_identity"])) != model["sample_set_id"]
    ):
        raise ValueError(f"Input provenance differs from the campaign definition: {path}")
    if p == 0.0025:
        for key in ("raw_dem_sha256", "matrix_model_hash", "sample_set_id"):
            if BENCHMARK[f"known_p0025_{key}"] != model[key]:
                raise ValueError(f"Historical p=.0025 identity changed: {key}")
    return model
