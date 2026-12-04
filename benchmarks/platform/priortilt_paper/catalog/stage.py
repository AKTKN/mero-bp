"""Verify the paper circuits and export their catalog bundles for offline preparation."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import runpy
from itertools import pairwise
from pathlib import Path

import numpy as np
import stim
from build_snapshot import (
    AUTHOR_REVISION,
    CODE_SPECS,
    MANIFEST_SHA256,
    SNAPSHOT,
    SOURCE_ID,
    json_bytes,
)
from qec_benchmark_catalog import Catalog
from qec_decoder_sim.dem_manager import DemMatrixSpec
from qec_decoder_sim.inputs import SourceSpec, prepare_input, prepare_source, prepare_view

AUTHOR_CONVERSION = "priortilt/dem.py"
AUTHOR_CONVERSION_SHA256 = "0c2f3dee198735432d2c9b6fa39d9282a5eaeec4f5fda5488d340db98629bcbc"
MATRIX_SPEC = DemMatrixSpec(
    input_dem="raw", merge_policy="detector_and_observable", observable_conflicts="error"
)


def sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _paper_conversion(checkout: Path):
    path = checkout / AUTHOR_CONVERSION
    if sha256(path.read_bytes()) != AUTHOR_CONVERSION_SHA256:
        raise ValueError(f"{path} differs from {AUTHOR_CONVERSION} at the reviewed author revision")
    return runpy.run_path(str(path))["dem_to_matrices"]


def verify_physical_circuit(circuit: stim.Circuit, code: str, parameters: dict) -> None:
    spec = CODE_SPECS[code]
    n, k, _ = spec["nkd"]
    qubits, detectors, _, _ = spec["counts"]
    p, rounds, basis = (parameters[key] for key in ("p", "rounds", "memory_basis"))
    actual_shape = (circuit.num_qubits, circuit.num_detectors, circuit.num_observables)
    if actual_shape != (qubits, detectors, k):
        raise ValueError(f"Unexpected physical dimensions for {code} {parameters}: {actual_shape}")
    instructions = list(circuit.flattened())
    data_targets = set(range(n))
    prep, read = ("RX", "MX") if basis == "X" else ("R", "M")
    # The verified artifacts reset the data first. The two moving-qubit circuits
    # put one probability-bearing operation between consecutive reset targets.
    prepared = set()
    for inst in instructions:
        if inst.name == prep:
            prepared.update(t.value for t in inst.targets_copy())
            if prepared == data_targets:
                break
        elif inst.name != "DEPOLARIZE1":
            break
    checks = [inst for inst in instructions if inst.name in {"M", "MX"}]
    if prepared != data_targets or not checks or checks[-1].name != read or {
        t.value for t in checks[-1].targets_copy()
    } != data_targets:
        raise ValueError(f"Unexpected {code} {basis}-memory data boundaries")
    measurements_per_cycle = 2 if code == "BB144" else 1
    if len(checks) != 1 + measurements_per_cycle * rounds or any(
        len(inst.targets_copy()) != n // measurements_per_cycle for inst in checks[:-1]
    ):
        raise ValueError(f"Circuit measurement groups do not match {rounds} {code} cycles")
    cnots = [(gate, noise) for gate, noise in pairwise(instructions) if gate.name == "CX"]
    if not cnots or any(
        noise.name != "DEPOLARIZE2" or noise.gate_args_copy() != [p]
        or gate.targets_copy() != noise.targets_copy()
        for gate, noise in cnots
    ):
        raise ValueError(f"Circuit CNOT channels do not match p={p} for {code}")


def event_supports(dem: stim.DetectorErrorModel) -> tuple[int, int]:
    """Detect any loss of information from the author's detector-only grouping."""
    seen: dict[tuple[int, ...], tuple[int, tuple[int, ...]]] = {}
    ordinal = 0
    empty = 0
    logical_only = 0
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        detectors: set[int] = set()
        logicals: set[int] = set()
        for target in inst.targets_copy():
            if target.is_relative_detector_id():
                detectors.symmetric_difference_update((target.val,))
            elif target.is_logical_observable_id():
                logicals.symmetric_difference_update((target.val,))
            else:
                raise ValueError(f"Unsupported raw DEM target in error {ordinal}: {target}")
        detector_support = tuple(sorted(detectors))
        logical_support = tuple(sorted(logicals))
        first, old_logicals = seen.setdefault(detector_support, (ordinal, logical_support))
        if old_logicals != logical_support:
            raise ValueError(
                f"Observable conflict at detector support {detector_support}: "
                f"source error {first} has logical support {old_logicals}, "
                f"source error {ordinal} has {logical_support}. "
                "The strict matrix keeps separate columns; the author conversion overwrites "
                "the first logical support and combines both priors."
            )
        if not detectors:
            empty += 1
            logical_only += bool(logicals)
        ordinal += 1
    return empty, logical_only


def compare_conversion(dem, matrix, convert) -> dict:
    reference = convert(dem)
    try:
        empty, logical_only = event_supports(dem)
    except ValueError as error:
        raise ValueError(
            f"{error} Native H and O have {matrix.num_mechanisms} columns, "
            f"and the author conversion has {reference.check_matrix.shape[1]}."
        ) from error
    for label, expected, actual in (
        ("H", reference.check_matrix, matrix.H),
        ("O", reference.observables_matrix, matrix.O),
    ):
        if expected.shape != actual.shape or (expected != actual).nnz:
            raise ValueError(f"Native {label} differs from the published conversion in shape or column order")
    # Compare float64 encodings in the delivered column order.
    if not np.array_equal(reference.priors.view(np.uint64), matrix.priors.view(np.uint64)):
        raise ValueError("Native f64 priors differ from the published conversion")
    return {"empty_detector_support_events": empty, "logical_only_events": logical_only}


def _stage_point(catalog: Catalog, recipe: str, code: str, parameters: dict, output: Path, convert) -> dict:
    request = catalog.resolve(recipe, **parameters)
    artifact = request.artifact
    bundle = catalog.materialize(request)
    catalog.validate(bundle, strict_dem=True)
    if bundle.metadata.provenance["transformations"]:
        raise ValueError("The paper benchmark requires the unmodified author circuit")
    source_sha = sha256(bundle.source_bytes)
    if source_sha != artifact["sha256"] or len(bundle.source_bytes) != artifact["size_bytes"]:
        raise ValueError(f"Source bytes differ from the reviewed author artifact {artifact['id']}")
    original = stim.Circuit(bundle.source_bytes.decode("utf-8"))
    if original != bundle.circuit:
        raise ValueError(f"Canonical circuit differs from the original source for {artifact['id']}")
    verify_physical_circuit(original, code, parameters)

    source = prepare_source(
        SourceSpec("catalog", recipe=recipe, snapshot=SNAPSHOT, parameters=parameters),
        cache_dir=catalog.cache_dir, offline=True,
    )
    metadata = source.record
    n, k, d = CODE_SPECS[code]["nkd"]
    if (metadata["n"], metadata["code_k"], metadata["distance"]) != (n, k, d) or (
        metadata["memory_basis"], metadata["rounds"], metadata["p"]
    ) != (parameters["memory_basis"], parameters["rounds"], parameters["p"]):
        raise ValueError(f"Simulator lost the reviewed physical metadata for {artifact['id']}")
    sampling = prepare_input(source)
    view = prepare_view(source, "xyz", preprocessing=MATRIX_SPEC, sampling_model=sampling)
    matrix = view.matrix_model
    dem = original.detector_error_model()
    if view.raw_dem != str(dem) or view.raw_dem != sampling.raw_dem:
        raise ValueError("Complete view raw DEM differs from the author default Stim conversion")
    if matrix is None or matrix.detector_map != tuple(range(dem.num_detectors)) or (
        view.num_observables != dem.num_observables
    ):
        raise ValueError("Complete detector view dropped or reordered delivered detectors or observables")
    comparisons = compare_conversion(dem, matrix, convert)
    if matrix.num_mechanisms != artifact["metadata"]["paper_num_merged_mechanisms"]:
        raise ValueError(f"Merged mechanism count differs from the manifest for {artifact['id']}")

    member = Path(artifact["id"]) / "lock.json"
    lock = bundle.export(output / member.parent)
    lock_sha = sha256(lock.read_bytes())
    portable = prepare_source(SourceSpec("portable_bundle", lock=lock, lock_sha256=lock_sha), offline=True)
    if portable.source_id != source.source_id or prepare_input(portable) != sampling:
        raise ValueError(f"Offline portable input has different identity for {artifact['id']}")
    manifests = matrix.manifest()
    return {
        "code": code.lower(), **parameters,
        "recipe": recipe,
        "artifact_path": artifact["locator"]["upstream_path"],
        "source_bytes": artifact["size_bytes"],
        "source_sha256": source_sha,
        "circuit_sha256": bundle.metadata.provenance["circuit_sha256"],
        "catalog_request_id": request.request_id,
        "portable_lock": member.as_posix(),
        "portable_lock_sha256": lock_sha,
        "source_id": source.source_id,
        "sampling_model_hash": sampling.model_hash,
        "view_hash": view.model_hash,
        "raw_dem_sha256": matrix.input_dem_sha256,
        "matrix_model_hash": matrix.model_hash,
        "check_matrix_sha256": manifests["check_matrix_sha256"],
        "observable_matrix_sha256": manifests["observable_matrix_sha256"],
        "priors_sha256": manifests["priors_sha256"],
        "h_shape": list(matrix.H.shape),
        "o_shape": list(matrix.O.shape),
        "num_raw_mechanisms": dem.num_errors,
        "num_merged_mechanisms": matrix.num_mechanisms,
        **comparisons,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-source", type=Path, required=True, help="Checkout with the pinned author dem.py")
    parser.add_argument("--cache-dir", type=Path, required=True, help="Ignored catalog cache directory")
    parser.add_argument("--output", type=Path, required=True, help="Ignored portable bundle root")
    parser.add_argument("--offline", action="store_true", help="Require cached author artifacts")
    parser.add_argument("--report", type=Path, help="Optional JSON verification report")
    args = parser.parse_args()
    convert = _paper_conversion(args.upstream_source)
    catalog = Catalog.open(SNAPSHOT, cache_dir=args.cache_dir, offline=args.offline)
    prefetched = catalog.prefetch(source=SOURCE_ID, include_paper_data=False)
    if len(prefetched) != 26:
        raise ValueError(f"Expected 26 verified artifact records; received {len(prefetched)}")
    points = []
    for code, spec in CODE_SPECS.items():
        recipe = spec["recipe"]
        for parameters in catalog.available(recipe):
            point = _stage_point(catalog, recipe, code, parameters, args.output.resolve(), convert)
            points.append(point)
            print(f"Verified {point['portable_lock']}, {point['num_merged_mechanisms']} columns", flush=True)
    if len({point["source_id"] for point in points}) != 26 or len({
        point["sampling_model_hash"] for point in points
    }) != 26:
        raise ValueError("Paper physical sources must have distinct prepared and sampling identities")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_bytes(json_bytes({
            "author_revision": AUTHOR_REVISION,
            "author_manifest_sha256": MANIFEST_SHA256,
            "author_matrix_conversion_sha256": AUTHOR_CONVERSION_SHA256,
            "snapshot_sha256": catalog.snapshot_sha256,
            "preprocessing": MATRIX_SPEC.to_dict(),
            "versions": {name: importlib.metadata.version(name) for name in (
                "numpy", "scipy", "stim", "qec-benchmark-catalog", "qec-decoder-sim",
            )},
            "portable_and_catalog_identity_match": True,
            "paper_ordered_matrices_match_exactly": True,
            "points": points,
        }))
    print(f"Verified and exported all {len(points)} catalog bundles to {args.output.resolve()}")


if __name__ == "__main__":
    main()
