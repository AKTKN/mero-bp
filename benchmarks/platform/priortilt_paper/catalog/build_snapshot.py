"""Generate the fixed-artifact catalog snapshot from the pinned author manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path, PurePosixPath
from urllib.parse import quote

from qec_benchmark_catalog.validation import validate_catalog

SNAPSHOT = Path(__file__).with_name("snapshot.json")
AUTHOR_REVISION = "8eefd37d694b5942fe60ec6d5c82ce97f3d2a450"
AUTHOR_REPOSITORY = "https://github.com/ionq-publications/PriorTiltDecoder"
AUTHOR_TREE = f"{AUTHOR_REPOSITORY}/blob/{AUTHOR_REVISION}"
AUTHOR_RAW = f"https://raw.githubusercontent.com/ionq-publications/PriorTiltDecoder/{AUTHOR_REVISION}"
MANIFEST = "StimCircuit/manifest.json"
MANIFEST_SHA256 = "9ce7a3c5ed57a8d41b7273705d7d25757bc03d72243cb49ae4815d9dea059647"
LICENSE_ID = "CC-BY-NC-SA-4.0"
SOURCE_ID = "ionq-priortilt-paper"

CODE_SPECS = {
    "BB144": {
        "recipe": "bb/priortilt-paper/bb144",
        "family": "bb",
        "nkd": (144, 12, 12),
        "counts": (288, 936, 12, 8784),
        "rates": (0.001, 0.002, 0.003, 0.004, 0.005),
        "extraction": "bravyi-bb-uniform-memory",
    },
    "BB70": {
        "recipe": "bb/priortilt-paper/bb70",
        "family": "bb",
        "nkd": (70, 6, 9),
        "counts": (140, 350, 6, 3850),
        "rates": (0.0005, 0.0008, 0.001, 0.002),
        "extraction": "tripier-moving-qubit-memory",
    },
    "GB102": {
        "recipe": "gb/priortilt-paper/gb102",
        "family": "generalized_bicycle",
        "nkd": (102, 22, 9),
        "counts": (204, 510, 22, 6528),
        "rates": (0.0005, 0.0008, 0.001, 0.002),
        "extraction": "tripier-moving-qubit-memory",
    },
}

PAPER_REFERENCE = {
    "id": "ye-delfosse-priortilt-v1",
    "title": "PriorTilt: Decoding quantum LDPC codes with sparse perturbations of belief propagation priors",
    "url": "https://arxiv.org/abs/2611.13373v1",
    "relation": "benchmark_protocol",
}
MANIFEST_REFERENCE = {
    "id": "priortilt-stim-manifest",
    "title": "PriorTilt author circuit manifest",
    "url": f"{AUTHOR_TREE}/{MANIFEST}",
    "relation": "fixed_artifact_inventory",
}
PROTOCOLS = {
    "bravyi-bb-uniform-memory": {
        "reference": {
            "id": "bravyi-et-al-bb-memory",
            "url": "https://arxiv.org/abs/2308.07915",
            "relation": "circuit_protocol_and_noise",
        },
        "definition": "Bravyi et al. uniform circuit-level noise as embedded by the PriorTilt authors.",
    },
    "tripier-moving-qubit-memory": {
        "reference": {
            "id": "tripier-et-al-walking-cat",
            "url": "https://arxiv.org/abs/2604.19481",
            "relation": "circuit_protocol_and_noise",
        },
        "definition": "Tripier et al. moving-qubit circuit-level noise with qubit loss and leakage omitted.",
    },
}


def rate_label(p: float) -> str:
    return f"p{p}".replace(".", "p")


def json_bytes(record: dict) -> bytes:
    return (json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def author_bytes(checkout: Path, path: str) -> bytes:
    """Read a pinned Git object independent of working-tree edits or newline settings."""
    return subprocess.check_output(["git", "-C", str(checkout), "show", f"{AUTHOR_REVISION}:{path}"])


def _manifest_entries(checkout: Path) -> list[dict]:
    data = author_bytes(checkout, MANIFEST)
    if hashlib.sha256(data).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Pinned author manifest SHA-256 differs from the reviewed digest")
    entries = json.loads(data)
    standard = [row for row in entries if row["basis"] in {"x", "z"}]
    other = {(row["code"], row["p"], row["basis"]) for row in entries if row not in standard}
    if len(entries) != 28 or other != {("BB144", 0.003, "xyz_x"), ("BB144", 0.003, "xyz_z")}:
        raise ValueError("The manifest must contain only the reviewed standard grid and two XYZ entries")
    expected = {
        (code, p, basis)
        for code, spec in CODE_SPECS.items()
        for p in spec["rates"]
        for basis in ("x", "z")
    }
    actual = {(row["code"], row["p"], row["basis"]) for row in standard}
    if actual != expected or len(standard) != len(expected):
        raise ValueError("The manifest does not supply exactly one X and Z artifact for every paper point")
    return sorted(standard, key=lambda row: (row["code"], row["p"], row["basis"]))


def _artifact(checkout: Path, entry: dict) -> dict:
    code, p, basis = (entry[key] for key in ("code", "p", "basis"))
    spec = CODE_SPECS[code]
    counts = ("num_qubits", "num_detectors", "num_observables", "num_error_mechanisms")
    rounds = spec["nkd"][2]
    if tuple(entry[k] for k in ("n", "k", "d")) != spec["nkd"] or entry["syndrome_rounds"] != rounds:
        raise ValueError(f"Unexpected code or extraction cycles for {entry['file']}")
    if tuple(entry[k] for k in counts) != spec["counts"]:
        raise ValueError(f"Unexpected structure counts for {entry['file']}")
    manifest_name = PurePosixPath(entry["file"])
    if len(manifest_name.parts) != 1 or manifest_name.suffix != ".stim":
        raise ValueError(f"Invalid artifact path in author manifest: {manifest_name}")
    path = f"StimCircuit/{manifest_name}"
    payload = author_bytes(checkout, path)
    digest = hashlib.sha256(payload).hexdigest()
    if digest != entry["sha256"]:
        raise ValueError(f"Original bytes disagree with the author manifest for {path}")
    return {
        "id": f"{code.lower()}/{rate_label(p)}/memory_{basis}",
        "parameters": {"memory_basis": basis.upper(), "rounds": rounds, "p": p},
        "format": "stim",
        "locator": {"upstream_path": path, "url": f"{AUTHOR_RAW}/{quote(path)}"},
        "sha256": digest,
        "source_blob_sha1": hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest(),
        "size_bytes": len(payload),
        "license": LICENSE_ID,
        "redistribution": "remote_only",
        "metadata": {
            "structure": {key: entry[key] for key in counts[:3]},
            "paper_num_merged_mechanisms": entry["num_error_mechanisms"],
        },
    }


def _recipe(code: str, spec: dict, artifacts: list[dict]) -> dict:
    n, k, d = spec["nkd"]
    protocol = PROTOCOLS[spec["extraction"]]
    parameters = [artifact["parameters"] for artifact in artifacts]
    return {
        "id": spec["recipe"],
        "revision": "1",
        "title": f"PriorTilt paper {code} standard X/Z memory circuits",
        "description": "Published, already noisy single-basis detector circuits for the main PriorTilt figure.",
        "family": spec["family"],
        "extraction": spec["extraction"],
        "source_id": SOURCE_ID,
        "kind": "artifact",
        "code": {"construction_id": f"priortilt-paper-{code.lower()}", "n": n, "k": k, "d": d},
        "experiment": {
            "kind": "memory",
            "round_unit": "syndrome_extraction_cycle",
            "boundary_protocol": "Published memory-basis preparation, extraction and data readout.",
            "detector_stream": "complete delivered single-basis stream",
        },
        "noise": {
            "id": spec["extraction"],
            "level": "circuit",
            "definition": protocol["definition"],
            "p_definition": "CNOT error-rate parameter p_CNOT in the author source",
        },
        "parameter_schema": {
            "type": "object",
            "properties": {"memory_basis": {"type": "string", "enum": ["X", "Z"]},
                           "rounds": {"type": "integer", "const": d},
                           "p": {"type": "number", "enum": list(spec["rates"])}},
            "required": ["memory_basis", "rounds", "p"],
            "additionalProperties": False,
            "oneOf": [{"properties": {k: {"const": v} for k, v in value.items()}} for value in parameters],
        },
        "artifacts": artifacts,
        "validation_profile": "strict_raw_dem",
        "paper_protocol_status": "published_circuit",
        "transformations": [],
        "references": [PAPER_REFERENCE, MANIFEST_REFERENCE, protocol["reference"]],
    }


def build_snapshot(checkout: Path) -> dict:
    artifacts: dict[str, list[dict]] = {code: [] for code in CODE_SPECS}
    for row in _manifest_entries(checkout):
        artifacts[row["code"]].append(_artifact(checkout, row))
    if len({item["sha256"] for rows in artifacts.values() for item in rows}) != 26:
        raise ValueError("Every selected circuit must have distinct original bytes")
    document = {
        "schema_version": "0.2.0",
        "catalog_id": "qec-benchmark-catalog",
        "snapshot_id": "mero-priortilt-paper-xz-v1",
        "release_version": "0.0.1",
        "created": "2026-12-04",
        "description": "Remote author artifacts for the three standard X/Z PriorTilt paper code families.",
        "sources": [{
            "id": SOURCE_ID,
            "name": "Min Ye and Nicolas Delfosse, IonQ PriorTiltDecoder",
            "url": AUTHOR_REPOSITORY,
            "revision": AUTHOR_REVISION,
            "revision_kind": "git_commit",
            "license": LICENSE_ID,
            "license_file": f"{AUTHOR_TREE}/LICENSE",
            "provenance_notes": "Copyright (c) 2026 IonQ, Inc. Original published circuit bytes at the pinned revision.",
            "entrypoints": [MANIFEST, "priortilt/dem.py"],
            "references": [PAPER_REFERENCE, MANIFEST_REFERENCE],
            "extensions": {"manifest_sha256": MANIFEST_SHA256},
        }],
        "recipes": [_recipe(code, spec, artifacts[code]) for code, spec in CODE_SPECS.items()],
        "notes": ["The two dedicated BB144 XYZ circuits are excluded.",
                  "Use the source manifest paths and preserve the published circuit bytes.",
                  "No detector-level basis annotations or unpublished construction data are inferred."],
        "paper_data": [],
    }
    validate_catalog(document)
    return document


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-source", required=True, type=Path)
    parser.add_argument("--check", action="store_true", help="Compare against the checked-in snapshot")
    args = parser.parse_args()
    generated = json_bytes(build_snapshot(args.upstream_source))
    if args.check:
        if SNAPSHOT.read_bytes() != generated:
            raise SystemExit(f"Snapshot differs from deterministic generation: {SNAPSHOT}")
    else:
        SNAPSHOT.write_bytes(generated)
    print(f"{SNAPSHOT}: 26 published circuits, SHA-256 {hashlib.sha256(generated).hexdigest()}")


if __name__ == "__main__":
    main()
