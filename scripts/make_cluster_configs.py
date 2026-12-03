#!/usr/bin/env python3
"""Prepare bounded independent replica YAMLs; never submit jobs or run decoding."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path


def positive(value: int, name: str, upper: int = 2**63 - 1) -> int:
    if type(value) is not int or not 1 <= value <= upper:
        raise ValueError(f"{name} must be an integer in [1, {upper}]")
    return value


def replica_seed(base_seed: int, replica: int) -> int:
    for name, value in (("base_seed", base_seed), ("replica", replica)):
        if type(value) is not int or not 0 <= value < 2**64:
            raise ValueError(f"{name} must fit uint64")
    payload = base_seed.to_bytes(8, "little") + replica.to_bytes(8, "little")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8,
                                        person=b"MERO-REPLICA-v1").digest(), "little")


def validate_template(template: dict) -> None:
    decoders = template["decoders"]
    if len(decoders) != 1 or decoders[0]["adapter"] != "mero_bp.integrations.qec_decoder_sim:create_decoder":
        raise ValueError("Replica template must contain exactly the MERO native factory")
    experiment = template["experiment"]
    version = template["schema_version"]
    if version == 1:
        if any(len(experiment[key]) != 1 for key in ("distances", "p_values", "modes")):
            raise ValueError("Use exactly one surface distance, physical p and view")
    elif version == 2:
        circuit = experiment["circuit"]
        if circuit["provider"] != "builtin.gong_bb_memory":
            raise ValueError("This setup generator supports the requested Gong BB provider")
        if any(len(circuit["parameters"][key]) != 1 for key in ("codes", "p_values")):
            raise ValueError("Use exactly one BB code and physical p")
        if len(decoders[0]["views"]) != 1:
            raise ValueError("Use exactly one BB view")
    else:
        raise ValueError("Unsupported native schema version")
    if template["storage"].get("save_detectors", False):
        raise ValueError("Detector persistence is not supported by this native schema")


def make_configs(template_path: Path, output_dir: Path, durable_root: Path,
                 total_shots: int, shots_per_replica: int, base_seed: int,
                 first_replica: int = 0) -> Path:
    import yaml
    from qec_decoder_sim.benchmark import ExperimentSpec

    positive(total_shots, "total_shots")
    positive(shots_per_replica, "shots_per_replica")
    template_bytes = template_path.read_bytes()
    # Native parsing rejects unknown fields and duplicate YAML keys before writing.
    ExperimentSpec.from_yaml(template_path)
    template = yaml.safe_load(template_bytes)
    validate_template(template)
    count = (total_shots + shots_per_replica - 1) // shots_per_replica
    # This is a bounded campaign configuration generator, not a million-file writer.
    positive(count, "number of replicas", 10000)
    if type(first_replica) is not int or not 0 <= first_replica <= 2**64 - count:
        raise ValueError("first_replica and final replica index must fit uint64")
    indices = range(first_replica, first_replica + count)
    seeds = [replica_seed(base_seed, i) for i in indices]
    if len(set(seeds)) != count:
        raise ValueError("Replica seed collision; choose a different base seed")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("Use a new or empty configuration directory; existing manifests are immutable")
    durable_root = durable_root.resolve()
    for i in indices:
        if (durable_root / f"replica_{i:05d}").exists():
            raise ValueError("Planned run directory already exists; resume its original manifest instead")
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for ordinal, (i, seed) in enumerate(zip(indices, seeds)):
        n = min(shots_per_replica, total_shots - ordinal * shots_per_replica)
        config = deepcopy(template)
        config["sampling"]["root_seed"] = seed
        config["sampling"]["shots_per_point"] = n
        config["storage"]["path"] = str(durable_root / f"replica_{i:05d}")
        scratch = config["storage"].get("scratch_directory", "auto")
        if scratch != "auto":
            config["storage"]["scratch_directory"] = str((template_path.parent / scratch).resolve())
        ExperimentSpec.from_mapping(config, base_dir=output_dir)
        path = output_dir / f"replica_{i:05d}.yaml"
        content = yaml.safe_dump(config, sort_keys=False).encode()
        path.write_bytes(content)
        records.append({"replica": i, "root_seed": seed, "shots": n,
                        "config": path.name, "config_sha256": hashlib.sha256(content).hexdigest(),
                        "durable_path": config["storage"]["path"]})
    manifest = {"schema_version": 1, "kind": "independent_replicas_not_offset_chunks",
                "template_sha256": hashlib.sha256(template_bytes).hexdigest(),
                "base_seed": base_seed, "first_replica": first_replica,
                "total_shots": total_shots,
                "seed_scheme": "blake2b-8/person=MERO-REPLICA-v1/(base_seed,replica) uint64-LE",
                "decoder_rng_seed": "unchanged; model default unless explicitly overridden",
                "replicas": records}
    target = output_dir / "campaign.json"
    target.write_text(json.dumps(manifest, indent=2) + "\n")
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("template", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--durable-root", type=Path, required=True)
    parser.add_argument("--total-shots", type=int, required=True)
    parser.add_argument("--shots-per-replica", type=int, default=100000)
    parser.add_argument("--base-seed", type=int, default=20261203)
    parser.add_argument("--first-replica", type=int, default=0,
                        help="First unused global replica index for this base seed and physical point")
    args = parser.parse_args()
    print(make_configs(args.template, args.output_dir, args.durable_root,
                       args.total_shots, args.shots_per_replica, args.base_seed,
                       args.first_replica))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
