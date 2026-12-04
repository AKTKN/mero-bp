"""Render deployment paths and verify the fixed-size BB72 pilot with the public reader."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

ADAPTERS = {
    "mero_bp_matrix",
    "relay_bp_matrix",
    "priortilt_matrix",
    "beamsearch_matrix",
    "tesseract_matrix",
}


def serialized(value: object) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()


def write_once(path: Path, value: object) -> None:
    payload = serialized(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as stream:
        stream.write(payload)
        stream.flush()
        try:
            path.hardlink_to(stream.name)
        except FileExistsError:
            if path.read_bytes() != payload:
                raise ValueError(f"Prepared file differs: {path}")


def render(args: argparse.Namespace) -> None:
    import yaml

    campaign = yaml.safe_load(args.campaign.read_text())
    source = {
        "id": "bb",
        "kind": "catalog",
        "recipe": "bb/bravyi/gong-uniform-all-detectors",
        "parameters": {"code_instance": "bb72", "rounds": 6, "memory_basis": "Z", "p": 0.003},
    }
    if campaign["sources"] != [source]:
        raise ValueError("The bundled source must match the staged Gong BB72 Z-memory point")
    if (
        campaign["sampling"]["max_shots"] != 64
        or {entry["adapter"] for entry in campaign["decoders"]} != ADAPTERS
        or any(entry["views"] != ["z_only"] for entry in campaign["decoders"])
    ):
        raise ValueError("The bundled pilot must select all five Z-only cases and 64 shots")
    campaign["sources"] = [
        {
            "id": source["id"],
            "kind": "portable_bundle",
            "lock": str(args.source_lock),
            "lock_sha256": hashlib.sha256(args.source_lock.read_bytes()).hexdigest(),
        }
    ]
    write_once(args.run / "configs/campaign.yaml", campaign)

    profiles = (("pilot", args.pilot_cpus), ("resume", args.resume_cpus), ("fresh", args.pilot_cpus))
    for stage, cpus in profiles:
        scheduler = {
            "kind": "pbs",
            "cpus_per_node": cpus,
            "memory": args.memory,
            "walltime": args.walltime,
            "environment": {
                "kind": "python",
                "executable": str(args.python),
                "receipt": str(args.receipt),
            },
        }
        if args.queue:
            scheduler["queue"] = args.queue
        dataset = "fresh" if stage == "fresh" else "continued"
        runtime = {
            "schema_version": 1,
            "execution": {"cpus": cpus, "memory_limit": "auto", "tuning": "auto"},
            "storage": {
                "path": str(args.run / f"datasets/{dataset}"),
                "scratch": args.scratch or "auto",
                "checkpoint": "auto",
                "compaction": "auto",
            },
            "logging": {"level": "summary"},
            "scheduler": scheduler,
        }
        write_once(args.run / f"configs/runtime.{stage}.yaml", runtime)


def scientific_rows(dataset_path: Path, shots: int) -> tuple[dict, dict]:
    from qec_decoder_sim.benchmark import open_dataset

    dataset = open_dataset(dataset_path)
    summary = dataset.verify(rows_per_batch=64).to_pylist()
    if (
        len(summary) != len(ADAPTERS)
        or {row["adapter"] for row in summary} != ADAPTERS
        or any(row["shots"] != shots or row["mode"] != "z_only" for row in summary)
        or len({row["sample_set_id"] for row in summary}) != 1
    ):
        raise ValueError(f"Expected five paired Z-only cases with {shots} verified shots")
    rows, seen, physical_truth = {}, {}, {}
    for row in dataset.iter_shots(rows_per_batch=64):
        key = (
            row.physical_point_id,
            row.point_store_id,
            row.sample_set_id,
            row.decoder_case_id,
            row.shot_id,
        )
        if key in rows:
            raise ValueError(f"Duplicate shot: {key}")
        actual = row.actual_obs_value.tolist()
        if physical_truth.setdefault(row.shot_id, actual) != actual:
            raise ValueError(f"Different truth across cases at shot {row.shot_id}")
        rows[key] = {
            "actual": actual,
            "predicted": row.estimated_obs_value.tolist(),
            "correction_weight": row.correction_weight,
            "metadata": {name: column.tolist() for name, column in row.metadata.items()},
        }
        seen.setdefault(row.decoder_case_id, set()).add(row.shot_id)
    if set(seen) != {case["decoder_case_id"] for case in summary} or any(
        ids != set(range(shots)) for ids in seen.values()
    ):
        raise ValueError("Shot IDs do not cover the expected prefix in every case")
    return rows, {"cases": len(summary), "rows": len(rows), "shots": shots}


def rows_digest(rows: dict) -> str:
    return hashlib.sha256(serialized(sorted(rows.items()))).hexdigest()


def verify(args: argparse.Namespace) -> None:
    output = args.run / "verification"
    prefix_path = output / "prefix.json"
    continued = args.run / "datasets/continued"
    if args.action == "verify-pilot":
        rows, result = scientific_rows(continued, 64)
        result["science_sha256"] = rows_digest(rows)
        output_path = prefix_path
    else:
        first = json.loads(prefix_path.read_bytes())
        rows, result = scientific_rows(continued, 128)
        prefix = {key: row for key, row in rows.items() if key[-1] < 64}
        if rows_digest(prefix) != first["science_sha256"]:
            raise ValueError("The verified 64-shot prefix changed after resume")
        fresh, _ = scientific_rows(args.run / "datasets/fresh", 128)
        result["science_sha256"] = rows_digest(rows)
        if result["science_sha256"] != rows_digest(fresh):
            raise ValueError("Resumed and fresh scientific rows differ")
        result["prefix_sha256"] = first["science_sha256"]
        output_path = output / "final.json"
    write_once(output_path, result)
    print(serialized(result).decode(), end="")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    site = actions.add_parser("render")
    for name in ("campaign", "source_lock", "run", "python", "receipt"):
        site.add_argument(name, type=Path)
    site.add_argument("scratch")
    site.add_argument("pilot_cpus", type=int)
    site.add_argument("resume_cpus", type=int)
    site.add_argument("memory")
    site.add_argument("walltime")
    site.add_argument("queue")
    site.set_defaults(function=render)
    for name in ("verify-pilot", "verify"):
        action = actions.add_parser(name)
        action.add_argument("run", type=Path)
        action.set_defaults(function=verify)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
