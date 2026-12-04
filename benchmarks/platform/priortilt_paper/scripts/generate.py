#!/usr/bin/env python3
"""Generate the complete, fixed-shot schema-4 paper campaign roster."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from decimal import Decimal
from itertools import product
from pathlib import Path

import yaml
from mero_bp import MeroBPParameters
from qec_decoder_sim.campaign.spec import load_campaign_spec

BENCHMARK = Path(__file__).resolve().parents[1]
ROOT = BENCHMARK.parents[2]
SNAPSHOT = BENCHMARK / "catalog/snapshot.json"
ROOT_SEED = 2026120402
MAX_SHOTS = 1_000_000
SOURCES = {"memory_x": "X", "memory_z": "Z"}
PREPROCESSING = {
    "input_dem": "raw",
    "merge_policy": "detector_and_observable",
    "observable_conflicts": "error",
}
ADAPTERS = {
    "mero": "mero_bp_matrix",
    "priortilt": "priortilt_matrix",
    "relay": "relay_bp_matrix",
    "beamsearch": "beamsearch_upstream_matrix",
}
# (recipe prefix, n, k, distance, cycles, detectors, mechanisms)
CODES = {
    "bb144": ("bb", 144, 12, 12, 12, 936, 8784),
    "bb70": ("bb", 70, 6, 9, 9, 350, 3850),
    "gb102": ("gb", 102, 22, 9, 9, 510, 6528),
}


def json_text(value):
    return json.dumps(value, indent=2, allow_nan=False) + "\n"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def mero_parameters():
    parameters = load_json(ROOT / "configs/mero_default.json")
    if MeroBPParameters().to_dict() != parameters:
        raise ValueError("Installed MERO defaults differ from the frozen repository profile")
    parameters.pop("schema_version")
    return parameters


def decoder_settings(paper, code, rate, mero):
    tuned = paper["schedules"][code][rate]
    return {
        "mero": (mero, {"policy": "mero-global-shot-v1", "rng_stream_id": "paper-xz-mero-v1"}),
        "priortilt": (
            {
                **paper["prior_tilt_common"],
                "schedule": {key: tuned[key] for key in ("ends", "phases")},
            },
            {"policy": "priortilt-global-shot-v1", "rng_stream_id": "paper-xz-priortilt-v1"},
        ),
        "relay": (
            {**paper["relay_common"], **paper["relay"][code]},
            {"policy": "relay-fixed-per-shot-v1"},
        ),
        "beamsearch": (paper["beam"], {"policy": "deterministic-v1"}),
    }


def render():
    paper = load_json(BENCHMARK / "paper_parameters.json")
    recipes = {recipe["id"]: recipe for recipe in load_json(SNAPSHOT)["recipes"]}
    mero = mero_parameters()
    files = {}
    points = []
    for code, (family, n, k, distance, rounds, detectors, mechanisms) in CODES.items():
        recipe = f"{family}/priortilt-paper/{code}"
        artifacts = recipes[recipe]["artifacts"]
        by_setting = {
            (Decimal(str(art["parameters"]["p"])), art["parameters"]["memory_basis"]): art
            for art in artifacts
        }
        rates = sorted(paper["schedules"][code], key=Decimal)
        if len(by_setting) != len(artifacts) or set(by_setting) != set(
            product(map(Decimal, rates), SOURCES.values())
        ):
            raise ValueError(f"Catalog and schedule selections differ for {code}")
        experiment = f"priortilt_paper_{code}"
        for rate in rates:
            slug = f"p{rate.replace('.', 'p')}"
            config = Path("configs", code, f"{slug}.v4.yaml")
            source_entries, source_roster = [], {}
            for name, basis in SOURCES.items():
                artifact = by_setting[Decimal(rate), basis]
                parameters = artifact["parameters"]
                if parameters != {"memory_basis": basis, "p": float(rate), "rounds": rounds}:
                    raise ValueError(f"Unexpected artifact parameters for {code} at {rate} {basis}")
                source_entries.append(
                    {
                        "id": name,
                        "kind": "catalog",
                        "recipe": recipe,
                        "snapshot": os.path.relpath(SNAPSHOT, BENCHMARK / config.parent),
                        "parameters": parameters,
                    }
                )
                source_roster[name] = {
                    "basis": basis,
                    "recipe": recipe,
                    "sha256": artifact["sha256"],
                    "size_bytes": artifact["size_bytes"],
                    "upstream_path": artifact["locator"]["upstream_path"],
                }
            decoders = [
                {
                    "id": name,
                    "adapter": ADAPTERS[name],
                    "sources": list(SOURCES),
                    "views": ["xyz"],
                    "profile": "defaults",
                    "preprocessing": dict(PREPROCESSING),
                    "parameters": parameters,
                    "randomness": randomness,
                }
                for name, (parameters, randomness) in decoder_settings(
                    paper, code, rate, mero
                ).items()
            ]
            spec = {
                "schema_version": 4,
                "experiment": {"name": experiment},
                "sources": source_entries,
                "decoders": decoders,
                "sampling": {
                    "root_seed": ROOT_SEED,
                    "max_shots": MAX_SHOTS,
                    "confidence_level": 0.95,
                    "error_metric": "logical_mismatch",
                },
                "analysis": {
                    "metrics": {name: "logical_block_survival_per_round" for name in SOURCES},
                    "confidence_level": 0.95,
                    "interval": "clopper_pearson",
                },
            }
            files[config] = (
                "# Generated by scripts/generate.py. Physical X/Z memory, complete detector view.\n"
                + yaml.safe_dump(spec, sort_keys=False)
            )
            points.append(
                {
                    "code": code,
                    "p": rate,
                    "config": config.as_posix(),
                    "dataset": experiment,
                    "code_parameters": [n, k, distance],
                    "rounds": rounds,
                    "detectors": detectors,
                    "observables": k,
                    "merged_mechanisms": mechanisms,
                    "sources": source_roster,
                }
            )
    if len(points) != 13:
        raise ValueError("Expected 13 published code/rate selections")
    files[Path("experiment_manifest.json")] = json_text(
        {
            "schema_version": 1,
            "catalog_snapshot": SNAPSHOT.relative_to(BENCHMARK).as_posix(),
            "catalog_snapshot_file_sha256": hashlib.sha256(SNAPSHOT.read_bytes()).hexdigest(),
            "paper_parameters": "paper_parameters.json",
            "root_seed": ROOT_SEED,
            "max_shots": MAX_SHOTS,
            "cases": ADAPTERS,
            "budgets": {
                "mero": 18060,
                "priortilt": 18060,
                "relay": 18080,
                "beamsearch_branch": 340,
            },
            "points": points,
        }
    )
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate without writing files")
    args = parser.parse_args()
    files = render()
    if args.check:
        expected = {path for path in files if path.suffix == ".yaml"}
        actual = {p.relative_to(BENCHMARK) for p in (BENCHMARK / "configs").rglob("*.yaml")}
        if actual != expected:
            raise ValueError(f"Unexpected config inventory: {sorted(expected ^ actual)}")
    for path, content in files.items():
        target = BENCHMARK / path
        if args.check:
            if target.read_text(encoding="utf-8") != content:
                raise ValueError(f"Generated file differs: {path}")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        if path.suffix == ".yaml":
            load_campaign_spec(target)
    print("Verified 13 schema-4 configs, 26 physical points and 104 decoder cases")


if __name__ == "__main__":
    main()
