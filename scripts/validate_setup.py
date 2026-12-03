#!/usr/bin/env python3
"""Validate the delivered setup and data; this does not test an implemented decoder."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PIN = "ab548e71034f02f7458d0dd035e20768a6c8b319"
REQUIRED = [
    "README.md", "START_PROMPT.txt", "AGENTS.md", "STATUS.md",
    "docs/algorithm.md", "docs/numerics.md", "docs/parameters.md",
    "docs/python_api.md", "docs/architecture.md", "docs/testing.md",
    "docs/integration_contract.md", "docs/implementation_plan.md",
    "docs/smoke_and_evaluation.md", "docs/cluster_execution.md", "docs/cluster_audit.md",
    "docs/memory_budget.md", "docs/cluster_test_matrix.md", "docs/migration_main.md",
    "UPGRADE_PROMPT.txt", "scripts/plan_cluster.py", "scripts/make_cluster_configs.py",
    "configs/cluster_surface.yaml", "configs/cluster_bb72.yaml", "configs/mero_default.json",
    "configs/upstream_lock.json", "tests/fixtures/provenance.json",
    "tests/fixtures/tiny_golden_cases.json", "tests/fixtures/bb144_graph.npz",
    "tests/fixtures/bb144_shots.npz", "requirements/integration.txt",
]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(verify_delivery: bool, with_simulator: bool) -> dict:
    for name in REQUIRED:
        require((ROOT / name).is_file(), f"Missing required setup file: {name}")
    prompts = sorted((ROOT / "prompts/phases").glob("*.md"))
    require(len(prompts) == 9, "Expected nine phase prompts, 00 through 08")
    require([p.name[:2] for p in prompts] == [f"{i:02d}" for i in range(9)],
            "Phase prompt numbering is incomplete")

    ignored = {".git", ".venv", "venv", "build", "dist", "runs", "external", ".worktrees"}
    text_files = [p for p in ROOT.rglob("*")
                  if p.is_file() and not (set(p.relative_to(ROOT).parts) & ignored)]
    json_count = 0
    for path in text_files:
        if path.suffix == ".json":
            json.loads(path.read_text(encoding="utf-8"))
            json_count += 1
        if path.suffix == ".py":
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    defaults = json.loads((ROOT / "configs/mero_default.json").read_text())
    require(defaults["max_iterations"] == 18060 and defaults["llr_clip"] == 128.0,
            "Frozen cap/clip defaults changed")
    require(defaults["memory"] == {
        "warmup_iterations": 2, "mean_window": 8, "absolute_window": 8,
        "recompute_interval": 8, "prior_coefficient": 0.2,
        "oscillation_coefficient": 0.8, "destination_history_weight": 0.5,
    }, "Frozen memory defaults changed")
    off = defaults["offset"]
    require((off["enabled"], off["first_iteration"], off["period"], off["window"])
            == (True, 61, 6, 6), "Frozen offset timing changed")
    expected_phases = [
        (780, 1.4, .196, .5, .392), (6060, 1.4, .118, .5, .56),
        (None, 2.1755, .1396, .2, 1.75),
    ]
    fields = ("through_iteration", "threshold", "positive_probability", "positive_scale", "negative_scale")
    require([tuple(p[k] for k in fields) for p in off["phases"]] == expected_phases,
            "Frozen phase defaults changed")
    require(defaults["rng_seed"] == 2026120101, "Frozen decoder seed changed")

    lock = json.loads((ROOT / "configs/upstream_lock.json").read_text())
    require(lock["branch"] == "main" and lock["commit"] == PIN,
            "User-selected simulator pin changed; refresh the contract deliberately")
    require(PIN in (ROOT / "requirements/integration.txt").read_text(),
            "Integration requirement disagrees with source lock")
    inventory = json.loads((ROOT / "docs/source_audit/source_inventory.json").read_text())
    require(inventory["commit"] == PIN, "Source audit belongs to a different revision")

    fixtures = ROOT / "tests/fixtures"
    provenance = json.loads((fixtures / "provenance.json").read_text())
    for name, expected in provenance["fixture_sha256"].items():
        require(sha256(fixtures / name) == expected, f"Fixture checksum mismatch: {name}")
    for name in ("bb144_graph.npz", "bb144_shots.npz"):
        with zipfile.ZipFile(fixtures / name) as archive:
            require(archive.testzip() is None, f"Corrupt NumPy archive: {name}")

    toml_count = 0
    try:
        import tomllib
    except ImportError:
        tomllib = None
    if tomllib is not None:
        for path in text_files:
            if path.suffix == ".toml":
                tomllib.loads(path.read_text(encoding="utf-8"))
                toml_count += 1

    native_configs = []
    if with_simulator:
        from qec_decoder_sim.benchmark import ExperimentSpec
        for path in sorted((ROOT / "configs").glob("*.yaml")):
            ExperimentSpec.from_yaml(path)
            native_configs.append(path.name)

    delivery_count = 0
    if verify_delivery:
        checksum_file = ROOT / "SHA256SUMS"
        require(checksum_file.is_file(), "Delivery checksum manifest is missing")
        for line in checksum_file.read_text().splitlines():
            expected, relative = line.split("  ", 1)
            path = (ROOT / relative).resolve()
            require(ROOT == path or ROOT in path.parents, "Unsafe manifest path")
            require(path.is_file() and sha256(path) == expected,
                    f"Delivery file changed: {relative}")
            delivery_count += 1

    return {
        "scope": "setup assets and reference-data integrity; not decoder implementation tests",
        "status": "passed", "phase_prompt_count": len(prompts),
        "json_files_parsed": json_count, "toml_files_parsed": toml_count,
        "fixture_checksums_checked": len(provenance["fixture_sha256"]),
        "npz_archives_crc_checked": 2, "native_configs_parsed": native_configs,
        "delivery_files_checked": delivery_count, "upstream_commit": PIN,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-delivery", action="store_true",
                        help="verify original delivered files before editing them")
    parser.add_argument("--with-simulator", action="store_true",
                        help="also parse YAMLs with the installed pinned native API")
    parser.add_argument("--output", type=Path, help="optional JSON report output")
    args = parser.parse_args()
    try:
        result = validate(args.verify_delivery, args.with_simulator)
    except Exception as exc:
        print(f"Setup validation FAILED: {exc}", file=sys.stderr)
        return 1
    rendered = json.dumps(result, indent=2) + "\n"
    print(rendered, end="")
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
