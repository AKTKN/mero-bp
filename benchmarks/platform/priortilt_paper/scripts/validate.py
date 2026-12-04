#!/usr/bin/env python3
"""Prepare both offline input routes and audit the complete native campaign roster."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import yaml
from generate import ADAPTERS, BENCHMARK, PREPROCESSING, ROOT, ROOT_SEED, json_text, load_json
from qec_decoder_sim.campaign import (
    load_campaign_lock,
    load_runtime_profile,
    preflight_campaign,
    prepare_campaign,
)
from qec_decoder_sim.campaign.spec import load_campaign_spec
from qec_decoder_sim.decoder_api import derive_mero_seed
from qec_decoder_sim.decoders.adapters.priortilt import derive_priortilt_seed
from qec_decoder_sim.inputs import load_input, prepare_source


def need(condition, message):
    if not condition:
        raise ValueError(message)


def audit_point(plan, point, entry, comparison, decoders):
    source = load_input(plan.path.parent / point["input"]["path"])
    n, k, distance = entry["code_parameters"]
    record = source.record
    need(
        (
            record["n"],
            record["code_k"],
            record["distance"],
            record["rounds"],
            record["p"],
            record["memory_basis"],
        )
        == (n, k, distance, entry["rounds"], float(entry["p"]), comparison["memory_basis"]),
        "Prepared source disagrees with physical roster",
    )
    need(
        point["source_id"] == comparison["source_id"]
        and point["sampling"]["model_hash"] == comparison["sampling_model_hash"]
        and point["sampling"]["artifact"]["sha256"] == comparison["raw_dem_sha256"]
        and point["sampling_identity"]["root_seed"] == ROOT_SEED
        and point["sampling_identity"]["block_size"] == 256,
        "Prepared sampling differs from audited source/model",
    )
    need(
        (point["sampling"]["num_detectors"], point["sampling"]["num_observables"])
        == (entry["detectors"], entry["observables"]),
        "Wrong sampling dimensions",
    )
    need(
        [case["record"]["decoder"] for case in point["cases"]] == list(ADAPTERS),
        "Prepared case inventory differs from the four intended engines",
    )
    need(
        [entry["detectors"], entry["merged_mechanisms"]] == comparison["h_shape"]
        and [entry["observables"], entry["merged_mechanisms"]] == comparison["o_shape"],
        "Wrong audited matrix dimensions",
    )
    audited = []
    for case in point["cases"]:
        science = case["record"]
        decoder = science["decoder"]
        resolved = case["resolved"]
        requested = case["requested"]
        view = science["view"]
        rng = resolved["randomness"]
        need(
            resolved["adapter"] == ADAPTERS[decoder]
            and science["mode"] == "xyz"
            and view["model_hash"] == comparison["view_hash"]
            and view["matrix_model_hash"] == comparison["matrix_model_hash"]
            and view["preprocessing"] == {"version": 1, **PREPROCESSING}
            and view["raw_dem_sha256"] == comparison["raw_dem_sha256"],
            f"View or matrix identity differs for {decoder}",
        )
        detector_map = load_json(plan.path.parent / case["files"]["detector_map.json"]["path"])
        weight = load_json(plan.path.parent / case["files"]["weight.json"]["path"])
        need(
            detector_map == list(range(entry["detectors"]))
            and weight["detector_map"] == detector_map,
            f"Incomplete or reordered detector stream for {decoder}",
        )
        need(
            all(
                weight[name] == comparison[name]
                for name in (
                    "check_matrix_sha256",
                    "observable_matrix_sha256",
                    "priors_sha256",
                )
            )
            and weight["num_mechanisms"] == entry["merged_mechanisms"],
            f"H/O/priors differ from the ordered paper matrices for {decoder}",
        )
        need(
            science["descriptor"]["correction_weight"]["model_hash"]
            == comparison["matrix_model_hash"]
            and case["resources"]["threads"] == 1,
            f"Matrix scoring or thread policy differs for {decoder}",
        )
        reference = decoders[decoder]
        need(
            requested["parameters"] == reference["parameters"]
            and requested["randomness"] == reference["randomness"]
            and rng["policy"] == requested["randomness"]["policy"],
            f"Wrong requested parameters for {decoder}",
        )
        parameters = dict(requested["parameters"])
        if decoder in ("mero", "priortilt"):
            seed_key = "rng_seed" if decoder == "mero" else "seed"
            derive = derive_mero_seed if decoder == "mero" else derive_priortilt_seed
            seed = parameters[seed_key]
            stream = requested["randomness"]["rng_stream_id"]
            parameters[seed_key] = effective = derive(seed, point["sample_set_id"], stream)
            need(
                (rng["requested_seed"], rng["effective_seed"], rng["rng_stream_id"])
                == (seed, effective, stream)
                and resolved["sample_set_id"] == point["sample_set_id"],
                f"Wrong global-shot RNG policy for {decoder}",
            )
        if decoder == "mero":
            parameters["schema_version"] = load_json(ROOT / "configs/mero_default.json")[
                "schema_version"
            ]
        if decoder == "relay":
            need(
                rng["effective_seed"] == rng["requested_seed"] == parameters["seed"],
                "Wrong Relay seed",
            )
        if decoder == "beamsearch":
            parameters["native_lifecycle"] = "isolated-fresh-instance-per-shot-v1"
        need(resolved["parameters"] == parameters, f"Unexpected resolved parameters for {decoder}")
        audited.append(
            {
                "decoder": decoder,
                "adapter": resolved["adapter"],
                "decoder_case_id": science["decoder_case_id"],
                "requested_parameters": requested["parameters"],
                "resolved_parameters": resolved["parameters"],
                "randomness": rng,
                "metadata_roles": science["descriptor"]["metadata_roles"],
                "iteration_units": science["descriptor"]["iteration_units"],
                "native_resource_estimate": case["resources"],
            }
        )
    seeds = {
        case["randomness"]["effective_seed"]
        for case in audited
        if case["decoder"] in ("mero", "priortilt")
    }
    need(len(seeds) == 2, "MERO and PriorTilt must have distinct effective seeds")
    return {
        "code": entry["code"],
        "p": entry["p"],
        "memory_basis": comparison["memory_basis"],
        "rounds": entry["rounds"],
        "source_id": source.source_id,
        "physical_point_id": point["physical_point_id"],
        "sample_set_id": point["sample_set_id"],
        "point_store_id": point["point_store_id"],
        "matrix_model_hash": comparison["matrix_model_hash"],
        "cases": audited,
    }


def prepare_or_open(config, path):
    if not path.exists():
        return prepare_campaign(config, output=path, offline=True)
    plan = load_campaign_lock(path)
    sources = load_campaign_spec(config).sources
    for selection, point in zip(sources, plan.points, strict=True):
        current = prepare_source(selection.spec, offline=True)
        need(
            current.source_id == point["source_id"],
            f"Current input differs from reused lock {path}",
        )
    return plan


def write_runtime(path, storage, cpus, memory_limit):
    runtime = {
        "schema_version": 1,
        "execution": {"cpus": cpus, "memory_limit": memory_limit, "tuning": "auto"},
        "storage": {"path": str(storage), "checkpoint": "5m"},
        "logging": {"level": "summary"},
    }
    path.write_text(yaml.safe_dump(runtime, sort_keys=False), encoding="utf-8")
    return load_runtime_profile(path)


def report_campaign(args):
    manifest = load_json(BENCHMARK / "experiment_manifest.json")
    matrix_audit = load_json(args.matrix_audit)
    need(
        matrix_audit["portable_and_catalog_identity_match"]
        and matrix_audit["paper_ordered_matrices_match_exactly"],
        "Missing strict paper matrix audit",
    )
    audits = {(row["code"], row["p"], row["memory_basis"]): row for row in matrix_audit["points"]}
    os.environ["QEC_BENCHMARK_CATALOG_CACHE"] = str(args.cache.resolve())
    args.work.mkdir(parents=True, exist_ok=True)
    work = args.work.resolve()
    report = []
    paths = {}
    selected = [entry for entry in manifest["points"] if args.code in (None, entry["code"])]
    for entry in selected:
        code, rate = entry["code"], float(entry["p"])
        config = BENCHMARK / entry["config"]
        spec = load_campaign_spec(config)
        raw = yaml.safe_load(config.read_bytes())
        decoders = {decoder["id"]: decoder for decoder in raw["decoders"]}
        arena = work / code / config.name.removesuffix(".v4.yaml")
        plan = prepare_or_open(config, arena / "catalog/benchmark.lock.json")
        need(
            plan.name == spec.name == entry["dataset"]
            and plan.root_seed == spec.root_seed == ROOT_SEED
            and plan.policy == spec.policy
            and spec.policy.max_shots == manifest["max_shots"]
            and spec.policy.max_errors is None
            and spec.policy.target_relative_ci_half_width is None,
            "Wrong collection or fixed-shot policy in the campaign",
        )
        need(
            [point["source"] for point in plan.points] == ["memory_x", "memory_z"],
            "Wrong campaign bases",
        )
        raw["sources"] = [
            {
                "id": name,
                "kind": "portable_bundle",
                "lock": str(
                    args.portable.resolve() / audits[code, rate, source["basis"]]["portable_lock"]
                ),
                "lock_sha256": audits[code, rate, source["basis"]]["portable_lock_sha256"],
            }
            for name, source in entry["sources"].items()
        ]
        portable = prepare_or_open(raw, arena / "portable/benchmark.lock.json")
        need(
            plan.points == portable.points,
            f"Offline portable cases or sample identities changed for {config}",
        )
        if code == "bb144" and rate == 0.003:
            relocated = arena / "relocated portable campaign"
            if not relocated.exists():
                shutil.copytree(portable.path.parent, relocated)
            relocated_plan = load_campaign_lock(relocated / portable.path.name)
            need(
                relocated_plan.sha256 == plan.sha256 and relocated_plan.points == plan.points,
                "Relocating the entire prepared lock changed its scientific identities",
            )
        runtime = write_runtime(
            arena / "runtime.local.yaml", work / "preflight-only" / code, 2, args.memory_limit
        )
        preflight = preflight_campaign(plan, runtime=runtime)
        (arena / "preflight.json").write_text(json_text(preflight), encoding="utf-8")
        for point, resource_record in zip(plan.points, preflight["points"], strict=True):
            basis = entry["sources"][point["source"]]["basis"]
            evidence = audits[code, rate, basis]
            need(
                evidence["source_sha256"] == entry["sources"][point["source"]]["sha256"],
                "Audited raw source differs from the reviewed artifact",
            )
            checked = audit_point(plan, point, entry, evidence, decoders)
            need(
                resource_record["point_store_id"] == point["point_store_id"]
                and resource_record["max_additional_decoder_rows"] == 4 * manifest["max_shots"],
                "Native preflight did not resolve four fixed-shot cases on the canonical point",
            )
            checked["native_planning_storage_bytes"] = resource_record["planning_storage_bytes"]
            checked["runtime_path"] = Path(resource_record["path"]).relative_to(work).as_posix()
            report.append(checked)
        paths.setdefault(code, set()).add(runtime.storage.path)
        print(
            f"{entry['code']} {entry['p']}: two shared models, eight cases, both offline inputs",
            flush=True,
        )
    count = 2 * len(selected)
    need(
        len(report) == count and all(len(v) == 1 for v in paths.values()),
        "Incorrect code-level dataset grouping",
    )
    for field in ("source_id", "physical_point_id", "sample_set_id", "point_store_id"):
        need(len({point[field] for point in report}) == count, f"Physical sources share a {field}")
    need(
        len({case["decoder_case_id"] for point in report for case in point["cases"]}) == 4 * count,
        "Prepared roster does not contain distinct case identities",
    )
    return {
        "schema_version": 1,
        "root_seed": ROOT_SEED,
        "native_preflight_points": count,
        "portable_campaigns_match_catalog": True,
        "relocated_prepared_lock_matches": args.code in (None, "bb144"),
        "default_shots_per_physical_point": manifest["max_shots"],
        "native_planning_storage_bytes_total": sum(
            row["native_planning_storage_bytes"] for row in report
        ),
        "points": report,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--portable", type=Path, required=True)
    parser.add_argument(
        "--matrix-audit",
        type=Path,
        default=BENCHMARK / "catalog/matrix_audit.json",
        help="Receipt from catalog/stage.py for the current installation",
    )
    parser.add_argument("--code", choices=("bb144", "bb70", "gb102"), help="Audit one code")
    parser.add_argument(
        "--memory-limit", default="2GiB", help="Local native preflight memory limit"
    )
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = report_campaign(args)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json_text(report), encoding="utf-8")


if __name__ == "__main__":
    main()
