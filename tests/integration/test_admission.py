"""Verify production admission with a disposable native MERO preflight."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from yaml import safe_dump, safe_load

pytest.importorskip("qec_decoder_sim.benchmark.api")

import mero_bp.benchmark.run as launcher
from qec_decoder_sim.benchmark import ExperimentSpec

ROOT = Path(__file__).resolve().parents[2]
MIB = 1024**2
pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def native_preparation(tmp_path_factory):
    directory = tmp_path_factory.mktemp("admission")
    scratch = directory / "scratch"
    scratch.mkdir()
    data = safe_load((ROOT / "configs" / "cluster_surface.yaml").read_text())
    data["sampling"]["shots_per_point"] = 16
    data["execution"] = {
        "cpus": 1,
        "memory_limit": "512MiB",
        "tuning": {"task_shots": 8, "decoder_microbatch_shots": 2, "max_in_flight_tasks": 2},
    }
    data["storage"]["path"] = str(directory / "durable")
    data["storage"]["scratch_directory"] = str(scratch)
    data["storage"]["tuning"] = {
        "writer_buffer_bytes": "2MiB",
        "row_group_bytes": "1MiB",
        "segment_bytes": "2MiB",
    }
    config = directory / "one-point.yaml"
    config.write_text(safe_dump(data))
    spec = ExperimentSpec.from_yaml(config)
    with launcher._workspace_cap(8 * MIB):
        report = launcher._disposable_preflight(config, spec, None, identify=True)
    (policy,) = report["point_policies"].values()
    (case,) = policy["task_profiles"]
    # Exercise admission arithmetic with explicit RSS inputs and the actual native model identity.
    profile = {
        "schema_version": 1,
        "memory_measured": True,
        "measurement_identity": report["measurement_identity"],
        "allocation_bytes": 1024 * MIB,
        "headroom_fraction": 0.2,
        "requested_cpus": 1,
        "constructor_peak_bytes": 128 * MIB,
        "worker_peak_bytes": 160 * MIB,
        "coordinator_peak_bytes": 224 * MIB,
        "writer_buffer_bytes": 2 * MIB,
        "native_result_pool_bytes": policy["result_bytes"],
        "tmpfs_reserve_bytes": 0,
        "other_reserve_bytes": 32 * MIB,
        "task_shots": 8,
        "decoder_microbatch_shots": 2,
        "max_in_flight_tasks": 2,
        "num_observables": 1,
        "shots_per_run": 16,
        "estimated_writer_row_bytes": case["writer_row_bytes"],
        "segment_bytes": 2 * MIB,
        "row_group_bytes": MIB,
        "artifact_and_log_reserve_bytes": 4 * MIB,
        "compaction": False,
        "max_workspace_bytes": 8 * MIB,
    }
    return config, spec, report, profile


@pytest.fixture
def discovered(monkeypatch):
    sources = SimpleNamespace(cpu_limit=1, memory_limit=2 * 1024 * MIB)
    monkeypatch.setattr(launcher, "discover_resources", lambda: sources)
    return sources


def test_real_preflight_fits_matching_profile(native_preparation, discovered):
    _, spec, report, profile = native_preparation
    admission = launcher._admit(spec, profile)
    launcher._verify_preflight(report, profile)
    assert admission["resident_envelope_bytes"] <= admission["usable_bytes"]
    assert 0 < report["measurement_identity"]["owned_workspace_bytes"] <= 8 * MIB
    assert report["measurement_identity"]["dimensions"]["K"] == 1
    assert report["expected_decoder_rows"] == 16
    assert not spec.storage.path.exists()


def test_admission_rejects_oversubscribed_cpu_and_memory(native_preparation, discovered):
    _, spec, _, profile = native_preparation
    two_cpus = replace(spec, execution=replace(spec.execution, cpus=2))
    with pytest.raises(ValueError, match="Requested 2 CPUs.*allocation has 1"):
        launcher._admit(two_cpus, {**profile, "requested_cpus": 2})
    with pytest.raises(ValueError, match="discovered .* bytes available"):
        launcher._admit(spec, {**profile, "allocation_bytes": 3 * 1024 * MIB})
    with pytest.raises(ValueError, match="Resident envelope requires .* budget with reserve"):
        launcher._admit(spec, {**profile, "coordinator_peak_bytes": 950 * MIB})


def test_admission_rejects_unmeasured_mismatched_or_multicase(native_preparation, discovered):
    _, spec, report, profile = native_preparation
    with pytest.raises(ValueError, match="requires measured memory"):
        launcher._admit(spec, {**profile, "memory_measured": False})
    all_points = ExperimentSpec.from_yaml(ROOT / "configs" / "smoke_surface_minimal.yaml")
    for invalid in (replace(spec, points=all_points.points), replace(spec, cases=all_points.cases)):
        with pytest.raises(ValueError, match="one physical point and one MERO decoder/view"):
            launcher._admit(invalid, profile)
    bad = {**profile["measurement_identity"], "view_model_hash": "different-native-model"}
    with pytest.raises(ValueError, match="differs from measured profile.*view_model_hash"):
        launcher._verify_preflight(report, {**profile, "measurement_identity": bad})


@pytest.mark.parametrize("location", ("scratch", "durable"))
def test_admission_rejects_insufficient_filesystem_space(
    native_preparation, discovered, monkeypatch, location
):
    _, spec, _, profile = native_preparation
    affected = spec.storage.scratch_directory if location == "scratch" else spec.storage.path.parent

    def disk_usage(path):
        return SimpleNamespace(free=0 if path == affected else 1024 * MIB)

    with monkeypatch.context() as fixture:
        fixture.setattr(launcher.shutil, "disk_usage", disk_usage)
        with pytest.raises(ValueError, match=rf"{affected.name} requires .* only 0 bytes"):
            launcher._admit(spec, profile)


def test_admission_rejects_tmpfs_without_reserve(native_preparation, discovered, monkeypatch):
    _, spec, _, profile = native_preparation
    scratch = spec.storage.scratch_directory
    monkeypatch.setattr(
        launcher, "_filesystem", lambda path: "tmpfs" if path == scratch else "ext4"
    )
    with pytest.raises(ValueError, match="Memory-backed scratch requires a reserve"):
        launcher._admit(spec, profile)


def test_disposable_preflight_enforces_workspace_cap_and_restores_environment(
    native_preparation, monkeypatch
):
    config, spec, report, _ = native_preparation
    monkeypatch.setenv(launcher.WORKSPACE_ENV, "caller-value")
    workspace = report["measurement_identity"]["owned_workspace_bytes"]
    with (
        launcher._workspace_cap(workspace - 1),
        pytest.raises(RuntimeError, match="workspace|bytes"),
    ):
        launcher._disposable_preflight(config, spec, None, identify=True)
    assert os.environ[launcher.WORKSPACE_ENV] == "caller-value"
    assert not spec.storage.path.exists()
