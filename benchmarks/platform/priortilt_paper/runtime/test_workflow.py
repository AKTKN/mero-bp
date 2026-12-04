"""Exercise the launcher with an inert PBS scheduler and temporary shared paths."""

from __future__ import annotations

import hashlib
import json
import os
import runpy
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

PAPER = Path(__file__).resolve().parents[1]
WRAPPER = PAPER / "scripts/campaign.sh"
POINT = ("--code", "bb144", "--p", "0.003")


def invoke(*args, launcher=WRAPPER):
    return subprocess.run(
        ["bash", str(launcher), *args], check=False, capture_output=True, text=True
    )


@pytest.fixture
def checkout(tmp_path):
    copy = tmp_path / "checkout/benchmarks/platform/priortilt_paper"
    for name in (
        "scripts/campaign.sh",
        "scripts/workflow.py",
        "experiment_manifest.json",
        "catalog/snapshot.json",
    ):
        destination = copy / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PAPER / name, destination)
    shutil.copytree(PAPER / "configs", copy / "configs")
    return copy


def test_plan_and_invalid_selection(checkout):
    launcher = checkout / "scripts/campaign.sh"
    plan = invoke("plan", "--all", launcher=launcher)
    assert plan.returncode == 0, plan.stderr
    assert "13 configurations, 26 point jobs, 104 decoder cases" in plan.stdout
    assert "26,000,000 physical shots and 104,000,000 decoder rows" in plan.stdout
    assert plan.stdout.count(" verify ") == 3
    assert invoke("plan", "--code", "bb70", "--p", "0.003", launcher=launcher).returncode != 0
    assert invoke("plan", "--p", "0.003", launcher=launcher).returncode != 0
    assert invoke("plan", *POINT, "--max-shots", "0", launcher=launcher).returncode != 0
    assert invoke("setup", "--replace", "--dry-run", launcher=launcher).returncode != 0


@pytest.fixture
def site(tmp_path, monkeypatch):
    checkout = os.environ.get("QEC_PAPER_TEST_SIM")
    if not checkout:
        pytest.skip("Set QEC_PAPER_TEST_SIM to test actual simulator launch commands")
    root = tmp_path / "shared project 'A'"
    root.mkdir()
    work, runs = root / "work", root / "datasets"
    executable = root / "env/bin/python"
    executable.parent.mkdir(parents=True)
    executable.symlink_to(sys.executable)
    site_file = root / "site.env"
    override = root / "overrides.json"
    override.write_text(json.dumps({"bb144": {"execution": {"cpus": 2}}}))
    settings = {
        "QEC_SIM": checkout,
        "QEC_PYTHON": executable,
        "QEC_PAPER_WORK_ROOT": work,
        "QEC_PAPER_RUN_ROOT": runs,
        "QEC_PAPER_PORTABLE_ROOT": root / "portable bundles",
        "QEC_PAPER_RUNTIME_OVERRIDE": override,
        "QEC_PAPER_NCPUS": 3,
        "QEC_PAPER_MEMORY": "6gb",
        "QEC_PAPER_QUEUE": "mock_normal",
        "QEC_PREP_QUEUE": "mock_prep",
        "QEC_PREP_CPUS": 3,
        "QEC_PREP_MEMORY": "6gb",
    }
    site_file.write_text(
        "".join(f"{key}={shlex.quote(str(value))}\n" for key, value in settings.items())
    )
    scheduler = root / "mock bin"
    scheduler.mkdir()
    qsub = scheduler / "qsub"
    qsub.write_text(
        '#!/bin/sh\nset -eu\nprintf "<%s>\\n" "$@" >>"$MOCK_QSUB_ARGS"\n'
        'printf "submission\\n" >>"$MOCK_QSUB_COUNT"\n'
        'printf "%s.mock\\n" "$(wc -l < "$MOCK_QSUB_COUNT")"\n'
    )
    qstat = scheduler / "qstat"
    qstat.write_text(
        '#!/bin/sh\nset -eu\n[ "$MOCK_QSTAT_STATE" != unknown ] || exit 153\n'
        'printf "    job_state = %s\\n" "$MOCK_QSTAT_STATE"\n'
    )
    qsub.chmod(0o755)
    qstat.chmod(0o755)
    monkeypatch.setenv("PATH", f"{scheduler}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("MOCK_QSTAT_STATE", "F")
    monkeypatch.setenv("MOCK_QSUB_ARGS", str(root / "qsub.args"))
    monkeypatch.setenv("MOCK_QSUB_COUNT", str(root / "qsub.count"))
    monkeypatch.setenv("QEC_PAPER_PLANNER_PYTHON", sys.executable)
    monkeypatch.delenv("PBS_JOBID", raising=False)
    return site_file, work, runs, executable


def test_dry_runs_and_bulk_limit(site):
    profile, work, runs, _python = site
    plan = invoke("prepare", *POINT, "--site", str(profile), "--max-shots", "256", "--dry-run")
    assert plan.returncode == 0, plan.stderr
    assert "3:mem=6gb" in plan.stdout
    assert str(runs / "bb144") in plan.stdout
    assert "--max-shots 256" in plan.stdout
    assert not work.exists()
    assert not (profile.parent / "qsub.count").exists()
    bulk = invoke("prepare", "--code", "bb144", "--site", str(profile))
    assert bulk.returncode != 0
    assert "requests 5 jobs" in bulk.stderr
    assert not work.exists()


def test_rejects_unreviewed_catalog_snapshot(site, checkout):
    profile, _work, _runs, _python = site
    snapshot_file = checkout / "catalog/snapshot.json"
    snapshot = json.loads(snapshot_file.read_text())
    snapshot["description"] = "Different catalog snapshot"
    snapshot_file.write_text(json.dumps(snapshot))
    result = invoke(
        "prepare", *POINT, "--site", str(profile), launcher=checkout / "scripts/campaign.sh"
    )
    assert result.returncode != 0
    assert "Catalog snapshot differs" in result.stderr
    assert not (profile.parent / "qsub.count").exists()


def test_nested_runtime_override_applies_only_to_selected_code(site):
    profile, _work, _runs, _python = site
    override = profile.parent / "overrides.json"
    override.write_text(
        json.dumps(
            {
                "default": {"execution": {"tuning": {"task_shots": 16}}},
                "bb144": {"execution": {"tuning": {"task_shots": 32}}},
            }
        )
    )
    workflow = runpy.run_path(str(PAPER / "scripts/workflow.py"))
    settings = workflow["load_site"](profile, True)
    render = workflow["render_runtime"]
    assert render(settings, "bb144")["execution"]["tuning"]["task_shots"] == 32
    assert render(settings, "bb70")["execution"]["tuning"]["task_shots"] == 16


def test_mock_pbs_prepare_submit_verify_and_retries(site, monkeypatch):
    from qec_decoder_sim.campaign import load_runtime_profile

    profile, work, runs, python = site
    args = (*POINT, "--site", str(profile))
    target = work / "bb144/p0p003"
    prepare = invoke("prepare", *args, "--offline", "--max-shots", "256")
    assert prepare.returncode == 0, prepare.stderr
    assert prepare.stdout.strip() == "1.mock"
    runtime_file = target / "runtime.attempt-1.yaml"
    runtime = load_runtime_profile(runtime_file)
    assert runtime.scheduler.environment.executable == python
    assert runtime.scheduler.cpus_per_node == 3
    assert runtime.execution.cpus == 2
    assert runtime.storage.path == runs / "bb144"
    prepare_receipt = target / "prepare/attempt-1"
    script = (prepare_receipt / "job.pbs").read_text()
    assert str(profile).replace("'", "'\\''") in script
    assert "'yes' '256'" in script
    assert f"<{prepare_receipt / 'job.pbs'}>" in (profile.parent / "qsub.args").read_text()
    unchanged = invoke("prepare", *args, "--offline", "--max-shots", "256")
    assert unchanged.returncode == 0, unchanged.stderr
    assert unchanged.stdout.strip() == prepare.stdout.strip()
    changed = invoke("prepare", *args, "--offline", "--max-shots", "512")
    assert changed.returncode != 0
    assert "changed" in changed.stderr
    assert invoke("submit", *args).returncode != 0  # No prepared readiness receipt yet.

    jobs = target / "jobs/attempt-1"
    jobs.mkdir(parents=True)
    ids = [f"{i:064x}" for i in (1, 2)]
    index = jobs / "shards.txt"
    index.write_text("\n".join(ids) + "\n")
    records = []
    ready_files = [index, runtime_file]
    for index, ident in enumerate(ids):
        script_path = jobs / f"{ident}.pbs"
        script_path.write_text("#!/bin/sh\nexit 0\n")
        argv = jobs / f"{ident}.argv"
        argv.write_text(f"qsub\n{script_path}\n")
        ready_files.extend((script_path, argv))
        records.append({"point_store_id": ident, "case_ids": [f"{index}-{i}" for i in range(4)]})
    plan = jobs / "job-plan.json"
    plan.write_text(
        json.dumps({"attempt": 1, "max_shots": 256, "runtime": str(runtime_file), "jobs": records})
    )
    ready_files.append(plan)
    sources = [
        row
        for row in json.loads((PAPER / "catalog/matrix_audit.json").read_text())["points"]
        if row["code"] == "bb144" and row["p"] == 0.003
    ]
    prepared = target / "prepared/plan.json"
    prepared.parent.mkdir()
    prepared_points = [
        {
            "point_store_id": ident,
            "source": f"memory_{source['memory_basis'].lower()}",
            "source_id": source["source_id"],
        }
        for ident, source in zip(ids, sources, strict=True)
    ]
    prepared.write_text(json.dumps({"points": prepared_points}))
    ready_files.append(prepared)
    (jobs / "ready.sha256").write_text(
        "".join(
            f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path}\n" for path in ready_files
        )
    )
    correct = prepared.read_text()
    prepared_points[0]["source_id"] = "0" * 64
    prepared.write_text(json.dumps({"points": prepared_points}))
    changed_source = invoke("submit", *args)
    assert changed_source.returncode != 0
    assert "source identities differ" in changed_source.stderr
    prepared.write_text(correct)
    result = invoke("submit", *args)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [f"{ids[0]}\t2.mock", f"{ids[1]}\t3.mock"]
    repeated = invoke("submit", *args)
    assert repeated.returncode == 0, repeated.stderr
    assert repeated.stdout == result.stdout

    monkeypatch.setenv("MOCK_QSTAT_STATE", "R")
    running = invoke("prepare", *args, "--attempt", "2", "--max-shots", "512")
    assert running.returncode != 0
    assert "still in state R" in running.stderr
    assert not (target / "runtime.attempt-2.yaml").exists()
    monkeypatch.setenv("MOCK_QSTAT_STATE", "unknown")
    unknown = invoke("verify", *args)
    assert unknown.returncode != 0
    assert "history" in unknown.stderr
    assert (profile.parent / "qsub.count").read_text().count("submission") == 3
    monkeypatch.setenv("MOCK_QSTAT_STATE", "F")
    verify = invoke("verify", "--code", "bb144", "--site", str(profile))
    assert verify.returncode == 0, verify.stderr
    assert verify.stdout.strip() == "4.mock"
    other_p = invoke("verify", "--code", "bb144", "--p", "0.004", "--site", str(profile))
    assert other_p.returncode == 0, other_p.stderr
    assert other_p.stdout.strip() == "4.mock"
    reuse = invoke("prepare", *args, "--attempt", "2", "--max-shots", "512")
    assert reuse.returncode == 0, reuse.stderr
    assert (
        load_runtime_profile(target / "runtime.attempt-2.yaml").storage.path == runtime.storage.path
    )


def test_portable_lock_checks_paper_artifact(site):
    checkout = os.environ.get("QEC_PAPER_TEST_PORTABLE")
    if not checkout:
        pytest.skip("Set QEC_PAPER_TEST_PORTABLE to the staged exact paper bundle directory")
    from qec_decoder_sim.campaign.spec import load_campaign_spec

    profile, work, _runs, _python = site
    locks = profile.parent / "portable bundles/bb144/p0p003"
    for basis in ("memory_x", "memory_z"):
        dest = locks / basis
        dest.mkdir(parents=True)
        shutil.copyfile(Path(checkout) / "bb144/p0p003" / basis / "lock.json", dest / "lock.json")
    args = (*POINT, "--site", str(profile), "--input", "portable", "--max-shots", "256")
    first = invoke("prepare", *args)
    assert first.returncode == 0, first.stderr
    campaign = load_campaign_spec(work / "bb144/p0p003/campaign.portable.v4.yaml")
    for basis, source in zip(("memory_x", "memory_z"), campaign.sources, strict=True):
        lock = locks / basis / "lock.json"
        assert source.spec.lock == lock
        assert source.spec.lock_sha256 == hashlib.sha256(lock.read_bytes()).hexdigest()
    lock = locks / "memory_z/lock.json"
    payload = json.loads(lock.read_bytes())
    payload["request"]["snapshot_sha256"] = "0" * 64
    lock.write_text(json.dumps(payload))
    changed_snapshot = invoke("prepare", *args, "--attempt", "2")
    assert changed_snapshot.returncode != 0
    assert "does not match the memory_z paper artifact" in changed_snapshot.stderr
    shutil.copyfile(locks / "memory_x/lock.json", locks / "memory_z/lock.json")
    second = invoke("prepare", *args, "--attempt", "2")
    assert second.returncode != 0
    assert "does not match the memory_z paper artifact" in second.stderr
    assert (profile.parent / "qsub.count").read_text().count("submission") == 1
