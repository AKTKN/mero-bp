"""Check the host PBS entrypoints without running a container or scheduler."""

import json
from pathlib import Path
import subprocess

import pytest


PLATFORM = Path(__file__).resolve().parent
ROOT = PLATFORM.parents[1]


@pytest.fixture
def launcher(tmp_path, monkeypatch):
    workspace = tmp_path / "submission directory"
    workspace.mkdir()
    helper = tmp_path / "mock qec-exec"
    calls = tmp_path / "calls"
    helper.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "with open(os.environ['MERO_PBS_TEST_CALLS'], 'a') as stream:\n"
        "    stream.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "if sys.argv[1] == '--check-pbs':\n"
        "    sys.exit(int(os.environ.get('MERO_PBS_TEST_ALLOCATION_STATUS', '0')))\n",
    )
    helper.chmod(0o755)
    monkeypatch.setenv("MERO_PBS_TEST_CALLS", str(calls))
    monkeypatch.setenv("QEC_EXEC", str(helper))
    monkeypatch.setenv("PBS_JOBID", "123.mock")
    monkeypatch.setenv("PBS_O_WORKDIR", str(workspace))
    for variable in ("PILOT", "RUNTIME_FILE", "PREFLIGHT_ONLY", "CONFIG_FILE"):
        monkeypatch.delenv(variable, raising=False)

    def invoke(script, returncode=0):
        call = subprocess.run(["bash", str(script)], capture_output=True, text=True)
        assert call.returncode == returncode, call.stderr
        return [json.loads(line) for line in calls.read_text().splitlines()]

    return invoke


@pytest.mark.parametrize("pilot,preflight_only", [("bb72", False), ("bb144", True), ("bb144", False)])
def test_package_first_pilot_uses_its_runtime_and_lock(launcher, monkeypatch, pilot, preflight_only):
    monkeypatch.setenv("PILOT", pilot)
    if preflight_only:
        monkeypatch.setenv("PREFLIGHT_ONLY", "1")
        monkeypatch.setenv("RUNTIME_FILE", "runtime with spaces.yml")
    path = "benchmarks/platform/extended"
    runtime = "runtime with spaces.yml" if preflight_only else f"{path}/runtime.package-first.{pilot}.apptainer.local.yaml"
    work = f"work/apptainer-pilots/{pilot}/123.mock"
    campaign = f"{path}/campaign_{pilot}_stock_pilot.v4.yaml"
    received = launcher(PLATFORM / "extended/run_pilot.pbs.sh")
    expected = [["--check-pbs", "2", "4"]]
    if pilot == "bb144":
        expected.append(["python", "-I", f"{path}/split_bb144_pilot.py", campaign, work])
        cases = [(f"{work}/{name}.yaml", f"{work}/{name}/benchmark.lock.json")
                 for name in ("tesseract-xyz", "other-cases")]
    else:
        cases = [(campaign, f"{work}/benchmark.lock.json")]
    for config, lock in cases:
        expected.extend([
            ["qec-benchmark", "prepare", config, "--output", lock, "--offline"],
            ["qec-benchmark", "preflight", "--lock", lock, "--runtime", runtime],
        ])
        if not preflight_only:
            expected.append(["qec-benchmark", "run", "--lock", lock, "--runtime", runtime])
    assert received == expected


def test_unadmitted_allocation_stops_before_pilot_preparation(launcher, monkeypatch):
    monkeypatch.setenv("MERO_PBS_TEST_ALLOCATION_STATUS", "9")
    assert launcher(PLATFORM / "extended/run_pilot.pbs.sh", returncode=9) == [
        ["--check-pbs", "2", "4"]
    ]


def test_legacy_experiment_uses_isolated_module(launcher, monkeypatch):
    monkeypatch.setenv("CONFIG_FILE", "replicas with spaces/replica_00005.yaml")
    assert launcher(ROOT / "scripts/preflight_cluster_legacy.pbs.sh") == [
        ["--check-pbs", "8", "8"],
        ["python", "-I", "-m", "qec_decoder_sim.benchmark", "preflight",
         "replicas with spaces/replica_00005.yaml"],
    ]
