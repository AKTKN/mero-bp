"""Check the actual pinned loader, circuits, workers, storage and replay."""

from __future__ import annotations

import hashlib
import json
import math
import os
import selectors
import signal
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from time import monotonic, sleep

import numpy as np
import pytest

pytest.importorskip("qec_decoder_sim.benchmark.api")

from mero_bp import MeroBPDecoder
from mero_bp.benchmark.run import ADAPTER, _workspace_cap, installed_identity, resolved_scratch
from mero_bp.integrations.qec_decoder_sim import (
    CONVERGED,
    ITERATIONS,
    WORKSPACE_ENV,
)
from qec_decoder_sim.benchmark import (
    DecoderSpec,
    ExperimentSpec,
    PreparedView,
    compile_decoder,
    decoder_requirements,
    open_run,
    run,
)
from qec_decoder_sim.benchmark.dem import dem_matrices
from qec_decoder_sim.benchmark.prepare import prepare_point
from qec_decoder_sim.benchmark.runtime.resources import (
    case_resources,
    discover_resources,
    plan_resources,
)
from qec_decoder_sim.benchmark.runtime.workers import execute_point
from qec_decoder_sim.benchmark.serial import PointExecutor, PointPlan
from yaml import safe_dump, safe_load

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[2]


def _demo_view() -> PreparedView:
    # Duplicate detector support cancels, and the detectorless logical errors stay in order.
    text = (
        "error(0.1) D0 L0\n"
        "error(0.2) D0 L1\n"
        "error(0.15) D1 L0 L1\n"
        "error(0.05) L1\n"
        "error(0.06) D1 D1 L0\n"
    )
    return PreparedView("z_only", 2, 2, (2, 7), text, None, "tiny-model")


def test_external_loader_cost_hash_schema_and_native_batch():
    spec = DecoderSpec(ADAPTER, {}, (ITERATIONS, CONVERGED))
    assert not decoder_requirements(spec).decomposed
    view = _demo_view()
    native = compile_decoder(spec, view)
    descriptor = native.descriptor
    assert descriptor.batch_invariant and descriptor.dem_kind == "raw"
    weight = descriptor.correction_weight
    assert (weight.formula, weight.variable_domain, weight.probability_source) == (
        "prior_log_odds_sum",
        "dem_mechanism",
        "raw_dem",
    )
    artifact = json.dumps(native.weight_artifact, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(artifact).hexdigest() == weight.model_hash
    matrices = dem_matrices(view.raw_dem)
    np.testing.assert_array_equal(matrices.H.toarray(), [[1, 1, 0, 0, 0], [0, 0, 1, 0, 0]])
    np.testing.assert_array_equal(matrices.O.toarray(), [[1, 0, 1, 0, 1], [0, 1, 1, 1, 0]])
    np.testing.assert_array_equal(matrices.priors, [0.1, 0.2, 0.15, 0.05, 0.06])

    backing = np.array([[0, 0, 0, 0], [1, 1, 0, 0], [0, 1, 1, 1], [1, 0, 1, 0]], dtype=bool)
    syndromes = backing[:, ::2]
    syndromes.setflags(write=False)
    decoded = native.decode_batch(syndromes)
    decoded.validate(descriptor.metadata_schema, num_observables=2, count=4)
    np.testing.assert_array_equal(decoded.estimated_obs_value, [[0, 0], [0, 1], [1, 1], [1, 0]])
    second = math.log((1.0 - 0.2) / 0.2)
    third = math.log((1.0 - 0.15) / 0.15)
    np.testing.assert_array_equal(decoded.correction_weight, [0, second, third, second + third])
    np.testing.assert_array_equal(decoded.metadata[ITERATIONS], np.array([0, 1, 1, 1], np.uint32))
    np.testing.assert_array_equal(decoded.metadata[CONVERGED], np.ones(4, dtype=bool))
    for field in (
        decoded.estimated_obs_value,
        decoded.correction_weight,
        *decoded.metadata.values(),
    ):
        assert field.flags.owndata and not field.flags.writeable
    empty = native.decode_batch(syndromes[:0])
    empty.validate(descriptor.metadata_schema, num_observables=2, count=0)

    standalone = MeroBPDecoder(matrices.H, matrices.O, matrices.priors, get_detail=True)
    for index in (3, 0, 2, 1, 3):
        result = standalone.decode(syndromes[index])
        np.testing.assert_array_equal(
            result.estimated_observables, decoded.estimated_obs_value[index]
        )
        np.testing.assert_array_equal(result.correction_weight, decoded.correction_weight[index])
        assert result.iterations == decoded.metadata[ITERATIONS][index]
        assert result.converged == decoded.metadata[CONVERGED][index]
        prior = np.array([math.log((1 - p) / p) for p in matrices.priors])
        assert sum(prior[result.marginals <= 0]) == result.correction_weight


def test_workspace_environment_and_prior_rejection(monkeypatch):
    view = _demo_view()
    specification = DecoderSpec(ADAPTER)
    for value in ("", "0", "-1", " 1", "1.2", "1e9", str(sys.maxsize + 1)):
        monkeypatch.setenv(WORKSPACE_ENV, value)
        with pytest.raises(ValueError, match=WORKSPACE_ENV):
            compile_decoder(specification, view)
    monkeypatch.setenv(WORKSPACE_ENV, "bad")
    with pytest.raises((ValueError, MemoryError), match="workspace|bytes"), _workspace_cap(1):
        compile_decoder(specification, view)
    assert os.environ[WORKSPACE_ENV] == "bad"
    monkeypatch.delenv(WORKSPACE_ENV)
    with _workspace_cap(1024**2):
        compile_decoder(specification, view)
    assert WORKSPACE_ENV not in os.environ
    with _workspace_cap(1024**2), pytest.raises(ValueError, match="prior|probabilit"):
        compile_decoder(specification, replace(view, raw_dem=view.raw_dem.replace("0.1)", "0.5)")))


def _minimal(family: str, path: Path, cpus: int, task: int, microbatch: int) -> ExperimentSpec:
    spec = ExperimentSpec.from_yaml(ROOT / "configs" / f"smoke_{family}_minimal.yaml")
    return replace(
        spec,
        execution=replace(
            spec.execution,
            cpus=cpus,
            tuning=replace(
                spec.execution.tuning,
                task_shots=task,
                decoder_microbatch_shots=microbatch,
                max_in_flight_tasks=2,
            ),
        ),
        storage=replace(spec.storage, path=path, compaction=False),
    )


def _rows(path: Path) -> dict:
    rows = {}
    for batch in open_run(path).iter_batches(decoder="mero_bp"):
        for offset in range(batch.count):
            identity = (batch.sample_set_id, batch.decoder_case_id, batch.shot_start + offset)
            assert identity not in rows
            rows[identity] = (
                batch.actual_obs_value[offset].tobytes(),
                batch.decoder.estimated_obs_value[offset].tobytes(),
                batch.decoder.correction_weight[offset].tobytes(),
                int(batch.decoder.metadata[ITERATIONS][offset]),
                bool(batch.decoder.metadata[CONVERGED][offset]),
            )
    return rows


@pytest.mark.parametrize(("family", "observables"), (("surface", 1), ("bb72", 12)))
def test_native_minimal_standard_circuits(family, observables, tmp_path):
    installed_identity()
    if discover_resources().cpu_limit < 2:
        pytest.skip("Native worker comparison needs two CPUs")
    serial = _minimal(family, tmp_path / "serial", 1, 16, 1)
    parallel = _minimal(family, tmp_path / "parallel", 2, 32, 16)
    for point in serial.points:
        prepared = prepare_point(point, serial.cases)
        assert prepared.sampling_model.num_observables == observables
        for mode, view in prepared.views.items():
            assert view.decomposed_dem is None
            matrices = dem_matrices(view.raw_dem)
            assert matrices.H.shape == (view.num_detectors, matrices.priors.size)
            assert matrices.O.shape == (observables, matrices.priors.size)
            assert np.isfinite(matrices.priors).all()
            assert np.all((0 < matrices.priors) & (matrices.priors < 0.5))
            assert mode in {"xyz", "z_only"}
    expected = run(serial)
    actual = run(parallel)
    assert expected.summary["complete"] and actual.summary["complete"]
    assert expected.summary["decoder_rows"] == actual.summary["decoder_rows"] == 128
    assert expected.manifest["run_id"] == actual.manifest["run_id"]
    assert _rows(actual.path) == _rows(expected.path)
    native_plan = json.loads((actual.path / "runtime_plan.json").read_text())
    assert {p["workers"] for p in native_plan["point_policies"].values()} == {1}


def test_native_stop_resume_and_lazy_coverage(tmp_path):
    baseline = _minimal("surface", tmp_path / "baseline", 1, 8, 4)
    interrupted = replace(baseline, storage=replace(baseline.storage, path=tmp_path / "resumed"))
    stop = False

    def progress(event):
        nonlocal stop
        if event["event"] == "completed":
            stop = True

    partial = run(interrupted, stop_requested=lambda: stop, on_progress=progress)
    initial = _rows(partial.path)
    assert not partial.summary["complete"]
    assert 0 < len(initial) < 128
    expected = run(baseline)
    actual = run(interrupted)
    assert actual.summary["complete"]
    rows = _rows(actual.path)
    assert len(rows) == 128
    assert rows == _rows(expected.path)
    assert all(rows[key] == row for key, row in initial.items())


def test_pbs_preflight_driver_uses_private_scratch(tmp_path, monkeypatch):
    config = tmp_path / "smoke.yaml"
    source = ROOT / "configs" / "smoke_surface_minimal.yaml"
    output = tmp_path / "durable"
    config.write_text(source.read_text().replace("../runs/surface_smoke", str(output)))
    scratch = tmp_path / "pbs"
    scratch.mkdir()
    nodefile = tmp_path / "pbs-nodefile"
    nodefile.write_text("mero-test-node\nmero-test-node\n")
    monkeypatch.setenv("TMPDIR", str(scratch))
    monkeypatch.setenv("PBS_JOBID", "1.mero-test")
    monkeypatch.setenv("PBS_NODEFILE", str(nodefile))
    monkeypatch.setenv("PBS_NP", "2")
    report_path = tmp_path / "report.json"
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_native.py"),
            str(config),
            "--pilot",
            "--preflight",
            "--report",
            str(report_path),
        ],
        check=False,
        text=True,
        capture_output=True,
        timeout=90,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(report_path.read_text())
    assert report["installed"]["simulator_commit"] == "ab548e71034f02f7458d0dd035e20768a6c8b319"
    native = report["native"]
    stage = Path(native["staging_path"])
    assert stage.parent == scratch
    assert not stage.exists()
    assert not output.exists()
    assert native["expected_decoder_rows"] == 128


def _bounded_single_view(path: Path, cpus: int) -> ExperimentSpec:
    spec = _minimal("surface", path, cpus, 4, 2)
    return replace(
        spec,
        points=spec.points[:1],
        cases=tuple(case for case in spec.cases if case.mode == "z_only"),
    )


def test_native_slow_sink_enforces_byte_and_task_reservations(tmp_path):
    if discover_resources().cpu_limit < 2:
        pytest.skip("Native backpressure test needs two CPUs")
    spec = _bounded_single_view(tmp_path, 2)
    sampling = replace(spec.sampling, shots_per_point=128)
    prepared = prepare_point(spec.points[0], spec.cases)
    plan = PointPlan(prepared, sampling, spec.cases)
    case_ids = tuple(case.id for case in spec.cases)
    constructor = PointExecutor(plan)
    descriptors = constructor.descriptors
    policy = plan_resources(spec.execution, task_profiles=case_resources(plan, descriptors))
    del constructor
    assert policy.workers == 1
    two_tasks = 2 * policy.reserved_result_bytes(4, case_ids)

    for task_limit, expect_byte_limit in ((1, False), (3, True)):
        bounded = replace(policy, result_bytes=two_tasks, max_in_flight_tasks=task_limit)
        completed = submitted = peak_tasks = peak_bytes = backpressure = 0

        def observe(event):
            nonlocal peak_tasks, peak_bytes, submitted, backpressure
            if event["event"] in ("submitted", "completed", "backpressure"):
                peak_tasks = max(peak_tasks, event["in_flight"])
                peak_bytes = max(peak_bytes, event["reserved_bytes"])
            submitted += event["event"] == "submitted"
            backpressure += event["event"] == "backpressure"

        def slow_sink(task):
            nonlocal completed
            sleep(0.005)
            completed += sum(batch.count for batch in task.batches)

        execute_point(
            plan,
            bounded,
            [(0, 128, case_ids)],
            slow_sink,
            on_event=observe,
            expected_descriptors=descriptors,
        )
        assert completed == 128 and submitted == 32
        assert peak_tasks == (2 if expect_byte_limit else 1)
        assert peak_bytes == two_tasks * peak_tasks // 2
        assert (backpressure > 0) == expect_byte_limit


@pytest.mark.skipif(not hasattr(signal, "SIGKILL"), reason="Requires POSIX worker death")
def test_native_worker_death_retries_only_unfinished_work(tmp_path):
    if discover_resources().cpu_limit < 2:
        pytest.skip("Native worker death needs two CPUs")
    spec = _bounded_single_view(tmp_path / "worker-fault", 2)
    expected = _bounded_single_view(tmp_path / "worker-baseline", 1)
    killed = False
    restarts = 0

    def progress(event):
        nonlocal killed, restarts
        if event["event"] == "completed" and not killed:
            assert event["worker_pid"] != os.getpid()
            os.kill(event["worker_pid"], signal.SIGKILL)
            killed = True
        restarts += event["event"] == "worker_restart"

    result = run(spec, on_progress=progress)
    assert killed and restarts == 1
    assert result.summary["complete"]
    assert _rows(result.path) == _rows(run(expected).path)


@pytest.mark.parametrize("when", ("completed", "commit"))
def test_process_death_before_and_after_commit_resumes_exactly(tmp_path, when):
    config = ROOT / "configs" / "smoke_surface_minimal.yaml"
    path = tmp_path / "killed"
    source = """
from dataclasses import replace
from pathlib import Path
import os
import sys
from qec_decoder_sim.benchmark import ExperimentSpec, run

config, output, when = sys.argv[1:]
spec = ExperimentSpec.from_yaml(config)
spec = replace(spec, points=spec.points[:1],
               cases=tuple(case for case in spec.cases if case.mode == "z_only"),
               execution=replace(spec.execution, cpus=1,
                                 tuning=replace(spec.execution.tuning, task_shots=4,
                                                decoder_microbatch_shots=2, max_in_flight_tasks=2)),
               storage=replace(spec.storage, path=Path(output), compaction=False,
                               checkpoint_interval=600.0 if when == "completed" else 0.000001))

def progress(event):
    if event["event"] == when:
        os._exit(73)

run(spec, on_progress=progress)
"""
    dead = subprocess.run(
        [sys.executable, "-c", source, str(config), str(path), when],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert dead.returncode == 73, dead.stderr
    before = _rows(path)
    if when == "completed":
        assert not before
    else:
        assert len(before) == 4
    actual = run(_bounded_single_view(path, 1))
    expected = run(_bounded_single_view(tmp_path / "death-baseline", 1))
    assert actual.summary["complete"]
    after = _rows(actual.path)
    assert len(after) == 32
    assert after == _rows(expected.path)
    assert all(after[key] == value for key, value in before.items())


def test_native_compaction_keeps_exact_coverage_and_uses_staging(tmp_path):
    scratch = tmp_path / "staging"
    scratch.mkdir()
    spec = _bounded_single_view(tmp_path / "compaction", 1)
    spec = replace(spec, storage=replace(spec.storage, checkpoint_interval=0.000001))

    def probe_owner_lock(event):
        if event["event"] == "preflight":
            with pytest.raises(RuntimeError, match="already has an active coordinator"):
                run(spec)

    with resolved_scratch(spec, scratch) as resolved:
        original = run(resolved, on_progress=probe_owner_lock)
        before = original.summary
        before_rows = _rows(original.path)
        before_pieces = list(original.path.rglob("*.parquet"))
        assert before["complete"] and len(before_rows) == 32 and len(before_pieces) > 1
        plan = json.loads((original.path / "runtime_plan.json").read_text())
        assert plan["storage"]["scratch_available_bytes"] > 0
        compacted = run(replace(resolved, storage=replace(resolved.storage, compaction=True)))
    after_pieces = list(compacted.path.rglob("*.parquet"))
    assert len(after_pieces) < len(before_pieces)
    assert compacted.summary["progress_generation"] > before["progress_generation"]
    assert compacted.summary["complete"] and _rows(compacted.path) == before_rows
    assert not list(scratch.iterdir())


@pytest.mark.skipif(os.name != "posix", reason="Requires POSIX signal delivery")
def test_cli_sigterm_checkpoints_and_resumes(tmp_path):
    data = safe_load((ROOT / "configs" / "smoke_surface_minimal.yaml").read_text())
    data["experiment"]["p_values"] = [0.003]
    data["experiment"]["modes"] = ["z_only"]
    data["sampling"]["shots_per_point"] = 256
    data["execution"]["cpus"] = 1
    data["execution"]["tuning"] = {
        "task_shots": 4,
        "decoder_microbatch_shots": 2,
        "max_in_flight_tasks": 1,
    }
    path = tmp_path / "interrupted"
    data["storage"].update(path=str(path), compaction=False, checkpoint_interval=0.000001)
    config = tmp_path / "signal.yaml"
    config.write_text(safe_dump(data))
    command = [
        sys.executable,
        str(ROOT / "scripts" / "run_native.py"),
        str(config),
        "--pilot",
        "--report",
        str(tmp_path / "preflight.json"),
    ]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as child:
        assert child.stdout is not None
        deadline = monotonic() + 30
        buffered = b""
        signaled = False
        with selectors.DefaultSelector() as selector:
            selector.register(child.stdout, selectors.EVENT_READ)
            while not signaled and monotonic() < deadline:
                if not selector.select(timeout=max(0, deadline - monotonic())):
                    break
                packet = os.read(child.stdout.fileno(), 4096)
                if not packet:
                    break
                lines = (buffered + packet).split(b"\n")
                buffered = lines.pop()
                if any(b'"event": "commit"' in line for line in lines):
                    child.send_signal(signal.SIGTERM)
                    signaled = True
        if not signaled and child.poll() is None:
            child.kill()
        _, error = child.communicate(timeout=30)
        assert signaled and child.returncode == 130, error.decode()
    partial = _rows(path)
    assert 0 < len(partial) < 256
    spec = ExperimentSpec.from_yaml(config)
    resumed = run(spec)
    uninterrupted = run(replace(spec, storage=replace(spec.storage, path=tmp_path / "baseline")))
    assert resumed.summary["complete"]
    all_rows = _rows(resumed.path)
    assert len(all_rows) == 256 and all_rows == _rows(uninterrupted.path)
    assert all(all_rows[key] == result for key, result in partial.items())


def test_native_batch_invariant_across_cpu_and_transport_widths(tmp_path):
    if discover_resources().cpu_limit < 4:
        pytest.skip("Native replay requires four available CPUs")
    expected = None
    for cpus, task, microbatch in ((1, 16, 1), (2, 256, 32), (4, 256, 32)):
        spec = _minimal("surface", tmp_path / f"cpus-{cpus}", cpus, task, microbatch)
        spec = replace(
            spec,
            points=spec.points[:1],
            cases=tuple(case for case in spec.cases if case.mode == "z_only"),
            sampling=replace(spec.sampling, shots_per_point=768),
            execution=replace(
                spec.execution,
                tuning=replace(spec.execution.tuning, max_in_flight_tasks=4),
            ),
        )
        result = run(spec)
        assert result.summary["complete"] and result.summary["decoder_rows"] == 768
        actual = _rows(result.path)
        if expected is None:
            expected = actual
        else:
            assert actual == expected
        runtime, = json.loads((result.path / "runtime_plan.json").read_text())["point_policies"].values()
        assert runtime["workers"] == cpus - 1 and runtime["task_shots"] == task
        actual_microbatch, = runtime["microbatch_shots"].values()
        assert actual_microbatch == [microbatch]
