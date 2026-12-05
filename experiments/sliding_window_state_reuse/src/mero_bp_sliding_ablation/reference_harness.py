"""Run the pinned Gong real-column BB72 driver and an independent cold oracle."""

from __future__ import annotations

import argparse
import ast
import importlib
import importlib.metadata
import io
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass
from difflib import unified_diff
from hashlib import sha256
from math import log
from pathlib import Path

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                  "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_variable] = "1"

import numpy as np
import stim
from scipy.sparse import coo_matrix
from scipy.stats import binomtest

from .circuit_profile import prepare_profile
from .temporal_model import TemporalModel, plan_windows

PIN = "05d6b1f478f2b044effdc7477278647dfb99db07"
SOURCE_MODULE = "_pinned_gong_reference"
SOURCE_FILES = ("osd.py", "src/build_circuit.py", "src/codes_q.py", "src/utils.py", "LICENSE")
SEED = 2026120603
POINT = {
    "N": 72, "p": 0.004, "num_repeat": 6, "max_iter": 200,
    "z_basis": True, "method": 0, "shorten": False,
}
_WORKER = None


def _replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Pinned upstream instrument anchor occurs {text.count(old)} times: {old!r}")
    return text.replace(old, new, 1)


def _instrument(text):
    """Edit only workload/import boundaries and insert passive comparison hooks."""
    tree = ast.parse(text)
    calls = [
        node for node in tree.body if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and getattr(node.value.func, "id", None) == "sliding_window_decoder"
    ]
    if len(calls) != 1 or calls[0].end_lineno != len(text.rstrip().splitlines()):
        raise ValueError("Pinned driver's final example call changed")
    text = "\n".join(text.splitlines()[:calls[0].lineno - 1]) + "\n"
    text = _replace_once(text, "import matplotlib.pyplot as plt\n", "")
    text = _replace_once(text, "from src import osd_window\n", "")
    text = text.replace("from src.", "from .")
    text = _replace_once(
        text,
        "    anchors.append((num_row, num_col))",
        "    anchors.append((num_row, num_col))\n"
        "    _record_plan(circuit, chk, obs, priors, region_cols, anchors)",
    )
    old_sampler = (
        "    dem_sampler: stim.CompiledDemSampler = dem.compile_sampler()\n"
        "    det_data, obs_data, err_data = dem_sampler.sample(shots=num_shots, "
        "return_errors=False, bit_packed=False)"
    )
    text = _replace_once(text, old_sampler,
                         "    det_data, obs_data, err_data = _common_samples(dem, num_shots)")
    text = _replace_once(
        text,
        '        print(f"Window {i}, flagged Errors: {num_flag_err}/{num_shots}")',
        "        _record_window(i, a, b, c, mat, prior, detector_win, total_e_hat, num_flag_err)\n"
        '        print(f"Window {i}, flagged Errors: {num_flag_err}/{num_shots}")',
    )
    text = _replace_once(
        text,
        '    print("logical error per round:", p_l_per_round)',
        '    print("logical error per round:", p_l_per_round)\n'
        "    _record_final(total_e_hat, flagged_err, logical_err)",
    )
    return text


def extract_sources(checkout: Path, destination: Path):
    """Read exact Git objects; never read or modify the upstream worktree's files."""
    destination.mkdir(parents=True, exist_ok=True)
    package = destination / SOURCE_MODULE
    package.mkdir(exist_ok=True)
    package.joinpath("__init__.py").write_text(
        '"""Pinned reference subset without optional Cython imports."""\n', encoding="utf-8")
    hashes = {}
    original_dir = destination / "git_objects"
    original_dir.mkdir(exist_ok=True)
    for file in SOURCE_FILES:
        data = subprocess.check_output(["git", "-C", str(checkout), "show", f"{PIN}:{file}"])
        hashes[file] = sha256(data).hexdigest()
        original_dir.joinpath(file.replace("/", "__")).write_bytes(data)
        if file != "osd.py":
            package.joinpath(Path(file).name).write_bytes(data)
            continue
        original = data.decode()
        patched = _instrument(original)
        package.joinpath("driver.py").write_text(patched, encoding="utf-8")
        hashes["instrumented_driver.py"] = sha256(patched.encode()).hexdigest()
        patch = "".join(unified_diff(
            original.splitlines(keepends=True), patched.splitlines(keepends=True),
            fromfile="gong/osd.py", tofile="_pinned_gong_reference/driver.py",
        ))
        destination.joinpath("gong_reference_driver.patch").write_text(patch, encoding="utf-8")
        hashes["gong_reference_driver.patch"] = sha256(patch.encode()).hexdigest()
    return {"source_commit": PIN, "file_sha256": hashes, "read_method": "git show <pin>:<path>"}


def _load_sources(path: Path):
    # Isolate the source package under a non-public name instead of importing upstream's src.
    spec = importlib.util.spec_from_file_location(
        SOURCE_MODULE, path / SOURCE_MODULE / "__init__.py", submodule_search_locations=[
            str(path / SOURCE_MODULE),
        ],
    )
    package = importlib.util.module_from_spec(spec)
    sys.modules[SOURCE_MODULE] = package
    spec.loader.exec_module(package)
    with redirect_stdout(io.StringIO()):
        return importlib.import_module(f"{SOURCE_MODULE}.driver")


def _sector_circuit(driver):
    code, a, b = driver.create_bivariate_bicycle_codes(6, 6, [3], [1, 2], [1, 2], [3])
    return driver.build_circuit(code, a, b, 0.004, 6, z_basis=True, use_both=False, HZH=False)


def _unannotated(circuit):
    result = stim.Circuit()
    for inst in circuit.flattened():
        result.append(inst.name, inst.targets_copy(),
                      [] if inst.name == "DETECTOR" else inst.gate_args_copy())
    return result


def _reference_matrices(dem):
    """Independently implement first-occurrence source ID and additive-prior conversion."""
    signatures = {}
    detector_rows, detector_columns = [], []
    logical_rows, logical_columns = [], []
    probabilities = []
    for event in dem.flattened():
        if event.type != "error":
            if event.type not in ("detector", "logical_observable"):
                raise ValueError(f"Unexpected reference DEM instruction {event.type}")
            continue
        det = tuple(sorted({t.val for t in event.targets_copy() if t.is_relative_detector_id()}))
        obs = tuple(sorted({t.val for t in event.targets_copy() if t.is_logical_observable_id()}))
        key = det, obs
        if key not in signatures:
            column = len(signatures)
            signatures[key] = column
            probabilities.append(0.0)
            detector_rows.extend(det)
            detector_columns.extend([column] * len(det))
            logical_rows.extend(obs)
            logical_columns.extend([column] * len(obs))
        probabilities[signatures[key]] += event.args_copy()[0]
    columns = len(signatures)
    H = coo_matrix(
        (np.ones(len(detector_rows), dtype=np.uint8), (detector_rows, detector_columns)),
        shape=(dem.num_detectors, columns),
    ).tocsr()
    O = coo_matrix(
        (np.ones(len(logical_rows), dtype=np.uint8), (logical_rows, logical_columns)),
        shape=(dem.num_observables, columns),
    ).tocsr()
    return H, O, np.asarray(probabilities, dtype=np.float64)


def _oracle(matrix, priors):
    from ldpc import BpOsdDecoder

    return BpOsdDecoder(
        matrix, channel_probs=priors, max_iter=200, bp_method="minimum_sum",
        ms_scaling_factor=1.0, osd_method="OSD_CS", osd_order=10,
    )


def _parity(matrix, bits):
    # Sparse matrix first, then transpose back to shot-major form. Widen before accumulation.
    return np.asarray((matrix @ bits.astype(np.int64).T).T & 1, dtype=np.uint8)


@dataclass(frozen=True, slots=True)
class ChunkResult:
    start: int
    stop: int
    logical: int
    invalid: int
    valid_wrong: int
    union: int
    window_invalid: tuple[int, ...]
    window_full_invalid: tuple[int, ...]
    decode_wall_seconds: float
    decoder_calls: int
    native_replayed_windows: int


class _NativeReplay:
    """Feed the independent OSD decisions through the compiled production-study commit path."""

    def __init__(self, model, windows, W, F, start, stop):
        from . import _sliding_native as native

        obs = np.zeros(model.H.shape[1], dtype=np.uint64)
        for row in range(model.O.shape[0]):
            a, b = model.O.indptr[row:row + 2]
            obs[model.O.indices[a:b]] |= np.uint64(1) << np.uint64(row)
        llr = np.fromiter((log((1.0 - float(p)) / float(p)) for p in model.priors), dtype=np.float64)
        topology = native.Topology(
            model.H.indptr.astype(np.uint32), model.H.indices.astype(np.uint32),
            model.detector_map.astype(np.uint32), model.blocks.astype(np.uint32),
            llr, obs, model.O.shape[0],
        )
        plan = native.WindowPlan(topology, W, F)
        manifests = plan.manifest()
        if len(manifests) != len(windows):
            raise ValueError("Compiled and Python temporal plans have different window counts")
        for window, manifest in zip(windows, manifests, strict=True):
            H, _ = window.restrict(model)
            native_ids = plan.window_ids(window.index)
            expected = {
                "checks": model.detector_map[window.check_ids],
                "variables": window.variable_ids,
                "commits": window.commit_variable_ids,
                "row_ptr": H.indptr,
                "edge_var": H.indices,
            }
            for name, values in expected.items():
                if not np.array_equal(native_ids[name], values):
                    raise ValueError(f"Native window {window.index} {name} differs from causal oracle")
            actual_llr = np.asarray(native_ids["prior_llr"], dtype=np.float64)
            if not np.array_equal(actual_llr.view(np.uint64), llr[window.variable_ids].view(np.uint64)):
                raise ValueError("Native prior LLR bits differ from the reference probabilities")
            if (manifest["start"], manifest["right"] + 1, manifest["commit_blocks"],
                    manifest["retiring_checks"]) != (
                window.start, window.stop, window.committed_blocks, len(window.retiring_check_ids),
            ):
                raise ValueError("Native retiring-check plan differs from causal oracle")
        self.decoder = native.SlidingDecoder(plan, native.Family.standard, native.Mode.cold, 200)
        self.streams = [self.decoder.start(i, correction=True) for i in range(start, stop)]
        self.fields = native.SHOT_FIELDS
        self.first = start

    def window(self, window, detectors, residual, candidate, correction, expected_residual,
               retiring_residual, predicted):
        for j, stream in enumerate(self.streams):
            given_detectors = np.ascontiguousarray(detectors[j], dtype=np.uint8)
            initial = self.decoder.prepare_candidate(stream, given_detectors)
            expected_invalid_checks = int(np.count_nonzero(retiring_residual[j]))
            if not np.array_equal(initial, residual[j]):
                raise ValueError(f"Native precommit residual mismatch on shot {self.first+j}, window {window.index}")
            invalid = self.decoder.commit_candidate(stream, np.ascontiguousarray(candidate[j]))
            state = stream.state()
            metrics = dict(zip(self.fields, state["metrics"], strict=True))
            expected_mask = sum(int(bit) << k for k, bit in enumerate(predicted[j]))
            if (
                invalid != expected_invalid_checks or state["next_window"] != window.index + 1
                or not np.array_equal(state["correction"], correction[j])
                or not np.array_equal(state["residual"], expected_residual[j])
                or metrics["predicted_mask"] != expected_mask
                or metrics["total_iterations"] != 0
            ):
                raise ValueError(f"Native commit mismatch on shot {self.first+j}, window {window.index}")


class Comparison:
    """Compare exact per-window artifacts plus all per-shot commits and final results."""

    def __init__(self, source_dir, native_plan=False):
        self.source_dir = Path(source_dir)
        self.native_plan = native_plan
        self.driver = _load_sources(self.source_dir)
        self.circuit = _sector_circuit(self.driver)
        self.dem = self.circuit.detector_error_model()
        self.profile = prepare_profile(6, 0.004, 6)
        sector = stim.Circuit(self.profile.prepared.z_circuit)
        if _unannotated(sector) != _unannotated(self.circuit):
            raise ValueError("Semantic simulator Z sector differs from pinned upstream circuit")
        H, O, priors = _reference_matrices(self.dem)
        temporal = TemporalModel.build(H, O, priors, self.profile.blocks)
        if len(temporal.empty_columns):
            raise ValueError("Pinned upstream driver does not support empty detector columns")
        # Gong's grouping is lexicographic range followed by original converter column ID.
        ids = np.arange(H.shape[1], dtype=np.int32)
        self.column_ids = np.lexsort((ids, temporal.ends, temporal.owners)).astype(np.int32)
        self.model = TemporalModel.build(
            H[:, self.column_ids], O[:, self.column_ids], priors[self.column_ids],
            self.profile.blocks, self.profile.detector_map,
        )
        if self.model.H.shape != self.profile.H.shape or self.model.O.shape != self.profile.O.shape:
            raise ValueError("Exact-merge versus additive BB72 converter changed supports")
        exact_supports = {
            (tuple(h), tuple(o))
            for h, o in zip(
                np.split(self.profile.H.tocsc().indices, self.profile.H.tocsc().indptr[1:-1]),
                np.split(self.profile.O.tocsc().indices, self.profile.O.tocsc().indptr[1:-1]),
                strict=True,
            )
        }
        source_H, source_O = self.model.H.tocsc(), self.model.O.tocsc()
        source_supports = set(zip(
            map(tuple, np.split(source_H.indices, source_H.indptr[1:-1])),
            map(tuple, np.split(source_O.indices, source_O.indptr[1:-1])), strict=True,
        ))
        if source_supports != exact_supports:
            raise ValueError("Source-ordered reference supports differ from prepared exact joint supports")
        self.sampler = self.profile.make_sampler(SEED, 5120)

    def pairs(self, start, stop):
        projected, actual = [], []
        for block, selection in self.sampler.spans(start, stop):
            projected.append(self.profile.project_packed(block.packed_detectors[selection]))
            actual.append(block.actual_obs_value[selection])
        return np.concatenate(projected), np.concatenate(actual)

    def compare(self, start, stop, W, F):
        before = time.perf_counter()
        detectors, truth = self.pairs(start, stop)
        windows = plan_windows(self.model, W, F)
        count = stop - start
        correction = np.zeros((count, self.model.H.shape[1]), dtype=np.uint8)
        pending = np.zeros(detectors.shape, dtype=np.uint8)
        predicted = np.zeros(truth.shape, dtype=np.uint8)
        invalid = np.zeros(count, dtype=np.bool_)
        flags, full_flags = [], []
        replay = _NativeReplay(self.model, windows, W, F, start, stop) if self.native_plan else None
        for window in windows:
            H, priors = window.restrict(self.model)
            check = window.check_ids
            residual = pending[:, check] ^ detectors[:, check]
            bpd = _oracle(H, priors)
            candidate = np.stack([bpd.decode(row) for row in residual]).astype(np.uint8)
            full_flags.append(int(np.any(_parity(H, candidate) != residual, axis=1).sum()))
            columns = window.commit_variable_ids
            committed = candidate[:, np.searchsorted(window.variable_ids, columns)]
            correction[:, columns] = committed
            pending ^= _parity(self.model.H[:, columns], committed)
            predicted ^= _parity(self.model.O[:, columns], committed)
            retiring = window.retiring_check_ids
            retiring_residual = pending[:, retiring] ^ detectors[:, retiring]
            window_invalid = np.any(retiring_residual, axis=1)
            invalid |= window_invalid
            flags.append((residual, committed, retiring_residual, int(window_invalid.sum())))
            if replay is not None:
                replay.window(window, detectors, residual, candidate, correction,
                              pending[:, check] ^ detectors[:, check], retiring_residual, predicted)
        if not np.array_equal(pending, _parity(self.model.H, correction)) or not np.array_equal(
            predicted, _parity(self.model.O, correction),
        ):
            raise ValueError("Cold incremental parity differs from independent global scoring")
        if not np.array_equal(invalid, np.any(pending != detectors, axis=1)):
            raise ValueError("Sticky U and independent global syndrome disagree")
        mismatch = np.any(predicted != truth, axis=1)

        def invariant(name, expected, actual):
            if not np.array_equal(expected, actual):
                raise ValueError(f"{name} mismatch on source IDs [{start},{stop}) W={W} F={F}")

        def source_samples(dem, n):
            if dem != self.dem or n != count:
                raise ValueError("Instrumented driver requested different physical samples")
            return detectors.copy(), truth.copy(), None

        def record_plan(circuit, H, O, priors, regions, anchors):
            if self.circuit != circuit or len(anchors) != self.model.block_count + 1:
                raise ValueError("Upstream pinned circuit or anchors differ from model")
            invariant("global original source column IDs", self.column_ids, np.concatenate(regions))
            invariant("global detector supports", self.model.H.toarray(), H)
            invariant("global observable supports", self.model.O.toarray(), O)
            invariant("global prior bits", self.model.priors.view(np.uint64), priors.view(np.uint64))
            for w in windows:
                invariant("window check IDs", w.check_ids, np.arange(anchors[w.start][0], anchors[w.stop][0]))
                invariant("window source column IDs", w.variable_ids,
                          np.arange(anchors[w.start][1], anchors[w.stop][1]))

        def record_window(i, a, b, c, H, priors, residual, correct, full_invalid_count):
            window = windows[i]
            local, expected_priors = window.restrict(self.model)
            result, commits, retiring, _ = flags[i]
            end = b if window.terminal else c
            invariant("retiring check IDs", window.retiring_check_ids, np.arange(a[0], end[0]))
            invariant("committing column IDs", window.commit_variable_ids, np.arange(a[1], end[1]))
            invariant("window H", local.toarray(), H)
            invariant("window O", self.model.O[:, window.variable_ids].toarray(),
                      source_O[:, a[1]:b[1]])
            invariant("window priors", expected_priors.view(np.uint64), priors.view(np.uint64))
            invariant("window residual input", result, residual)
            invariant("window committed correction", commits, correct[:, a[1]:end[1]])
            invariant("window retiring residual", retiring,
                      _parity(self.model.H[a[0]:end[0]], correct) ^ detectors[:, a[0]:end[0]])
            invariant("window invalid-syndrome count", full_flags[i], full_invalid_count)

        def record_final(correct, flagged, logical):
            invariant("final correction", correction, correct)
            invariant("final observables", predicted, _parity(self.model.O, correct))
            invariant("final syndrome failure", invalid, flagged)
            invariant("final logical failure", mismatch, logical)

        # Capture the source's globally ordered O for independent window O checks.
        def capture_plan(*args):
            nonlocal source_O
            source_O = args[2]
            record_plan(*args)

        source_O = None
        for name, callback in (
            ("_record_plan", capture_plan), ("_common_samples", source_samples),
            ("_record_window", record_window), ("_record_final", record_final),
        ):
            setattr(self.driver, name, callback)
        with redirect_stdout(io.StringIO()):
            self.driver.sliding_window_decoder(**POINT, W=W, F=F, num_shots=count)
        return ChunkResult(
            start, stop, int(mismatch.sum()), int(invalid.sum()), int((mismatch & ~invalid).sum()),
            int((mismatch | invalid).sum()), tuple(f[-1] for f in flags), tuple(full_flags),
            time.perf_counter() - before, count * len(windows) * 2,
            count * len(windows) if replay is not None else 0,
        )


def _initialize_worker(source_dir, native_plan):
    global _WORKER
    _WORKER = Comparison(source_dir, native_plan)


def _compare_worker(task):
    return _WORKER.compare(*task)


def _estimate(events, count, rounds=6):
    ci = binomtest(events, count).proportion_ci(confidence_level=0.95, method="exact")
    def normalise(p):
        return 1 - (1 - p) ** (1 / rounds)
    block = events / count
    return {
        "events": events, "shots": count, "block": block,
        "block_ci95": [ci.low, ci.high], "per_round": normalise(block),
        "per_round_ci95": [normalise(ci.low), normalise(ci.high)],
    }


def _receipt(start, stop, W, F, batches, seconds, model):
    expected = start
    windows = plan_windows(model, W, F)
    for batch in batches:
        if batch.start != expected:
            raise ValueError("Reference chunk global shot IDs are duplicated or missing")
        expected = batch.stop
    if expected != stop:
        raise ValueError("Reference coverage did not reach the requested source block boundary")
    count = stop - start
    totals = {name: _estimate(sum(getattr(batch, key) for batch in batches), count) for name, key in (
        ("E", "logical"), ("U", "invalid"), ("W", "valid_wrong"), ("F", "union"),
    )}
    return {
        "source_shot_ids": [start, stop], "sample_size": count,
        "W": W, "F": F, "window_commit_blocks": [w.committed_blocks for w in windows],
        "window_invalid_counts": list(map(sum, zip(*(b.window_invalid for b in batches), strict=True))),
        "window_full_invalid_counts": list(
            map(sum, zip(*(b.window_full_invalid for b in batches), strict=True))
        ),
        "mismatched_pairs": 0, "counts_and_intervals": totals, "wall_seconds": seconds,
        "decoder_calls": sum(batch.decoder_calls for batch in batches),
        "native_replayed_windows": sum(batch.native_replayed_windows for batch in batches),
        "chunks": [asdict(batch) for batch in batches],
    }


def _save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, allow_nan=False, sort_keys=True, indent=2) + "\n")
    temporary.replace(path)


def _write_fixtures(comparison, directory, source_receipt):
    directory.mkdir(parents=True, exist_ok=True)
    H, O = comparison.model.H, comparison.model.O
    model_path = directory / "reference_bb72_model.npz"
    np.savez_compressed(
        model_path, H_indices=H.indices, H_indptr=H.indptr, H_shape=H.shape,
        O_indices=O.indices, O_indptr=O.indptr, O_shape=O.shape,
        priors=comparison.model.priors, source_column_ids=comparison.column_ids,
        blocks=comparison.model.blocks, detector_map=comparison.model.detector_map,
    )
    circuit_path = directory / "reference_bb72_sector.stim"
    circuit_path.write_text(str(comparison.circuit) + "\n", encoding="utf-8")
    fixture_path = directory / "reference_bb72_pairs.npz"
    detectors, truth = comparison.pairs(0, 1024)
    np.savez_compressed(
        fixture_path, shot_ids=np.arange(1024, dtype=np.int64),
        detectors=np.packbits(detectors, axis=1, bitorder="little"),
        observables=np.packbits(truth, axis=1, bitorder="little"),
        detector_count=detectors.shape[1], observable_count=truth.shape[1],
    )
    patch_path = directory / "gong_reference_driver.patch"
    patch_path.write_bytes((comparison.source_dir / patch_path.name).read_bytes())
    receipt = {
        "source": source_receipt, "provider_circuit": comparison.profile.manifest,
        "reference_sampler": asdict(comparison.sampler.identity),
        "sample_set_id": comparison.sampler.sample_set_id,
        "reference_dem_sha256": sha256(str(comparison.dem).encode()).hexdigest(),
        "source_matrix_arithmetic": "float64 additive sum in first-occurrence source signature order",
        "source_column_order": "lexicographic (first block, last block, original source column ID)",
        "files": {
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in (model_path, circuit_path, fixture_path, patch_path)
        },
    }
    _save_json(directory / "reference_bb72_fixture_manifest.json", receipt)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Gong checkout containing the pinned object")
    parser.add_argument("--output", type=Path, required=True, help="Ignored reference output directory")
    parser.add_argument("--fixtures", type=Path, help="Directory for the checked BB72 model and paired samples")
    parser.add_argument("--workers", type=int, default=3, choices=(1, 2, 3))
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--stage", choices=("debug", "gate", "all"), default="all")
    parser.add_argument("--native-plan", action="store_true",
                        help="Replay the selected per-window candidates through the compiled commit path")
    args = parser.parse_args(argv)
    if not 1 <= args.batch <= 256:
        parser.error("--batch must lie in [1, 256]")
    start = time.perf_counter()
    output = args.output.resolve()
    source_dir = output / "upstream"
    sources = extract_sources(args.source.resolve(), source_dir)
    comparison = Comparison(source_dir, args.native_plan)
    package_versions = {
        name: importlib.metadata.version(name)
        for name in ("ldpc", "qec-decoder-sim", "stim", "numpy", "scipy")
    }
    import ldpc
    receipt = {
        "schema_version": 1, "status": "RUNNING", "sources": sources,
        "software_versions": package_versions, "python": sys.executable, "ldpc_origin": ldpc.__file__,
        "point": POINT, "reference_rng": asdict(comparison.sampler.identity),
        "sample_set_id": comparison.sampler.sample_set_id, "workers": args.workers,
        "cpu_affinity": sorted(os.sched_getaffinity(0)), "batch": args.batch,
        "stages": {},
    }
    if args.native_plan:
        from . import _sliding_native
        extension = Path(_sliding_native.__file__)
        receipt["native_extension"] = {"path": str(extension), "sha256": sha256(extension.read_bytes()).hexdigest()}
    plan = [("debug", 0, 256, 3, 1)]
    if args.stage in ("gate", "all"):
        plan = [("conformance", 0, 1024, 3, 1), ("wide", 0, 64, 4, 1),
                ("stride_tail", 0, 64, 3, 2)]
    if args.stage == "all":
        plan.append(("independent_sanity", 1024, 5120, 3, 1))
    path = output / "reference_receipt.json"
    _save_json(path, receipt)

    def execute(compare_many):
        for name, first, last, width, stride in plan:
            before = time.perf_counter()
            tasks = [(a, min(a + args.batch, last), width, stride) for a in range(first, last, args.batch)]
            batches = list(compare_many(tasks))
            evidence = _receipt(first, last, width, stride, batches, time.perf_counter() - before,
                                comparison.model)
            receipt["stages"][name] = evidence
            print(f"{name}: zero discrepancies across {evidence['sample_size']} paired BB72 shots; "
                  f"E={evidence['counts_and_intervals']['E']['events']} "
                  f"U={evidence['counts_and_intervals']['U']['events']}", flush=True)
            _save_json(path, receipt)
            if name == "conformance" and args.fixtures is not None:
                receipt["fixtures"] = _write_fixtures(comparison, args.fixtures.resolve(), sources)

    try:
        if args.workers == 1:
            execute(lambda tasks: (comparison.compare(*task) for task in tasks))
        else:
            from multiprocessing import get_context

            with ProcessPoolExecutor(
                max_workers=args.workers, mp_context=get_context("spawn"),
                initializer=_initialize_worker, initargs=(source_dir, args.native_plan),
            ) as pool:
                execute(lambda tasks: pool.map(_compare_worker, tasks))
        receipt["status"] = "PASS"
    except BaseException as exc:
        receipt.update(status="FAIL", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        receipt["wall_seconds"] = time.perf_counter() - start
        _save_json(path, receipt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
