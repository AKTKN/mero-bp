# Implementation environment and upstream contract check

The adjacent `qec-decoder-sim` checkout was clean on `main` at `ab548e71034f02f7458d0dd035e20768a6c8b319`. Local `origin/main` resolved to the same commit. The installed simulator identifies as 0.1.0 and came from a local wheel with SHA-256 `6ce9a99c07b5afb04df812c6b6f2216632f4e0a42afd28c4d00366c208b56ab6`. Its 202 shipped files under `qec_decoder_sim` matched the clean pinned checkout byte for byte. The checkout's `circuits/gen_noisemodel.md` was outside the wheel's package-data selection. The local wheel provenance does not include a VCS commit, so deployment identity needs a separate pin-to-wheel receipt.

## Executed checks

- `python scripts/validate_setup.py --with-simulator` with the `qec-decoder-sim` conda interpreter passed. It parsed all six YAMLs and verified five reference checksums and two NPZ archive CRCs.
- With `OPENBLAS_NUM_THREADS=1`, `python -m pytest -q -p no:cacheprovider tests/benchmark/test_models.py tests/benchmark/test_adapters.py tests/benchmark/test_dem.py tests/benchmark/test_sampling.py tests/benchmark/test_config.py` from the adjacent simulator checkout passed 61 tests in 0.48 s.
- `ExperimentSpec.from_yaml`, `build_circuit`, `prepare_circuit(..., DecoderRequirements(decomposed=False))` and `dem_matrices(view.raw_dem)` prepared all 22 configured point/view pairs across the six YAMLs. Each view had no decomposed artifact. Its H/O rows matched the view detector and observable counts. Column counts matched the prior count. All extracted probabilities were finite and strictly in `(0, 0.5)`.
- A headless render using `rsmf.setup(r'\documentclass[twocolumn,10pt]{revtex4-2}')` and `formatter.figure(wide=True, aspect_ratio=0.55)` produced a 7.08 by 3.894 inch figure. `pdfinfo` reported a 509.76 by 280.368 point PDF. `pdftocairo -png -singlefile` produced its 1062 by 585 pixel PNG. This was a plotting prerequisite probe with synthetic points.

| Fixed model | M | N | E = nnz(H) | K | F = nnz(O) |
|---|---:|---:|---:|---:|---:|
| Surface d=3 xyz | 24 | 219 | 564 | 1 | 35 |
| Surface d=3 z_only | 16 | 55 | 94 | 1 | 8 |
| Surface d=5 z_only | 72 | 301 | 566 | 1 | 18 |
| BB72 xyz | 432 | 16,164 | 91,116 | 12 | 30,863 |
| BB72 z_only | 252 | 2,592 | 8,856 | 12 | 5,358 |

The conda interpreter was CPython 3.12.16 with NumPy 2.5.5, SciPy 1.18.1, Stim 1.16.0, PyArrow 26.0.1, PyYAML 6.0.3, matplotlib 3.11.2, rsmf 0.2.1 and pytest 9.2.0. `pybind11` and `scikit-build-core` were missing at the initial probe. The host exposed GCC 11.4.0, CMake 3.22.1, TeX Live RevTeX and Poppler. Native discovery reported affinity 20 and a conservative 2 GiB memory fallback without a recognized job allocation. The user authorized up to eight cores. The workspace and `/tmp` were on ext4. `/dev/shm` was tmpfs.

## Adapter details verified in source

- `benchmark.adapters.compile_decoder(DecoderSpec(adapter, parameters, metadata), view)` imports the inspectable `module:factory`. It gives the factory a frozen parameters mapping and validates descriptor type and exact metadata name set. `create_decoder.requirements = DecoderRequirements(decomposed=False)` avoids the default decomposed artifact request for external factories.
- `benchmark.dem.dem_matrices` enumerates flattened raw errors in order, cancels repeated targets per mechanism and preserves detectorless logical mechanisms. It returns CSR H/O and ordered `float64` priors. Native `PointExecutor.evaluate` unpacks the sampled detector block and projects it with the stored detector map before the factory result receives `decode_batch(projected)`.
- `benchmark.models.DecoderBatch` requires boolean estimates of shape `(B, K)` with `K >= 1`, `float64` costs of shape `(B,)` and metadata conforming to the descriptor. It takes contiguous read-only owned copies and revalidates upon pickle reconstruction. The native task output buffer and `EvaluatedBatch` add bounded copies. Native observations report process RSS and do not enforce a memory limit.
- `benchmark.api._prepare` checks an optional `weight_artifact` against the cost model SHA-256. Its canonical encoding is `json.dumps(..., sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")`. Source identity includes the inspectable factory and files ending in `.py`, `.so` or `.pyd` beneath the external package.
- `benchmark.api.preflight` constructs real models and decoders. `benchmark.runtime.scratch.pbs_scratch` selects a private subdirectory of an absolute PBS `TMPDIR` when there is sufficient space. `run(spec, revision=..., on_progress=..., stop_requested=...)` takes an exclusive native run lock and executes/resumes with native buffering and validated coverage. Its progress callback emits `preflight`, task and point events, `commit` and drain events. Native allocation planning uses generic allowances for external adapters.
- `open_run(path).iter_batches(decoder=..., mode=...)` reads committed native batches lazily. `statistics.count_batch` provides mismatch and per-observable counts over every row and reads only `relay_bp.converged` for the generic convergence count. MERO must separately count `mero_bp.converged`. The native family analyzer supplies the parity and block-survival transform reference and drops both transformed parity interval endpoints when the raw upper bound exceeds 0.5.

These checks cover the installed simulator, model preparation and plotting prerequisites. Actual MERO preflight, decoding, interruption/resume, resource measurements and smoke figures require the implementation phases.
