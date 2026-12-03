# Integration audit: merged main

Inspected source: `AKTKN/qec-decoder-sim`, branch `main`, commit `ab548e71034f02f7458d0dd035e20768a6c8b319`, 2026-12-04. The previous reference was `feat/code-family-extension@81672c938bb7dc2c7fd3cfa9223eb44c83d3a3ae`.

## 1. Decoder interface remains compatible

`models.py`, `dem.py`, `sampling.py`, `serial.py`, and `statistics.py` are byte-identical to the previous reference. The surface and Gong BB provider implementation files are unchanged. Existing MERO numerical specifications, golden fixtures, seed policy, factory signature and output schema therefore do not require an algorithm change.

The importable factory is `mero_bp.integrations.qec_decoder_sim:create_decoder(view, parameters)`. Declare `create_decoder.requirements = DecoderRequirements(decomposed=False)`: external factories without this attribute still default to requiring strict decomposition. `PreparedView` provides serialized raw DEM and dimensions; the worker already projects full-model detector samples into the requested view.

Return a decoder with `descriptor: DecoderDescriptor` and `decode_batch(detectors: bool[B,M]) -> DecoderBatch`. Required payloads are `estimated_obs_value: bool[B,K]`, `correction_weight: float64[B]`, `mero_bp.iterations: uint32[B]`, and `mero_bp.converged: bool[B]`. The descriptor must set `dem_kind="raw"`, `batch_invariant=True` after invariance testing, the exact metadata schema, and original-prior correction weight semantics. Native `PreparedView`/`DecoderBatch` require at least one observable; the general MERO package may independently support zero observables.

`DecoderBatch` copies inputs into owned, C-contiguous, read-only arrays. Pickle reconstruction validates and copies again. `EvaluatedBatch` also owns its truth array. These are deliberate copies to include in the memory budget; returning a view of a mutable C++ workspace is not a supported optimization.

Native worker calls supply only the detector batch. No true fault, truth observable, iteration budget, native shot ID or sample offset is passed to the decoder method. Keep the existing deterministic syndrome-content key for the native adapter; explicit shot IDs remain a direct MERO API feature. Native sampled/stored shot IDs are nonnegative signed int64, while the MERO direct RNG accepts checked uint64 IDs.

Sources: [models](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/models.py), [factory and requirements](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/adapters/__init__.py), [worker projection](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/serial.py).

## 2. Main additions that change setup documentation

The new function is imported as `from qec_decoder_sim.benchmark.api import preflight`. It is not exported by `qec_decoder_sim.benchmark.__init__`. The CLI supports `qec-benchmark preflight CONFIG` and `qec-benchmark run CONFIG`. Both paths use the PBS scratch resolver; direct `api.run` does not implicitly enter that context manager. The Python wrapper must either resolve scratch explicitly or deliberately use the native context manager.

Preflight calls `_prepare`: it constructs every circuit/DEM and instantiates actual decoders to obtain descriptors and resource estimates. A MERO setup placeholder cannot pass a real preflight. Call YAML parsing separately for configuration syntax. Preflight returns run ID, package origin/environment, per-point resource policies, available output bytes and estimated uncompressed writer-row bytes; it does not execute shots or establish measured MERO workspace/RSS bounds.

Main adds `runtime_observations.json`, PBS allocation and scratch handling, wheel/provenance verification, the `analysis` optional dependency group, and paper-Relay reproduction components. Only the first four infrastructure additions and analysis extra concern this MERO-only package. Do not install or implement additional decoders merely because the upstream full-cluster installer includes them. `benchmark.deployment` record/verify is tailored to its runtime/Relay/Chromobius receipts; adapt the installed-wheel verification pattern for a MERO-specific receipt rather than treating that command as a generic MERO verifier.

Sources: [API](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/api.py), [CLI](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/__main__.py), [packaging](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/pyproject.toml), [deployment](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/deployment.py).

## 3. Supported resource configuration

Execution keys are `cpus`, `memory_limit`, and `tuning.{task_shots,decoder_microbatch_shots,max_in_flight_tasks}`. Storage keys are `path`, `format`, `scratch_directory`, `checkpoint_interval`, `compaction`, `save_detectors`, and `tuning.{row_group_bytes,segment_bytes,writer_buffer_bytes}`. Byte limits accept positive integers or binary strings such as `2GiB`; checkpoint intervals accept seconds or forms such as `10m`. `save_detectors` must remain false. These tuning values affect runtime policy, not the scientific configuration identity.

Native sampling uses fixed 256-shot blocks and seed scheme 1. Requested decoder microbatches must fit a sampling block. Set `batch_invariant=True` only after demonstrating equality across direct scalar, batch, reorder, chunk and spawn executions. CPU budgets include the coordinator; a budget of two permits at most one worker. External memory estimation is based on serialized DEM bytes and generic scratch widths. It does not introspect MERO's C++ graph, history rings or workspace; measured/conservative MERO bounds must supplement it.

Sources: [configuration](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/config.py), [resource policy](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/runtime/resources.py), [sampling](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/sampling.py).

## 4. DEM and scientific identity

Use `dem_matrices(view.raw_dem)` to obtain CSR H/O and priors. Each ordered flattened raw error instruction supplies one variable; incidence repeats cancel modulo two, logical-only columns remain, and raw decomposition separators are rejected. Strict native model generation uses `ignore_decomposition_failures=False`, `approximate_disjoint_errors=False`, `allow_gauge_detectors=False`, and `flatten_loops=False`. Validate MERO's strict probability domain after extraction; do not silently clip priors or merge model variables.

The corrected-weight descriptor remains `prior_log_odds_sum`, `dem_mechanism`, `raw_dem`, natural logarithm and a model hash. If the decoder exposes `weight_artifact`, upstream serializes it with sorted compact JSON and requires its SHA256 to equal `descriptor.correction_weight.model_hash`. Native manifests additionally hash external Python/native package source files and include dependency/build identity. A source or wheel change requires a distinct run identity; preserve previous completed data rather than mutating its scientific manifest.

Sources: [DEM conversion](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/dem.py), [identity and manifest](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/api.py).

## 5. Analysis integration

Native `statistics.count_batch` still looks up only `relay_bp.converged`. For a MERO result, native `nonconverged_count` is `None`, even when the MERO metadata contains failures. The MERO streaming analyzer must read `mero_bp.converged` explicitly. It must retain endpoint logical mismatch on all shots as the logical-error measure and report syndrome nonconvergence separately.

The existing rate formulas remain unchanged: surface single-observable parity normalization and BB multi-observable block-survival normalization. BB72 has 12 observable columns; neither divide the block error rate by 12 nor substitute the new paper-Relay Sinter-piece metric. The native analyzer examples contain family/decoder-specific assumptions; implement a thin MERO analyzer against `open_run(...).iter_batches(...)` rather than invoking those hard-coded report scripts unchanged.

Sources: [statistics](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/statistics.py), [family analysis](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/examples/code_family/analyze.py).

## 6. Executed checks

All four prior setup YAMLs parsed under main. The seven highest-p surface/BB72 view models were generated using native providers and strict raw-only preparation. Dimensions, H/O ordering and finite priors in `(0,0.5)` passed. Concrete supported execution/storage tuning values parsed while preserving science ID. A two-row native MERO-shaped output passed schema, immutability and pickle ownership checks. A 513-shot native sampler test passed cache/order invariance, fixed-block/final-partial-block and cache-byte bounds. The controlled endpoint also reproduced the native nonconvergence namespace limitation.

Additionally, the upstream tests in `test_models.py`, `test_dem.py`, `test_adapters.py`, `test_config.py` and `test_sampling.py` passed: **61 tests**. A pytest plugin emitted a deprecation warning, unrelated to numerical behavior. These are simulator contract tests. No MERO factory import, MERO C++ numerical implementation, native MERO preflight/run, production cluster load test or plot rendering was performed by this audit.

Machine-readable records: `source_inventory.json`, `api_contract.json`, `branch_migration.json`, `config_and_contract_validation.json`, and `upstream_contract_tests.json`.
