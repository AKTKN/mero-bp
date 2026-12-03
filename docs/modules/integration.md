# Native simulator adapter

The optional adapter imports the pinned native simulator. The core package can be imported independently.

## Files and ownership

`python/mero_bp/integrations/qec_decoder_sim.py` supplies the external factory. `python/mero_bp/benchmark/run.py` supplies launch and profile validation. `scripts/run_native.py` sets math-library thread ceilings before importing either package.

## Interface

`create_decoder(view, parameters)` accepts the native `PreparedView` and the frozen scientific parameter mapping. It returns a decoder whose `decode_batch` takes projected `bool[B,M]` and returns `DecoderBatch` with boolean predictions of shape `(B,K)`, float64 costs of shape `(B,)`, `uint32[B]` iterations and `bool[B]` convergence. The native descriptor declares raw input and batch invariance. The cost artifact hashes raw DEM text, original ordered probabilities and sparse H/O topology. It identifies the integer and float byte representations used for hashing.

## Invariants

The native loader uses `DecoderRequirements(decomposed=False)` and `dem_matrices` preserves the raw mechanism order and all observable rows. The core checks the prior range and computes the weight from the original prior of each selected mechanism. The adapter owns one decoder and uses `get_detail=False`. Its output boundary requires one native immutable copy of the compact predictions, cost and metadata. Resource estimates must also account for the native task buffer, IPC copies and truth array. Native runtime handles sampling, projection, task scheduling and checkpoint publication.

## Verification and resources

`tests/integration/test_native.py` exercises the real loader, prior cost, core equivalence, malformed workspace limits, both standard minimal configurations, serial and process replay, partial resume coverage and PBS preflight. It also checks both native admission limits under a slow sink, a worker crash and retry, coordinator death around durable publication, CLI SIGTERM drain, writer exclusion and native compaction. `tests/integration/test_analyze.py` compares metric functions to the pinned upstream analyzer and exercises coverage and count reduction over actual native replicas. Run both with `python -m pytest -q tests/integration` in the pinned environment from the repository root.

## Implementation record

Run a bounded configuration using `python scripts/run_native.py configs/smoke_surface_minimal.yaml --pilot`. Add `--preflight --report output.json` to prepare real models without taking shots. Preflight runs in a disposable process. The PBS context supplies private scratch when applicable. `--scratch-base` explicitly supplies a private staging parent for other hosts. Add `--receipt` to verify a specific deployment during a pilot. The driver passes SIGINT and SIGTERM through the native stop callback and lets admitted work drain before exiting.

Production requires `--profile path/to/profile.json --receipt path/to/receipt.json`. The profile extends `configs/cluster_budget.example.json` with `constructor_peak_bytes`, `mero_wheel_sha256`, `simulator_wheel_sha256` and a JSON `measurement_identity` obtained from `mero_bp.benchmark.run.measurement_identity(spec)`. It binds the measured execution controls to the installed build, point, view, model, normalized parameters, exact workspace ledger and CPU model. Replica seeds, shot counts up to `shots_per_run` and paths can vary. The loaded receipt supplies schema version 1, package digests from `installed_identity()`, the source commit and both wheel hashes. The driver verifies the installed simulator package against the pinned package digest, checks resource headroom and staging/output space, and sends the checked per-instance workspace cap through `MERO_MAX_WORKSPACE_BYTES`. The cap environment is restored on exit.

See `docs/source_audit/implementation_contract_check.md` for the independent simulator source check and `docs/phase_results/phase_05.md` for execution evidence.
