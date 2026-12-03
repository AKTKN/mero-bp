# Phase 5 — Native qec-decoder-sim integration

Implement against the user-selected `main` commit in `configs/upstream_lock.json`. Read the actual pinned source and `docs/integration_contract.md`. Delegate factory implementation, independent adapter/schema tests and source-contract verification separately. No modification of the external repository is required.

## Work

Create `mero_bp.integrations.qec_decoder_sim:create_decoder`. The external factory accepts `(PreparedView, parameters)` and returns an object with the exact DecoderDescriptor and decode_batch contract. Set `create_decoder.requirements = DecoderRequirements(decomposed=False)` so the strict raw DEM is used.

Reuse `qec_decoder_sim.benchmark.dem.dem_matrices(view.raw_dem)`; preserve raw mechanism column order, original priors and all observable rows. The detector batch is already projected to the selected view. Do not project again, merge detector-identical mechanisms, use the legacy converter, or inspect observable truth.

Return `DecoderBatch(estimated_obs_value=..., correction_weight=..., metadata=...)` with bool[B,K], float64[B], uint32[B] under `mero_bp.iterations`, and bool[B] under `mero_bp.converged`. Define the MetadataSchema and original-prior CorrectionWeightSpec correctly. Make model/weight artifact hashes consistent with actual arrays, configuration and representation. Use get_detail=False. Declare batch_invariant=True only after direct split/order/process checks.

Implement a thin spawn-safe driver using public `ExperimentSpec.from_yaml`, `run`, `open_run` and lazy `iter_batches`. Reuse the native sampler, scheduler, storage, checkpoint/resume and process/thread controls. Do not create a replacement collector, DEM parser or simulation engine. Use actual `benchmark.api.preflight` when the MERO factory exists. Explicitly enter the native PBS scratch context or resolve private scratch in the import-based driver; direct run() does not do so. Read the source-audited main resource and storage limits before exposing cluster execution.

Create a small analyzer skeleton over committed native batches. The upstream generic nonconvergence counter recognizes a Relay-specific name; count `mero_bp.converged` directly under its own namespace. Preserve observable mismatch, syndrome nonconvergence and valid wrong-logical outcomes as separate statistics.

## Required real checks

1. Compile the factory through the actual native adapter loader, not a local mock. Verify raw-only preparation, model/weight hash, metadata declaration, exact dtypes and arrays.
2. Test core/native equivalence on known inputs with omitted-ID semantics, and test explicit-ID historical replay through the standalone API separately.
3. Parse the supplied minimal YAML files, construct standard surface and Gong BB72 providers, and assert actual detector/observable dimensions and positive finite priors. No homemade substitute circuits.
4. Execute both minimal native configs, including xyz and z_only. The archive already contains configuration/preparation checks only; this phase must run real MERO decoding.
5. Repeat a bounded case with different microbatch/task boundaries and serial versus process execution; compare committed outputs by IDs. Check that descriptor batch invariance is true in fact.
6. Exercise a bounded interrupt/resume using the native API; verify no duplicated/missing committed ranges. Confirm saved iteration/convergence metadata can be read lazily.
7. Recheck original-prior correction costs from a few detailed standalone decodes and the view's sparse matrices; do not save every marginal.

## Gate

Parent verifies actual tiny run data and code, test results and memory use. Store compact integration manifests/counts and document native factory usage. Commit/push the accepted phase and proceed to optimization. Do not interpret these tiny runs as final accuracy curves.

## Merged-main and cluster gate

Implement the thin planned Python runner with source/wheel identity checks, exact native config parsing, explicit scratch resolution, signals, bounded progress and native run/open_run. Implement one-point/view production validation and a resource-profile gate; unmeasured/stale profiles do not authorize production settings. Test runtime tuning changes preserve sampled outcomes. Count MERO convergence metadata explicitly. Verify native interruption/resume and one-owner paths using bounded real MERO data. The source-audit probe is not a substitute.
