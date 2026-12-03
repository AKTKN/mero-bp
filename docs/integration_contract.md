# Native benchmark integration audit for MERO-BP

Inspection date: 2026-12-04. User-selected target: `main`, inspected merged main tip `ab548e71034f02f7458d0dd035e20768a6c8b319`, repository `https://github.com/AKTKN/qec-decoder-sim.git`. This exact commit was checked out and inspected independently. Its public native benchmark interfaces, standard circuit providers, strict DEM extraction, deterministic sampling and plotting conventions are the integration target.

Use the native metadata-aware benchmark API at this pin.

## 1. External decoder entry point

The new benchmark supports an importable `module:factory` directly. The proposed MERO entry point is `mero_bp.integrations.qec_decoder_sim:create_decoder`.

```python
def create_decoder(
    view: PreparedView, parameters: Mapping[str, object]
) -> Decoder: ...

create_decoder.requirements = DecoderRequirements(decomposed=False)
```

The `requirements` attribute is necessary: an external factory without it defaults to requesting a decomposed DEM. MERO uses the raw DEM and should request no decomposed derivative. The factory must be ordinary inspectable Python source so the benchmark can record its identity. The `mero_bp` top-level import must remain usable without qec-decoder-sim; import this optional dependency only inside the integration module.

The agreed standalone constructor is `MeroBPDecoder(H, O, prior, *, parameters=None, get_detail=False, prior_format="probability")`. Its result fields are `estimated_observables`, `correction_weight`, `iterations`, `converged`, and optional `marginals`. The adapter maps `estimated_observables` to the native field `estimated_obs_value`. Its factory must normalize the frozen parameter mapping without mutating the supplied mapping or sharing mutable decoder state between workers.

The current resource extension adds optional `io_policy=None` and `max_workspace_bytes=None` keywords, as specified in python_api.md. Native `parameters` remains the scientific decoder configuration. For the cluster-only capacity limit, the MERO driver explicitly supplies the validated process environment value `MERO_MAX_WORKSPACE_BYTES`; the factory passes it to the constructor. There is no native resource-hint API at this pin. Test missing/malformed/oversized values and environment restoration; no package-import side effect is permitted.

The factory receives a `PreparedView` with fields `mode`, `num_detectors`, `num_observables`, `detector_map`, `raw_dem`, `decomposed_dem`, `model_hash`, and `color_coordinates`. The raw model is serialized text, already projected to the selected view. Its detector indices are local to that view. The native runner projects sampled full-detector rows using `view.detector_map` before calling the decoder. The adapter must not project again and must never read the actual observables.

The returned object must expose a `DecoderDescriptor` and:

```python
def decode_batch(self, detectors: np.ndarray) -> DecoderBatch: ...
```

Here `detectors` is unpacked `bool[B,M]`. The result has:

| Native field | Shape/dtype | MERO meaning |
|---|---|---|
| `estimated_obs_value` | `bool[B,K]` | `O @ correction mod 2` |
| `correction_weight` | `float64[B]` | Sum of original prior log odds over the selected raw DEM mechanisms |
| `metadata["mero_bp.iterations"]` | `uint32[B]` | Number of executed MERO iterations; zero is valid for initialization-time convergence |
| `metadata["mero_bp.converged"]` | `bool[B]` | Returned correction satisfies the supplied syndrome |

Use `MetadataSchema` with those two names and dtypes. The YAML metadata list must exactly match the descriptor's declared fields. The benchmark validates all batch dimensions and dtypes. `DecoderBatch` takes owned immutable copies, so factor that bounded output copying into memory measurements. Its current contract requires at least one observable; the core MERO API may independently support zero-observable graphs.

The descriptor is:

```python
DecoderDescriptor(
    correction_weight=CorrectionWeightSpec(
        formula="prior_log_odds_sum",
        variable_domain="dem_mechanism",
        probability_source="raw_dem",
        model_hash=weight_model_hash,
    ),
    metadata_schema=MetadataSchema((
        MetadataField("mero_bp.iterations", "uint32"),
        MetadataField("mero_bp.converged", "bool"),
    )),
    dem_kind="raw",
    batch_invariant=True,
)
```

Set `batch_invariant=True` after testing single/batch/split/process consistency. Otherwise the runtime deliberately reduces calls to one shot. Keep `get_detail=False` in benchmark adapters: final marginals are available through the standalone API for requested diagnostic calls, not saved for every benchmark shot.

Sources: [native adapter factory](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/adapters/__init__.py), [array and protocol models](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/models.py), [external example](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/examples/surface_memory_z/external_client.py).

## 2. Reuse existing DEM extraction

Use `qec_decoder_sim.benchmark.dem.dem_matrices(view.raw_dem)`. Its result has `H: csr_matrix[M,N]`, `O: csr_matrix[K,N]`, and `priors: float64[N]`. One column corresponds to each flattened original DEM error instruction; no detector-only merging occurs. Repeated detector/observable incidences cancel modulo two. Detectorless logical mechanisms remain. Relative IDs and repeat expansion are handled by `Stim.DetectorErrorModel.flattened()`.

This converter rejects decomposition separators `^`, which is consistent with its raw-model contract. Do not replace it with the legacy BeliefMatching conversion or add a second custom parser for this integration. Test raw model fixtures and assert the constructor receives exact column order, priors and shapes. The converter accepts probability endpoints `[0,1]`; the adapter must apply the MERO core's documented prior validation/normalization policy. Standard surface/BB smoke models should be checked to fall inside that core-supported domain during preflight.

The benchmark creates its DEMs with strict options: `ignore_decomposition_failures=False`, `approximate_disjoint_errors=False`, `allow_gauge_detectors=False`, and `flatten_loops=False`. Request `decomposed=False` through the adapter requirements. Do not soften these options to make a smoke test pass.

The mandatory correction weight is

\[
w(\widehat e)=\sum_{i:\widehat e_i=1}\log\frac{1-p_i}{p_i}.
\]

Use the original probabilities and returned correction, excluding memory, clipping and bias from the cost. Keeping raw columns unmerged makes its variable domain unambiguous. Compute it natively while the final correction is available so the benchmark need not export a dense `B x N` correction array just to sum costs. This scalar is useful even when `get_detail=False`.

An optional `weight_artifact` property should identify raw DEM hash, mechanism order, CSR matrix hashes, ordered float64 prior hash, and representation version. If supplied, its canonical compact sorted JSON SHA-256 must equal `descriptor.correction_weight.model_hash`; the benchmark checks this before saving. Otherwise a reproducibly defined model hash still belongs in the descriptor. The source inventory for external factories hashes `.py`, `.so`, and `.pyd` files recursively under their top-level package, covering the MERO extension binary as well as its wrapper.

Sources: [strict DEM and matrix extraction](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/dem.py), [raw-cost adapter example](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/adapters/relay.py), [identity/preparation implementation](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/api.py).

## 3. Run from the MERO repository through the public API

```python
from pathlib import Path
from qec_decoder_sim.benchmark import ExperimentSpec, open_run, run

def main(config_path: Path):
    spec = ExperimentSpec.from_yaml(config_path)
    result = run(spec)
    committed = open_run(result.path)
    for batch in committed.iter_batches(decoder="mero_bp", mode="z_only"):
        predictions = batch.decoder.estimated_obs_value
        iterations = batch.decoder.metadata["mero_bp.iterations"]
        converged = batch.decoder.metadata["mero_bp.converged"]
        # Aggregate this bounded committed batch; do not collect all batches in a list.

if __name__ == "__main__":
    main(Path("configs/smoke_surface.yaml"))
```

`run(spec, *, revision=None, on_progress=None, stop_requested=None)` executes or resumes. `open_run(path)` returns a lazy `RunResult`; `iter_batches(*, decoder=None, mode=None)` yields committed `EvaluatedBatch` objects. Each batch contains `sample_set_id`, `decoder_case_id`, contiguous `shot_start/shot_stop`, `shot_id`, the decoder result, and actual observable truth. Use `logical_mismatch` or `statistics.count_batch` for endpoint mismatch counts.

Do not create a second scheduler, sampling implementation, checkpoint system or Parquet schema. Existing runtime behavior provides deterministic sampling, bounded process workers, native microbatch calibration, one-thread limits, atomic committed ranges, resume identity verification, and result readers. The standalone core still provides its requested `decode` and `decode_batch` APIs independently.

The runtime's current `statistics.count_batch` recognizes nonconvergence specifically under `relay_bp.converged`. MERO metadata is saved correctly but the generic nonconvergence summary will be `None`. MERO's small analyzer should count its own `mero_bp.converged` field over committed batches while reusing the native mismatch counts. Do not impersonate the Relay namespace or change upstream code for this purpose.

## 4. Standard circuits and concrete minimal configurations

The new standard surface provider is Stim's `surface_code:rotated_memory_z`, not the legacy Chromobius-style builder. The schema-version-1 configuration names the generator `stim.surface_code.rotated_memory_z`, selects distances/rounds, and resolves all four Stim noise knobs to the chosen physical error probability: `after_clifford_depolarization`, `before_round_data_depolarization`, `before_measure_flip_probability`, and `after_reset_flip_probability`. `rounds: distance` uses each distance as the memory length. Views `xyz` and `z_only` share full-model samples; the latter projects onto semantically identified Z detectors.

The standard BB provider is `builtin.gong_bb_memory`, provider version 1, under schema version 2. Select `codes: [bb72]`, `rounds: nominal_distance`, `memory_basis: Z`, `noise_profile: gong.ibm_circuit_noise.v1`, and `hzh: false`. This resolves to 72 data qubits, 12 logical observables and 6 rounds. Internally the provider constructs the full physical circuit with `use_both=True`, then view projection supplies xyz or z-only input to the decoder. Do not manually replace this with the older `use_both=False` constructor.

The included `configs/smoke_surface_minimal.yaml` and `configs/smoke_bb72_minimal.yaml` are concrete 32-shot-per-point integration fixtures, two p values, and both views. They select only MERO-BP. They are intended to become execution-ready when the named factory exists. The final figure sweep should raise the declared fixed shot counts and choose the requested p grid through configuration; it should not add comparator decoder implementations or a new model search.

These two configs were parsed against the inspected main revision and their first p=.001 physical point was constructed and prepared in a private environment using Stim 1.16.0. Surface d=3,r=3 produced xyz `H(24,219), O(1,219), E=564` and z-only `H(16,55), O(1,55), E=94`. BB72 r=6 produced xyz `H(432,16164), O(12,16164), E=91116` and z-only `H(252,2592), O(12,2592), E=8856`. All tested priors were strictly between zero and one half; decomposed artifacts were absent. `docs/source_audit/config_and_contract_validation.json` retains model hashes and probability ranges. This was a configuration/circuit/conversion check; MERO decoding was not run in this audit.

Do not convert the surface YAML to schema version 2 by inventing a surface `CircuitSpec` provider. At this pin, `CircuitSpec` registers color and Gong BB providers, while the standard surface path remains `PhysicalPoint`/schema version 1. Consequently the surface YAML does not accept an `analysis` root key; its analyzer follows the upstream surface convention. The BB YAML explicitly declares its `analysis` block.

Sources: [configuration schema](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/config.py), [Stim provider](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/providers/stim_surface.py), [Gong provider](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/providers/gong_bb.py), [surface config](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/examples/surface_memory_z/small.yaml), [BB config](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/examples/bb_memory_z/baseline_10k.yaml).

## 5. Reproducibility and bounded execution

The native runner samples strict full DEMs in fixed blocks of 256 shots. `SamplingIdentity` records model hash, root seed, Stim version, backend `dem`, block size 256, and seed scheme version 1. Each block seed is derived deterministically from the identity and block ID; the last block is sampled at full size and unused rows are discarded. Task scheduling, native microbatch size and number of worker processes do not redefine this sample set. Reuse this mechanism.

The native `decode_batch(detectors)` protocol has no shot-ID argument, even though the outer results possess shot IDs. The frozen MERO default is therefore content-keyed when no explicit ID is supplied: BLAKE2b digest size 8, personalization `b"MERO-SHOT-v1"`, payload consisting of external check count as uint64 little-endian followed by canonical little-endian packed syndrome with zero padding; interpret the digest as uint64 little-endian. The base decoder seed is separate. Identical syndromes deliberately use identical perturbation streams. The standalone optional explicit `shot_id`/`shot_ids` API overrides this default for historical replay. Do not derive IDs from batch index, worker PID, mutable counters or private caller stack inspection. Do not claim the benchmark factory receives shot IDs.

`execution.cpus` counts the coordinator; with 2 CPUs there is at most one worker, while 1 selects the serial route. The runtime uses spawn and `threadpool_limits(limits=1)`, retaining each decoder within its process. MERO must also contain no internal OpenMP/TBB/thread pool by default. Allocate graph/workspace once, reuse it for each shot, and make batch memory proportional to bounded input/output plus one decoding workspace, not `B x E x iterations`. `storage.save_detectors=false` avoids storing detector samples; there is no need to save trajectories. Keep final marginals off in the adapter so rows remain compact.

The planner uses a generic external-factory allowance: 16 MiB model memory plus six times the serialized view DEM bytes, and 1 MiB per shot in the native scratch estimate in addition to detector/metadata terms. This is not a MERO-specific allocation bound. Main records RSS observations but does not use them as an automatic worker-reduction or out-of-memory controller. Measure actual constructor and worst-case decoding peaks, and enforce the separate MERO launch budget in `docs/cluster_execution.md`. Do not promise zero-copy end-to-end: native contracts intentionally copy immutable result arrays and project detector views. Optimize the new C++/Python boundary within these established contracts.

Sources: [sampling](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/sampling.py), [serial/reference execution](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/serial.py), [process runtime](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/runtime/workers.py).

## 6. Exact evaluation and rsmf conventions

Endpoint block mismatch is `any(estimated_obs_value != actual_obs_value)` within each shot. Include every evaluated shot, irrespective of convergence. Store the per-observable mismatch counts as well, especially for BB72's 12 observables. Nonconvergence and syndrome-valid wrong-logical convergence remain separate diagnostic counts. Do not silently turn all unconverged rows into logical mismatches or remove them from the denominator.

The standard providers at this main revision use two different declared per-round transforms:

\[
q_{\mathrm{surface}}=\frac{1-(1-2P)^{1/r}}2,\qquad 0\le P\le\tfrac12,
\]

\[
q_{\mathrm{BB}}=1-(1-P_B)^{1/r},\qquad 0\le P_B\le1.
\]

Here surface `P` is the one-logical-bit endpoint mismatch; `P_B` is the probability of any wrong logical observable in a BB shot. The standard BB metric name is `logical_block_survival_per_round`; the surface convention is `logical_bit_parity_per_round`. Use numerically stable `log1p`/`expm1` forms and explicit endpoint handling. Both upstream analyzers use two-sided 95% Clopper–Pearson intervals via `scipy.stats.binomtest(k,n).proportion_ci(method="exact")`, then transform both bounds. For a surface interval whose upper endpoint exceeds 0.5, match the pinned analyzers exactly: set both per_round_ci_low and per_round_ci_high to None, retain the raw endpoint interval, and record the reason "Raw interval exceeds 0.5". Do not clip the interval or preserve only one transformed bound. Zero-error log plots show an upper-limit glyph.

The figure implementation at this revision is under `examples/surface_memory_z/analyze.py` and `examples/code_family/analyze.py`; these are fixed-release scripts with hard-coded decoder sets, counts and sweeps, not generic installed plotting APIs. MERO needs a small analyzer over `RunResult.iter_batches` that reuses the native endpoint counting and matches the cited transforms/intervals. Verify it against upstream functions on synthetic counts. Do not copy an entire fixed analyzer or maintain another simulation engine.

Use the upstream rsmf style: `rsmf==0.2.1`, `rsmf.setup(r"\documentclass[twocolumn,10pt]{revtex4-2}")`, `formatter.figure(wide=True, aspect_ratio=...)`. The source saves a vector PDF, then uses `pdftocairo` to rasterize that exact PDF for review. Install/verify TeX and rasterization tools in the environment phase. Record figure/data hashes, metric names, actual counts, seeds and source pins. The selected standard surface/BB smoke curves can occupy separate panels because their per-round definitions differ. Final user acceptance remains pending until review.

Sources: [endpoint statistics](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/statistics.py), [surface analysis](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/examples/surface_memory_z/analyze.py), [family analysis](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/examples/code_family/analyze.py).

## 7. Required integration gates

1. Use the user-selected branch and exact pinned commit above; audit any deliberately requested dependency revision before using it.
2. Compile MERO through the external factory using public `compile_decoder`; check declared raw-only requirements, schemas and original-prior cost.
3. Parse minimal native configs and construct standard surface/BB72 artifacts through `build_circuit`/`prepare_circuit`, preserving strict options and all logical observables.
4. Match standalone single/batch output to native `DecoderBatch`, including costs, metadata and content-key RNG.
5. Test empty batches, read-only/noncontiguous bool inputs, exact dtypes, multiple logical observables and malformed metadata.
6. Run small actual native experiments with one and multiple allowed CPUs. Compare committed per-shot outputs by sample-set ID/case/shot ID, varying task and microbatch sizes without changing science.
7. Interrupt/resume through `run`, then verify committed shot counts and no duplicated ranges through `open_run`; do not write an alternative checkpoint mechanism.
8. Aggregate MERO nonconvergence from its namespace, test endpoint/per-round/CI formulas, render and inspect rsmf PDF/PNG.

The installed target should pin qec-decoder-sim at the chosen Git commit and its tested dependencies (upstream target includes Stim 1.16.0 and rsmf 0.2.1). The core MERO package should remain independent of optional benchmarking and plotting dependencies. No upstream repository mutation is needed for this external-factory route.

## 8. Merged main additions and cluster integration

The inspected main now includes `qec_decoder_sim.benchmark.api.preflight`, the `[analysis]` extra, PBS/cgroup allocation discovery, `runtime_plan.json`, `runtime_events.jsonl` and `runtime_observations.json`. Import preflight from `benchmark.api`, not from the benchmark package root. It constructs real circuits, DEMs and decoder instances; it is not a cheap schema-only check. For a large model, run it once in a disposable process and save its report so temporary allocator high-water memory is released before production.

Main's deployment receipt/bootstrap is specialized to its Relay/Chromobius reproduction. Reuse the wheel/provenance and allocation concepts; prepare a MERO-specific offline wheelhouse and receipt. Do not install unrelated decoder source packages simply to satisfy that specialized bootstrap.

Cluster runs use one physical point and one selected view per native run by default, fixed bounded task/microbatch/inflight controls, one writer per unique run directory, and bounded independent shot replicas. `docs/cluster_execution.md` and `docs/cluster_audit.md` define concrete limits, memory accounting, disk/I/O planning and the limitations of the current native runtime. The optional launcher imports the real `run()`; it is not another sampler or result database. No monkeypatch or upstream repository change is part of the integration.

Native summary scans and resume verification scale with the stored run. Native per-shot Parquet remains the authoritative output; there is no summary-only config key at this pin. A bounded streaming MERO analyzer derives `mero_bp.converged` statistics and count-based plot inputs. It must not use the full-shot truth arrays or per-shot seen bitmaps in the older example analyzer.
