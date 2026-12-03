# Main memory and process audit

Source: `AKTKN/qec-decoder-sim`, `main` at `ab548e71034f02f7458d0dd035e20768a6c8b319`. Audited 2026-12-04 (Japan date). The upstream source was not modified. This audit concerns source behavior and small runtime tests, not MERO performance or a cluster-scale experiment.

## Verified bounded behavior

`benchmark/runtime/resources.py` discovers cgroup v1/v2 ancestors, process affinity, SLURM/PBS allocation evidence and host available memory. CPU limits are intersected. Memory is intersected with the currently remaining cgroup allocation; absent allocation evidence, a 2 GiB fallback is applied. An explicit limit exceeding discovered available memory is rejected. PBS allocation discovery verifies one host; this is a single-node multiprocessing runtime, not an MPI decoder.

`execution.cpus` includes the coordinator. The planner chooses at most `cpus - 1` spawned workers; `cpus: 1` runs serially in the coordinator. The process pool uses the `spawn` context. Every worker lazily builds one `PointExecutor` on first assigned work and reuses it across tasks. That executor constructs every decoder case for the active physical point. All case models are resident in every worker; models are not shared through fork or shared memory. The pool ends between physical points.

The source applies `threadpool_limits(1)` in coordinator and worker initialization. MERO must independently remain single-threaded; threadpoolctl is not a control for arbitrary native thread pools. Do not equate a process's OS thread count with the number of simultaneous decoder compute threads, because multiprocessing/native-library helper threads may exist.

Sampling uses fixed 256-shot deterministic Stim calls, packed detector data and a per-worker LRU payload cache capped at 256 KiB. Oversized blocks are sampled and used without caching. The cache cap is not the total sampler memory: the active block, Stim model/compiler/sampler scratch, temporary packed observations and owned-array copies are additional. Total requested shots do not determine sample-array allocation. Only the active block and the bounded cache are live.

Native decoder microbatch size is independently bounded within one 256-shot sample block. Auto candidates are `(1,4,16,32,64)`, restricted by the scratch estimate. Auto calibration chooses the smallest candidate within 95% of measured best throughput; it never modifies scientific decoder parameters. The coordinator admits work under both a task-count limit (default `max(1,2*workers)`) and a reserved-result-byte budget. It retains reservations until the synchronous writer sink returns, so a slow writer stops additional admission. The default result budget is `min(64 MiB, memory_limit/8)` and writer budget is `min(64 MiB, memory_limit/16)`.

`PointExecutor.evaluate` allocates outputs for one task, unpacks/project detectors only for one native microbatch and calls the native decoder. It does not unpack all requested simulation shots. `DecoderBatch` and `EvaluatedBatch` deliberately own immutable copies of outputs and truth. The copy/serialization allowance must be retained in resource calculations.

## Exact planner formula and MERO specialization

For a case with K logical observables, metadata width d bytes/shot and f metadata fields, the reservation for T task shots is

`4096 + 512*f + 6*T*(8 + 2*K + d)` bytes.

For MERO's `uint32 iterations` and `bool converged`, d=5 and f=2, giving `5120 + 6*T*(13+2*K)` per case. For T=256 this is 28,160 bytes when K=1, and 61,952 bytes when K=12. The evaluated array payload alone is T*(13+2*K), while Python object/Arrow/schema overheads are budgeted separately. Public MERO output without truth is T*(13+K), excluding object overhead.

Let B be the configured memory limit, C the measured/estimated coordinator RSS, Y the writer budget, Q the result reservation pool, W workers and F the total per-worker resident model estimate. The planner computes available space `0.9*B - C - 2*Y - Q`, with `F = 128 MiB + 256 KiB + sum(case.model_bytes)`. It chooses workers and per-worker scratch from this balance. These are estimates; no OS address-space/RSS cap is installed by `execution.memory_limit`.

## Material gaps for large MERO simulations

1. **External decoder resource estimates are placeholders.** `case_resources` (resources.py lines 204–241) uses `6*DEM-text-bytes + 16 MiB` model memory and `8*(M_full+M_view)+2*d+1 MiB` scratch bytes per shot for an external factory. This is not an introspected bound on MERO's sparse graph and C++ workspace. On large graphs or long configured histories, resident use can exceed it; on small graphs it can overestimate scratch substantially. RSS is reported by workers and `RunObservations`, but no runtime comparison to memory_limit stops or reduces workers. Existing `DecoderDescriptor` has no native resource-report field. A MERO launcher must use a separate exact allocation ledger plus a one-worker pilot RSS measurement to choose explicit CPU/microbatch settings. A future upstream resource-hint extension would require an explicit integration change, not merely a new unrecognized YAML parameter.

2. **Preflight retains every physical point.** `api._prepare` builds and retains a list of all PointPlans, prepared circuits/DEMs, encoded artifact bytes, descriptors, layouts and manifests. Policies are computed incrementally before later points and artifacts are retained. Hence a large sweep can increase coordinator resident memory and invalidate the early point's parent-memory estimate. Shard production configurations into one physical point (or a measured small cap) per run. This bounds model preparation and makes resource calibration applicable. A native lazy/two-pass preparation change is an upstream improvement; the current MERO package can avoid the risk with point sharding and unique run directories.

3. **MERO's prior design permits avoidable whole-input copies.** The previous setup allows a full contiguous copy for noncontiguous public batch input and only optionally suggests chunking detailed output. Make a bounded chunk iterator/entry point normative for large batches. Conversion, hashing and unpacking must occur per chunk. `get_detail=False` is mandatory for the native simulator path, with no hidden `(B,N)` correction or marginal allocation. For `get_detail=True`, final marginals require exactly 8*B*N bytes; reject an excessive configured result budget or yield bounded chunks, never concatenate all chunks internally.

4. **One workspace per case per worker is still multiplied by W.** Sparse topology arrays, retained Python CSR/DEM representations, node histories, bias summaries, C2V/V2C/history arrays and RNG state all belong in the measured per-worker ledger. Drop unnecessary temporary Python CSR/COO copies after construction. No global per-shot/model cache or per-shot trajectory should exist. Fixed-size histories must be allocated once and reset in place. Oversized configurable histories and dimension/product overflow must be rejected before allocation.

5. **Resource observations are not peak-memory enforcement.** Workers report process high-water RSS after tasks; coordinator descendants are sampled no more frequently than every five seconds (plus forced boundaries). This is useful verification of a bounded design but does not prevent a transient allocation spike. The production gate therefore combines exact native array sizes, startup/transient pilot measurements, explicit process counts, headroom, and the cluster scheduler's hard allocation.

## Concrete design additions

Implement `memory_usage()` or an equivalent internal report of owned topology/workspace capacities, final-output bytes for requested batch size, and temporary-conversion bounds. Do not claim RSS equals this count; record measured native process RSS separately. Use a single C++ call looping over a bounded batch and one resettable workspace. Keep numeric state O(E + (W_mu+W_A+W_b)N + M + K + nnz(O)), independent of total shots and the iteration cap. The default bias history can use node-level maxima/sums rather than W_b copies of edge messages; preserve arithmetic order and reference parity.

For the first production cluster profile, use a single physical point and one MERO case/view per run, explicit cpus, a fixed native microbatch (e.g. 8 or 16, subject to measured capacity), and a fixed bounded task size if necessary to cap event rates and replay work. Use only supported keys: `execution.cpus`, `execution.memory_limit`, `execution.tuning.task_shots`, `execution.tuning.decoder_microbatch_shots`, `execution.tuning.max_in_flight_tasks`; writer tuning belongs under storage. No memory/model-cache/resource-hint key currently exists in the external factory protocol.

A capacity gate should show the complete calculation including coordinator RSS, W times one worker's full resident peak, all case models, the active sampling block, native microbatch buffers, result reservations, writer/encoding budgets and headroom. It should refuse a production profile exceeding the job allocation. The main planner remains useful admission control but its generic external model estimate is not accepted as the measured MERO bound.

Test MERO batch equivalence across single-shot, native microbatch and task partitions, with explicit IDs and with content-derived IDs; compare exact outputs, iteration counts, convergence flags and final marginals on selected fixtures. Run repeated chunk decode to verify RSS reaches a plateau independent of total chunk count. Test worker spawn, slow sink/backpressure and interruption/resume without retaining collected rows. All speed optimizations must preserve the fixed numeric update order.

## Executed checks

Command (main checkout; PYTHONPATH points to that checkout):

`PYTHONPATH=src audit_venv/bin/python -m pytest -q --basetemp=<scratch>/main_audit/memory/pytest_tmp tests/benchmark/test_resources.py tests/benchmark/test_sampling.py tests/benchmark/test_pbs_runtime.py tests/benchmark/test_workers.py -k 'not preflight_compiles and not native_serial and not distance_nine'`

Result: **18 passed, 3 deselected**, 3.11 s. Cases cover cgroup ancestry/scheduler limits, unknown-allocation fallback, worker/microbatch limits, wide-schema IPC limits, writer admission capacity, deterministic sampling/cache behavior, PBS observations, actual spawned external-fixture workers, slow-sink backpressure, worker crash/retry and graceful stop/resume. No MERO decoder exists in this setup yet; none was claimed tested.

Excluded native baseline tests require unavailable PyMatching/Relay installations. The preflight test initially encountered `/tmp` on tmpfs and then missing PyMatching after moving pytest temp files to persistent scratch. These are environment/dependency limitations, not a demonstrated resource-planner defect. No upstream source was changed. Test dependencies installed in the scratch audit venv were pytest 9.2.0 and pyarrow 26.0.1; the setup should pin its independently tested deployment environment, not infer a production lock from this audit.

## Pinned source links

- [Resource discovery, estimates and admission](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/runtime/resources.py)
- [Spawn worker lifetime and bounded result transport](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/runtime/workers.py)
- [Per-point decoder cache and native microbatch copies](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/serial.py)
- [Packed sampling and LRU bound](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/sampling.py)
- [Array ownership and result schema](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/models.py)
- [Preparation of the complete sweep](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/api.py)
- [Observation-only resource telemetry](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/runtime/observations.py)
- [PBS allocation parsing](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/runtime/pbs.py)
