# Cluster execution and integration design

Target: merged `qec-decoder-sim/main@ab548e71034f02f7458d0dd035e20768a6c8b319`, inspected 2026-12-04. This document specifies the MERO-side implementation and operational limits. It preserves the numerical model in `algorithm.md`. Native source observations are recorded in `cluster_audit.md`; measured MERO performance remains an implementation gate.

## 1. Ownership and process topology

One native run has one coordinator, one writer and at most `execution.cpus - 1` spawned workers. Each worker constructs and reuses its own MERO graph/workspace for the selected case. The numerical core creates no threads. Do not wrap a native run in another multiprocessing pool that also allocates workers. A scheduler array may run independent run directories concurrently, with an explicit array-concurrency ceiling and per-task CPU/memory allocations.

Use one physical point (one code/size, one p, one round count), one view, and one decoder configuration per production run by default. This bounds the native `_prepare()` retention of circuits, views and artifact strings and the number of decoder instances per worker. Both-view tiny integration tests remain useful; they are separate from the production template. A process exits after each independent run so Python/native allocator high-water memory is released. Do not retain a campaign-wide dictionary of all prepared decoders or loaded result readers.

The existing main runtime is single-node. A multi-node allocation is used as multiple independent jobs/array tasks, one run per node/task; setting `cpus` to the total cores across nodes does not distribute native workers. Do not launch multiple ranks into the same run directory. Native file locks remain enabled and the parent campaign additionally rejects duplicate run paths before submission.

## 2. Supported native knobs and starter values

Only the following existing native configuration fields control execution. MERO parameters stay in `decoders[].parameters` and default to `mero_default.json`.

| Field | Initial production-template value | Purpose |
|---|---:|---|
| `execution.cpus` | 8 | Coordinator plus at most seven workers; reduce to the measured safe allocation |
| `execution.memory_limit` | `8GiB` | Native planner budget; must fit the job allocation |
| `execution.tuning.task_shots` | 256 | Bounded scheduling/result unit and fewer per-task log writes |
| `execution.tuning.decoder_microbatch_shots` | 32 | Amortize Python/C++ calls inside a native sampling block |
| `execution.tuning.max_in_flight_tasks` | 8 | Explicit task-count admission cap, in addition to native byte reservations |
| `storage.tuning.writer_buffer_bytes` | `16MiB` | Bound retained row buffers |
| `storage.tuning.row_group_bytes` | `1MiB` | Bounded encoding/reading unit |
| `storage.tuning.segment_bytes` | `64MiB` | Target segment size; checkpoints can produce smaller segments |
| `storage.checkpoint_interval` | `10m` | Elapsed checkpoint target, evaluated when results reach the writer |
| `storage.compaction` | false | Avoid an extra compaction rewrite at every run/resume |
| `storage.save_detectors` | false | Required by the current native schema |
| `sampling.shots_per_point` | 100000 | Bounded initial replica size; calibrate wall time and storage before production |

These values are a configuration starting point, not measured optimal values or permission to exceed a scheduler allocation. Main discovery takes the minimum applicable affinity/scheduler/cgroup/available-memory values; cgroup memory may be reported as remaining headroom rather than the original job allocation. Thus an explicit 8GiB planner request requires at least 8GiB currently discovered capacity; it can be rejected inside an 8GiB cgroup that already contains running processes. Set a smaller native budget or obtain a larger job allocation while keeping the MERO aggregate budget consistent. Phase 6 calibrates task size, microbatch and worker count on the actual installed wheel and case. Reduce task shots if the tail duration violates the shutdown/checkpoint window; task size and microbatch are different controls. Small task sizes increase `runtime_events.jsonl` traffic because main writes submitted/completed events per task. Keep application stdout to point/checkpoint/resource summaries, never per-shot or per-iteration lines.

The scalar MERO engine consumes a microbatch sequentially with one workspace; increasing the microbatch does not allocate one graph per shot. Native input projection and owned result/IPC copies still scale with the batch/task widths and must be included in the budget. No application-side unbounded queue or prefetcher is added.

Sources: [configuration](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/config.py), [resource planner](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/runtime/resources.py), [worker admission](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/runtime/workers.py).

## 3. Measured admission, not an assumed external-model bound

Main's external-factory profile contains a 16-MiB generic model allowance and 1-MiB per microbatch-shot scratch allowance in addition to its DEM/input terms. It does not inspect C++ allocations. `memory_limit` is a planner input, and RSS observations are reporting rather than a runtime memory enforcer. The MERO launcher must therefore apply a separate admission calculation before calling `run()`.

Record the constructor peak, one fully exercised worker peak, coordinator preparation peak, graph/history bytes, actual thread count, dimensions, case count, microbatch, task size, source/wheel hashes and nondefault parameters. The worker pilot includes capped/nonconvergent fixtures so lazy buffers are exercised. RSS polling alone can miss short peaks: compare instrumented native capacities and process high-water/cgroup measurements. Keep a 20% job-memory reserve initially, accounting for tmpfs and file-cache charges where relevant. `docs/memory_budget.md` specifies the ledger and `scripts/plan_cluster.py` makes the arithmetic reviewable. Its example profile is explicitly unmeasured; an unmeasured result cannot authorize production.

Choose explicit `cpus`, `memory_limit`, microbatch and inflight limits that pass both the MERO admission calculation and native preflight. Record the effective native plan, which may choose fewer workers. The launcher accepts only a resource profile matching the actual code/model/wheel/config identity and dimensions; changed windows, view, code size, binary, or CPU architecture invalidate the profile. A read-only `working_memory_bytes()` reports actual C++ graph/workspace capacities after construction, while full-process measurements account for Stim, Python, SciPy, imports and allocator overhead.

The planned core constructor also accepts `max_workspace_bytes=None`, a resource-only cap. Direct callers may set it explicitly; the cluster launcher must set a per-instance bound from its accepted profile. At the pinned native factory boundary there is no separate resource-hint argument. Use one explicit process-scoped transport: the MERO driver validates and exports `MERO_MAX_WORKSPACE_BYTES` before its preflight/worker subprocesses start; the adapter reads the positive decimal integer once per construction and passes it as the core constructor keyword. Record that resolved cap in the MERO resource receipt. The driver owns/restores this environment setting and never sets it at package import. It is not added to `decoders[].parameters` or the scientific model; source files and numerical outputs remain unchanged for an admitted request. Native capacity planning rejects the complete graph/history plan before allocation, and every actual capacity reservation obeys the cap. Constructor transients outside that ownership remain in the process budget.

For ongoing diagnostics, sample job/cgroup and process memory at a bounded interval, e.g. once per 5 seconds. A guard can request graceful stop before a configured memory/disk watermark, using `stop_requested`; it cannot interrupt an allocation already in flight. Therefore the prelaunch bound and hard allocation checks are mandatory. The external scheduler/cgroup supplies the hard job limit. Do not reduce the MERO iteration cap, alter clipping, omit histories or change numerical precision to fit memory.

## 4. Import-based driver and scratch resolution

Implement `python/mero_bp/benchmark/run.py` as a small spawn-safe wrapper. Its main duties are configuration parsing, package/source validation, resource-profile admission, scratch setup, native `run`, bounded progress reporting and signal handling. Numerical simulation, sampling, ranges and durable publication remain native.

```python
from qec_decoder_sim.benchmark import ExperimentSpec, run
from qec_decoder_sim.benchmark.api import preflight
from qec_decoder_sim.benchmark.runtime.scratch import pbs_scratch

# Inside a __main__-guarded entry point, after the MERO admission checks:
with pbs_scratch(spec, os.environ) as resolved:
    result = run(resolved, revision=mero_revision,
                 stop_requested=should_stop, on_progress=bounded_progress)
```

This is a code skeleton, not a supplied runnable driver. Define the referenced arguments and signal handlers in Phase 5. Native `preflight` is imported from `benchmark.api`, not the package root, and instantiates real decoders. For a large model, execute one preflight in a disposable process, persist its report, and then launch production in a fresh process. Do not repeatedly call it from progress callbacks or loop over the whole campaign inside one resident process.

The native CLI enters `pbs_scratch`; direct `run()` does not. Use that existing context for PBS, or resolve an explicit absolute private scratch directory in the MERO wrapper for other schedulers. Slurm `TMPDIR` handling is not supplied automatically by `pbs_scratch`. A Python wrapper resolves environment paths; native YAML does not expand `$TMPDIR` strings. Keep durable `storage.path` on persistent storage, never inside scheduler-cleaned job scratch.

Disk-backed node-local SSD is preferred for segment staging. If the selected scratch is tmpfs, count it against the same memory allocation; initial allowance is at least `2 * segment_bytes + row_group_bytes` per active run, plus measured overshoot and filesystem overhead. Native main accounts only a smaller nominal tmpfs reservation in one path, so the launcher must make its own check. Choose scratch per process/run, check free bytes/inodes, and do not reuse a shared fixed temporary filename. Local staging reduces many small writes; durable publication and validation still access the shared filesystem.

Sources: [PBS scratch context](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/runtime/scratch.py), [native CLI](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/__main__.py), [preparation and run](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/api.py).

## 5. Bounded replicas and scientific identity

Native main has no public starting-shot-offset control. Splitting a single seed into several runs that all begin at shot zero repeats the same sample prefix. Instead, create independent replicas with explicit deterministic distinct `sampling.root_seed` values and separate run directories. `scripts/make_cluster_configs.py` implements this configuration preparation only; it does not submit or simulate. Its manifest records replica index, actual seed, shot count, configuration hash and output directory. Keep the same seed list when comparing decoder settings or views so matched physical sampling is retained where the native model identity agrees.

A replica has local shot IDs `0..n-1`; identify saved rows by native sample-set/case/shot identity, never shot ID alone. Different replicas are statistically pooled by adding counts and denominators, not by averaging rates or confidence intervals. Maintain the native sampled identity and MERO syndrome-content RNG policy. Replica seeds affect physical sampling; `parameters.rng_seed` remains the fixed MERO default. For additional data with the same base seed, pass the next unused global index through `--first-replica`; changing only the output directory and starting at zero would repeat earlier samples. The campaign analyzer rejects duplicate native sample-set/case coverage across manifests before pooling. Matched samples across different decoders remain intentionally paired and are not pooled as independent replicas.

A campaign of independent replicas is a new recorded sampling design and does not reproduce the exact bitstream of an earlier single-seed monolithic run. Resume an existing replica at its original path with its original science, wheel and source identity. Do not change `shots_per_point` in place to create a larger run; native layout/identity compatibility must remain valid. Generate a new replica for additional data. Campaign seed derivation and grouping must be independent of task order, worker count and decoder label.

Bound the replica by the minimum of three measured limits: expected wall-time within the job/drain window, acceptable restart validation time, and durable bytes/file-count budget. The 100000-shot example is deliberately adjustable. A campaign manifest is streamed or indexed by replica, not loaded as a list of all shot records. Limit simultaneously active replicas using scheduler array throttling; sum their requested memory, local disk and durable publication bandwidth before submission.

## 6. Native storage, resume and I/O costs

The native store writes typed per-shot Parquet. It has no summary-only storage mode. Each row includes sample/case identity, shot ID, predictions, truth, original-prior weight and the two MERO metadata fields. Keep final marginals, corrections, detector samples and trajectories out of these rows. Native buffer estimates include identity strings and are larger than a packed mathematical payload; use actual `BatchLayout.estimated_bytes_per_row` and measured Parquet bytes per row for capacity planning.

At this pin, publishing a segment copies/writes it durably and reads it twice for SHA256 validation. Resume reads/hashes all committed segments and decodes all committed rows for integrity/coverage. End-of-run summary scans all committed rows. `progress.json` is rewritten with the accumulated segment/coverage metadata on each checkpoint. Buffers are bounded, but these full-run costs grow with saved data and fragment count. Checkpoint interval is evaluated on arriving results; a long task can delay it. Never disable hashes, locks, fsync, coverage checks or immutable ownership to reduce load.

Use bounded replicas and moderate row-group/segment targets to keep these costs finite per job. Default production `compaction: false` avoids rewriting every resumed run; it does not suppress integrity checks. If pilot measurements show excessive small segments, schedule native compaction only at a quiescent run boundary, with one owner and free space for old and replacement segments. Native `compaction: true` can merge as few as two segments, whereas auto uses its native threshold. No background compactor races with a writer. For many small, slow runs, the count of checkpoint-produced files matters more than the nominal segment target.

Estimate durable free space using measured compressed bytes/row, retained artifacts/logs, and optional compaction duplication; use a conservative no-compression writer-row estimate until measured. Reserve space for at least one additional staged/published segment and filesystem overhead. Record bytes and file counts before/after a bounded pilot and restart. Native preflight reports free space and estimated rows but does not reserve filesystem capacity. Check shared quotas separately from free disk space. Do not automatically delete raw committed runs; retention changes require an explicit policy and completed reproducible aggregates.

Source: [Parquet coordinator](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/storage/coordinator.py).

## 7. Bounded analysis and plotting

Use `open_run(path).iter_batches(...)`, aggregate one batch, then release it. Accumulate integer `n`, block-error count, per-observable counts, unconverged count, valid-wrong count, iteration sum/min/max and optionally a fixed iteration histogram of at most `max_iterations+1` bins. Avoid a list of every iteration count, all-shot truth arrays, a seen bitmap of length total shots, `pandas.concat` over the campaign or repeated reopening at every checkpoint. Counts use Python integers or checked uint64 with explicit overflow tests.

Use committed coverage validation from the native reader; if the analyzer adds overlap checking, coalesce intervals rather than storing per-shot flags. Keep one completed aggregate per immutable run ID/progress generation and source/schema version, and skip unchanged complete aggregates on subsequent plotting. Interrupted native runs remain resumable; aggregates for partial generations are labeled partial and are not mixed with later complete aggregates from the same run.

The newer `reproduction/common/analyze.py` provides a streaming structural example, but its Relay-paper/Sinter-piece metric is different. The MERO analyzer retains the existing standard surface parity and BB block-survival formulas in `smoke_and_evaluation.md`. It explicitly reads `mero_bp.converged` because generic main statistics still recognize only the Relay convergence namespace. Plot from aggregated counts using rsmf on the analysis host, not independently on every cluster worker.

## 8. Offline installation and restart

Build a MERO wheel and all integration dependencies in a compatible build environment, record hashes, and test installation/import outside the checkout. Produce a wheelhouse and a MERO-specific receipt containing Python ABI, platform, C++ compiler/flags, baseline CPU ISA, source commits and native binary hashes. Use `pip --no-index --find-links` during deployment; do not run network installation or compile dependencies in every compute job. Avoid unconditional `-march=native`; optional architecture wheels need distinct labels and validation on target nodes. TeX/rsmf rasterization belongs on the plotting host and is not required in each worker environment.

Set library thread ceilings before importing numerical libraries in the job entry point; do not mutate the caller's environment at package import. Native threadpoolctl remains active. The parent agent handles Git commit/push after accepted implementation phases on the development machine. Compute jobs write run outputs and compact receipts, not Git commits.

Handle SIGINT/SIGTERM as a request to the native `stop_requested` callback, stop admitting work, allow bounded in-flight tasks to finish, and use native flush/commit. Persist only native committed ranges. Set the scheduler warning/drain interval from measured task tail latency plus flush/fsync and summary time. A killed job may replay uncommitted deterministic ranges; it must never double-count committed rows. Native full-run validation makes restart cost proportional to replica size, another reason to bound replicas.

Production readiness requires the gates in `cluster_test_matrix.md`. The final requested acceptance still consists of a working single MERO package, actual standard surface/BB72 smoke data and rsmf figures, with resource measurements; this design does not schedule an unsolicited large campaign.
