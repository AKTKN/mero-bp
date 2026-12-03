# Cluster and large-input acceptance gates

These gates extend Phases 4–8. They test the implementation and its interaction with pinned main; setup-time source/fixture tests do not satisfy them. Use bounded synthetic payloads and targeted pilots, not an unrequested production campaign.

| Gate | Experiment and assertion | Evidence |
|---|---|---|
| Allocation arithmetic | Small valid buffers plus huge dimensions/window/batch requests that must fail before allocation; signed/unsigned shape limits; uint64 seed and signed-int64 native shot range | Unit cases and exception/no-allocation checks |
| Sparse state | Construct surface/BB72 and one larger sparse synthetic topology without decoding every row; assert no dense H/O and exact reported vector capacities | Allocation ledger vs `working_memory_bytes()` |
| Reused workspace | Decode enough short and capped shots for repeated buffers/history pulses; compare early and late live-byte counts | Native allocator counter; RSS/high-water trend after warmup, fixed dimensions |
| Single-thread core | Sample actual process/thread usage during decode; no OpenMP/TBB/internal worker creation | Runtime process/thread record, build/link flags |
| Detail boundary | `get_detail=False` allocates no B×N marginals/corrections; detail output is 8BN bytes plus other outputs and checked before allocation; chunked detail path stays within configured bytes | Instrumented allocation and ownership tests |
| Noncontiguous/packed inputs | Very large logical input via bounded chunks/memmap; no whole-input contiguous conversion; padding and bit order match scalar | Peak temporary bytes and bit-exact outputs |
| Native batch invariance | Same physical sample identity with task 16/256, microbatch 1/32 and allowed CPU budgets 1/2/4 | Exact predictions, costs, iterations, convergence keyed by case/sample/shot |
| Worker replication | Measure constructor and fully exercised worker peak; multiply per-worker and per-case allocations; compare to parent/native RSS | Profile keyed to model, params, wheel and machine |
| Admission rejection | Oversubscribed cpus, underestimated memory, mismatched/stale profile, native workspace cap exceeded before allocation, invalid cap environment transport, insufficient scratch/output space and duplicate run paths | Refusal before simulation, diagnostic gives requested/available bytes; driver restores environment |
| Backpressure | Slow sink with bounded payload fixture and many tasks; verify task-count and byte-reservation limits stay bounded until sink consumption | Peak inflight/queued bytes and no accumulating result list |
| Main preparation | Production config resolves to one point/view; larger smoke grids explicitly bounded | Parsed config and actual model count |
| Scratch | PBS native context, explicit Slurm/private path, missing scratch fallback, tmpfs accounted, durable path outside ephemeral scratch | Resolved paths/filesystems and free-space record |
| Interruption/resume | Graceful signal, worker crash and process death before/after native segment publication on bounded fixture | No gaps/duplicates, exact resumed results vs uninterrupted run |
| Storage/I/O | Measure rows, files, bytes written/read, segment size, checkpoint latency; reopen and compact once in a private run | Pilot/reopen costs and filesystem type; no durability changes |
| Streaming analysis | Repeated bounded result batches with growing total rows; no full truth array or per-shot seen bitmap | Exact counts vs small oracle; memory independent of total shot count except native segment metadata |
| Replica seeds | Stable unique seed list; last partial replica; reject nonpositive counts/overflow; retain same list across comparison labels | Manifest and golden seed/config hashes |
| Offline wheel | Clean compatible environment installs from local wheelhouse, imports outside checkout, core without optional sim packages | Receipt, source/binary hashes, import paths and ISA |
| Figure/replot | Actual standard surface/BB72 smoke; count-level CI/metric tests; replot without opening all raw runs | Compact counts, PDF/PNG, visual review |

## Measurement procedure and stopping rule

Record CPU allocation, cgroup/PBS/Slurm discovery, explicit worker/task/microbatch settings, graph dimensions, native and MERO versions, wheel/config hashes, elapsed time, executed shot count and iteration distribution. Separate constructor/preparation, decoder-only and native end-to-end times. Measure an uninstrumented timing pass separately from allocation-heavy instrumentation. RSS is an observed high-water quantity, not an exact allocation count; report both the allocation ledger and process measurements.

Use serial/one-worker pilots first, then a bounded allowed worker test. Include both early convergence and iteration-cap paths from the fixed fixtures. Increase test duration only to resolve a concrete remaining allocation leak, identity or backpressure concern. Avoid endless timing sweeps or automatic parameter optimization. A large model fixture can test sparse allocation scaling without expensive large-shot decoding.

The parent records results in `docs/phase_results/phase_06.md` and a machine-readable resource profile. It lowers execution resource settings when the profile exceeds the allocation; it does not lower MERO accuracy parameters. A failing source/interface gate is fixed before producing final figures. Every optimization must preserve historical exact endpoint/iteration/float64 marginal fixtures and selected tiny unit expectations.

## Final resource receipt

The actual implementation handoff includes a compact JSON receipt with: inspected simulator commit, MERO commit/wheel SHA256, compiler/flags/ISA, Python/dependency versions, dimensions (M,N,E,K,F), memory windows, exact native owned bytes, constructor/worker/coordinator peaks, process and thread counts, chosen native controls, durable/scratch filesystem, measured bytes/row and file counts, restart/summary timing, sampler identity and aggregate counts. Do not fabricate currently unknown entries; use `null` plus the pending gate until measured.
