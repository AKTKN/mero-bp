# Memory accounting and launch gates

This specification preserves the fixed MERO update rule. It defines implementation requirements and deployment admission checks; it is not a measurement of an implemented MERO decoder. The native simulator contract is pinned to `qec-decoder-sim/main@ab548e71034f02f7458d0dd035e20768a6c8b319`.

## 1. Dimensions and ownership

Let H have shape (M,N), O have shape (K,N), E=nnz(H), and Z=nnz(O). Let S be the total requested shots, B one public batch, b one native microbatch, T one simulator task, and W the number of worker processes. M_full denotes the detector count in the full sampling model before projection into the decoder's M checks. Window lengths are W_mu, W_A and W_b. All size calculations use checked unsigned sizes; these symbols must not be conflated in implementation or reports.

Each decoder instance owns one immutable sparse graph and one mutable shot workspace. The C++ batch loop decodes shots sequentially with that workspace. There are no default B-by-E or B-by-N arrays, no allocation proportional to the iteration cap, and no retained trajectories. A worker owns an instance for every active decoder case/view. Graph and workspace memory are therefore multiplied by the number of cases and workers. The simulator uses `spawn`, not shared inherited graph pages, and constructs all cases in each worker's cached `PointExecutor`. [Source: worker lifetime](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/runtime/workers.py), [source: case ownership](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/serial.py).

## 2. Native allocation ledger

The default topology design uses two E-element uint32 arrays: check-major variable IDs and the variable-major permutation into edge storage. With uint64 CSR offsets for check, variable and observable adjacency, and uint32 observable column IDs, its payload is

`8*E + 8*(M+N+K+3) + 4*Z` bytes.

V2C, C2V and accumulated C2V history add `3*8*E` bytes. Thus the specified graph and edge payload is

`32*E + 8*(M+N+K+3) + 4*Z` bytes.

This subtotal excludes node fields, histories, degree scratch, hard decisions, Python objects and allocator overhead. Any alternative index/offset layout must replace the calculation explicitly and retain checked index conversion.

The allocation ledger must enumerate every additional buffer by name, element type, logical length and allocated capacity. In particular, count L, current and retained R, any materialized Q/P/gamma, the offset b, rolling sums, history rings, bias-window summaries, hard decisions, syndrome storage and min-sum/prefix/suffix scratch. Do not reserve arrays for quantities that can be computed as scalars without changing arithmetic order. Degree scratch is bounded by the maximum relevant node degree, not E times the batch size.

If two histories share exactly the same retained values and chronology, they may share storage after equivalence tests. Otherwise count their full capacities separately. General offset history uses node-level summaries, not W_b complete edge histories. A conservative history order is `(W_mu+W_A+3*W_b)*N` float64 values; the default implementation may use fewer through shared rings and its exact six-iteration accumulation schedule. The ledger must report the implemented allocation, not substitute this asymptotic estimate. Total workspace order remains

`O(E + (W_mu+W_A+W_b)*N + M + K + Z)`.

Implement the planned read-only `working_memory_bytes()` API in C++ and expose it in Python. It returns the sum of the allocated capacities times element sizes of all decoder-owned graph/workspace buffers, counting shared storage once. Provide a named breakdown for tests and resource reports. This is an exact owned-buffer count, not RSS: it excludes allocator metadata, Python/Stim/Arrow state, returned arrays, caller inputs and transient constructor conversions. Count retained native capacities even when their logical size is zero. After initialization, repeated decoding must not grow those capacities.

Before allocating, check every dimension, nnz count, prefix sum, window product, batch product, byte count and conversion to a narrower index. Test overflow in `capacity*sizeof(T)`, `B*N`, packed widths and NumPy/C++ shape conversions. Reject unsupported dimensions, excessive configured window capacity or an exceeded request budget before making the corresponding allocation. `bad_alloc` is an exception fallback, not the sizing policy. Release temporary Python sparse/COO copies after native ownership is established; construction peak must still be measured.

Expose the optional constructor resource cap `max_workspace_bytes=None` for direct use, with a positive checked byte value when set. The cluster factory must be configured with an explicit per-instance cap derived from its accepted profile. Check the complete planned native allocation before constructing its buffers and enforce the same cap on every actual capacity reservation. Its scope matches `working_memory_bytes()`. This prevents representable but oversized allocations before a pilot; constructor transients and external objects remain separate budget terms. Exceeding the cap raises an error without changing the scientific parameters.

## 3. Input and result memory

For unpacked public input, the caller already owns B*M bytes when using bool/uint8. A compatible contiguous input can be borrowed for the call while retaining its owner. A full dtype/layout conversion adds another B*M bytes. Packed input occupies `B*ceil(M/8)` bytes and must be consumed without constructing a whole-batch unpacked copy.

Implement a bounded `iter_decode_batches` interface or equivalent documented iterator. Convert noncontiguous inputs, validate/hash rows and allocate outputs chunk by chunk. The iterator must not concatenate or retain previously yielded results internally. Define an explicit maximum request-byte budget in the I/O policy, separate from scientific decoder parameters; record its resolved value. Ordinary `decode_batch` must check its complete requested output and conversion size against that budget before allocation and direct oversized requests to chunked use. Caller-retained input or yielded results remain caller-owned memory and must be stated in the usage example.

Without details, public unpacked results require `B*(K+13)` payload bytes: K observable bools, eight-byte correction weight, four-byte iteration count and one-byte convergence flag. Explicit IDs can add 8*B bytes if copied. Output bit-packing replaces K with `ceil(K/8)`. With details, final marginals add exactly `8*B*N` bytes.

For the BB72 full view audited in the setup, N=16,164. One million final marginals alone would require 129,312,000,000 bytes, or **120.43 GiB**. The native simulator adapter must therefore use `get_detail=False` and must never obtain a hidden batch of marginals/corrections merely to extract scalar diagnostics. Detailed research calls use bounded chunks; this does not alter decoding.

## 4. Native simulator buffers

The pinned simulator samples fixed 256-shot packed blocks and caches at most 256 KiB of their array payload per worker. A block larger than the cache is still allocated temporarily. Account separately for the active block, Stim sampler/model scratch, sample construction copies and native input projection. At microbatch b, unpacked full and projected detector arrays alone occupy `b*(M_full+M)` bytes. `DecoderBatch` and `EvaluatedBatch` intentionally make owned immutable copies; preserve those contracts and budget their copies. [Sampling](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/sampling.py), [ownership](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/models.py).

For MERO's two metadata fields, the simulator reserves

`5120 + 6*T*(13+2*K)` bytes

per task and decoder case. The additional K accounts for sampled truth; six is the simulator's copy/serialization allowance. At T=256 this is 28,160 bytes for K=1 and 61,952 bytes for K=12. Sum reservations for all in-flight tasks/cases. The task-count limit and byte pool both apply, and reservations remain charged until the synchronous writer returns. Native auto microbatch candidates are 1,4,16,32,64; an explicit size cannot exceed 256. [Resource planner](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/runtime/resources.py).

The current external-factory profile uses a generic extra 16 MiB model estimate and 1 MiB scratch per microbatch shot. It has no MERO allocation-introspection hook. `execution.memory_limit` controls planning and admission, not a hard cap on actual native RSS. Peak RSS telemetry records observations without resizing or stopping the pool. Do not describe this placeholder as an enforced MERO bound or add unsupported resource-hint keys to YAML. [Planner](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/runtime/resources.py), [observations](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/runtime/observations.py).

## 5. Measurement and launch gates

Use one physical point per production run initially. The current `_prepare` retains all point plans and artifact bytes, while computing policies before later points have been prepared. A large sweep therefore increases coordinator memory beyond early policies' observed parent RSS. Independent point runs with unique durable directories bound this dimension. [Preparation source](https://github.com/AKTKN/qec-decoder-sim/blob/ab548e71034f02f7458d0dd035e20768a6c8b319/src/qec_decoder_sim/benchmark/api.py).

For each graph/configuration class, measure constructor peak and warmed decoding peak in an isolated one-worker pilot, using the intended microbatch/task sizes and all active views. Include long-running reference shots and configured history extremes. Record native buffer capacities, process high-water RSS, coordinator RSS after complete preparation, current cgroup usage, sampling/projection costs and writer/encoding peaks. Repeated bounded chunks must reach a stable memory plateau; increasing total shots must not increase retained arrays or result collections. Run the same checks after a workspace or batching optimization.

Let C be the fully prepared coordinator RSS bound, R_w the full resident peak of worker w, Q the IPC reservation pool, Y the writer buffer, T_tmp the maximum concurrent tmpfs staging footprint and P_cache the explicitly reserved additional file-cache/unaccounted process memory. Admit the profile only when

`C + sum(R_w) + Q + 2*Y + T_tmp + P_cache <= 0.80*B_job`.

Here B_job is the usable job allocation after accounting for unrelated consumers. Worker peaks already include some buffers also covered by Q; keeping both is a conservative overlap allowance. Disk-backed staging does not add its entire file size to RSS, but cgroup file-cache usage still belongs in the observation and reserve. Tmpfs staging consumes memory and must use the maximum concurrent footprint established by the storage plan, including compaction overlap. Use allocation limits and current/remaining usage consistently; the simulator's discovered cgroup headroom is not the original total allocation.

Choose explicit `execution.cpus`, native microbatch, task and in-flight settings from this calculation; `cpus` includes the coordinator. If the gate fails, reduce worker count or bounded buffers and repeat the pilot before launching. The 20% launch headroom is this package's conservative deployment policy, not a decoder parameter or a claimed measured safety factor. Preserve scheduler/cgroup hard limits. MERO creates no inner worker pool; record helper threads separately from decoder compute threads.

Finally verify that simulator preflight, the MERO ledger and the measured launch profile refer to the same source/build, graph, parameters, view set and runtime sizes. Save the compact capacity report and pilot evidence with the run. Resource settings may change between replay-equivalent runs; algorithm defaults and scientific results remain governed by the fixed numerical and shot-identity contracts.
