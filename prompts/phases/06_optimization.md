# Phase 6 — Correctness-preserving optimization

You are the parent implementation agent. Phase 5 must already have a working scalar decoder, the complete public Python API, selected-reference conformance, and the pinned native `qec-decoder-sim` integration. This phase improves measured throughput and working memory without changing MERO-BP's update rule, default parameters, first-valid termination or random decisions.

## Read and establish the baseline

Read `AGENTS.md`, `STATUS.md`, `docs/algorithm.md`, `docs/numerics.md`, `docs/python_api.md`, `docs/integration_contract.md`, the relevant `docs/modules/` files, and the accepted Phase 5 evidence. Inspect the actual code and test outputs. Run the current quick tests and the selected conformance fixtures before modifying a hot loop. Record the starting commit, compiler and flags, Python/package versions, CPU, and existing numerical failures, if any. Resolve pre-existing correctness failures before labeling changes as optimization.

Use the fixed MERO defaults. Keep explicit physical shot IDs for archived replay and the specified content-derived IDs for the native syndrome-only adapter. Never change IDs to simplify vectorization or batching.

## Delegate with explicit ownership

Assign one child to profile CPU time, allocations and peak memory without editing numerical code. Assign a second child a bounded optimization in a specified module. Assign a third child independent numerical and API audit of the proposed change. Do not run competing full-machine benchmarks concurrently. The parent owns integration, benchmark design, complete gates and Git operations. Reuse child slots sequentially as needed.

## Measurements and permitted work

Create a reproducible benchmark command with a machine-readable result file. Use the same graph, syndrome rows, seed and IDs for comparisons; include the small standard surface graph and BB72 from the pinned simulator. Separate graph/decoder construction, sampling, Python/C++ crossing, decoder work, and total native experiment throughput. Run enough repetitions to report a stable median and spread. Record graph dimensions/nonzeros, number of shots, batch size, iteration distribution, runtime thread count, peak RSS, and hot-loop allocation count. Include both easy terminating inputs and bounded difficult cases; do not optimize only the zero-syndrome fast path.

Prioritize changes supported by measurements:

1. Allocate graph and workspace once and reuse them across shots. Remove allocation, dictionary lookup and Python callbacks from the iteration loop.
2. Preserve one check-major message layout with the variable adjacency permutation. Reuse bounded scratch for prefix/suffix accumulation and avoid dense H or O.
3. Use a two-minimum check kernel only after it matches the independent exclusion-loop oracle on ties, degree-one checks and signed zeros.
4. Reduce offset histories to the mathematically sufficient per-variable summaries. Preserve chronological sums, phase boundaries and initialized histories; compare every offset to the dense test-only oracle. The default aligned six-pass schedule can use a block accumulator, while nondefault window/period settings retain bounded rings.
5. Fuse traversals only where the original floating-point operation order and old/new dependencies remain unchanged. Do not reconstruct V2C from clipped R or from a differently associated total sum.
6. Cross Python/C++ once per batch; keep sequential shot execution in C++, reuse a single workspace, and avoid a dense batch-by-variable correction output merely to calculate correction weight. Hashing at the bulk C++ boundary is optional and must preserve the exact specified BLAKE2b serialization and known-answer vectors.
7. An architecture-specific SIMD path is optional. Add it only if measured gains justify the extra state and all golden outputs, first-stop iterations, marginals, weights and RNG decisions remain conformant. Keep a portable scalar path. Do not make AVX-512, OpenMP or a worker pool an undeclared runtime requirement.

The runtime has one thread; the native simulator owns process parallelism. Do not create a second simulation scheduler, sampler or checkpoint store. The native `DecoderBatch` deliberately owns immutable array copies, so report that cost honestly and optimize within its contract.

No fast-math, unsafe reassociation, hidden float32 conversion, FMA contraction, relaxed stopping or changed clipping is permitted. A faster implementation with different logical outputs or first-stop iterations fails this phase.

## Verification gate

For each retained optimization, run the affected independent unit tests and a direct before/after comparison on identical inputs. Before accepting the phase, run:

- All C++ numerical and complete-decoder tests, plus supported sanitizer configurations.
- Python single/batch/detail, shape, ownership, guard, reset and chunk-invariance tests.
- Selected historical fixtures covering short convergence, bias-active convergence, late-phase convergence, syndrome-valid wrong-logical convergence and a capped nonconvergent shot.
- Default content-ID reproducibility and explicit-ID replay, including different batch partitions and native process counts.
- Native factory tests for original-prior correction weight, descriptor/model identity, metadata dtypes and local projected detector dimensions.
- Peak-memory and runtime-thread checks; no full trajectory or all-shot message histories may appear.

Record a table of baseline and final time/RSS/allocation measurements. Keep changes that produce a measured speed or memory benefit and remain maintainable. Revert speculative complexity that gives no measurable benefit. Hardware-dependent timing is evidence, not a flaky universal CI threshold.

## Required outputs and phase transition

Update affected module documentation with layout, ownership, arithmetic and performance decisions. Add the benchmark command, compact result data and `docs/phase_results/phase_06.md` with actual commands, exit statuses, conformance checks, benchmark measurements and independent review findings. Update `STATUS.md` and `docs/decisions.md`.

The parent reviews the final diff, runs the complete gate, commits intended files and pushes to the configured MERO repository branch. This phase commit/push is already authorized. Follow the documented blocked-push procedure if needed. Then proceed to Phase 7; do not initiate a hyperparameter sweep or algorithm redesign.

## Merged-main and cluster gate

Execute docs/cluster_test_matrix.md's allocation, steady-state, worker replication, backpressure and storage gates. Measure fully prepared coordinator, constructor and exercised worker peaks, actual threads, file-cache/tmpfs and input/output copies. Use the declared budget plus 20 percent initial headroom to choose workers and bounded buffers. Compare task 16/256 and microbatch 1/32 on the same science where the concrete tail-latency risk warrants it; avoid an open-ended tuning sweep. The native generic16MiB/1MiB profile and RSS telemetry are not a hard MERO bound. Record a matching resource receipt and offline wheel import. Optimizations keep exact numerical/reference parity.
