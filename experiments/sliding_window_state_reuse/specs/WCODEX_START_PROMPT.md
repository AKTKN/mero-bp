# Initial Codex prompt: persistent-state sliding-window experiment

You are working in my existing `mero-bp` repository. Implement and run the experiment specified in the accompanying **`SLIDING_WINDOW_IMPLEMENTATION_SPEC.md`**. Treat that document as the detailed algorithm, validation, workload, and reporting contract. Read it completely before implementation. This is an authorized implementation-and-experiment task, not a request to stop after writing a plan.

## Goal

Create an isolated research module under `experiments/sliding_window_state_reuse/` to compare cold-start sliding-window decoding with overlap-message and decoder-history reuse. The three decoder families are **standard min-sum BP, PriorTilt, and relay-bp**. Import and reuse public circuit preparation, detector metadata, matrix construction, deterministic sampling, and evaluation conventions from `qec-decoder-sim`.

Keep the production MERO-BP implementation, defaults, native extension, API, and existing experiments unchanged. Do not implement MERO as a fourth decoder for this study. Do not modify the simulator to add an adapter. Prefer the independent runner described in the specification. A separate module-owned Python namespace and native extension should provide resumable kernels and the complete native window loop.

The future idea of increasing the commit stride to catch up after expensive windows belongs only in `FUTURE_WORK.md`. Do not implement adaptive stride/window size, a new gain controller, search, an ensemble, or irreversible decimation of overlap variables.

## Begin autonomously

1. Read the repository's current `AGENTS.md`, status files, working-tree status, build/test instructions, and the complete accompanying specification. Preserve unrelated or uncommitted user work. Work on a dedicated research branch or isolated worktree if appropriate.
2. Inspect the current `qec-decoder-sim`, PriorTilt, relay, and Gong sliding-window source/API identities. The specification lists revisions inspected during preparation; compare with the installed revisions and record actual pins rather than resetting my checkout.
3. Add a scoped experiment `AGENTS.md` explaining that this user request authorizes these three decoder families in this independent module. It is a narrow exception to the existing single-production-decoder scope, not permission to modify the production algorithm.
4. Create `STATUS.md`, source/parameter manifests, and the module skeleton. Define graph/commit, state/clock, RNG, and output contracts before parallel implementation.

Manage the work as the parent agent. Delegate source/API verification, kernel coding, graph/window coding, and independent tests/audit to subagents when available. Assign nonoverlapping files or worktrees and integrate their outputs yourself. An independent reviewer should inspect the final commit logic and metrics. If subagent tools are unavailable locally, execute the same responsibilities sequentially without pretending delegation occurred.

## Non-negotiable correctness requirements

- Use semantic detector-round metadata and stable global variable/check/edge IDs. Do not infer time from arbitrary coordinates or recreate variable identities independently in each window.
- Keep the physical prior L immutable. Reused marginals/messages initialize inference state; they are not new channel priors to which the same retained messages are added again.
- Commit each fault variable exactly once. Update future residual syndromes and predicted observables by GF(2) parity exactly once. Include the terminal readout block and final multi-block commit.
- Keep future detector values and true observables inaccessible to the current decoder. The evaluator alone uses observable truth.
- Preserve PriorTilt's six-iteration interval sums/extrema, offset replacement, phase clock, and partial intervals. Preserve relay's per-iteration marginal memory and its genuine leg resets. A window shift is not a relay-leg transition.
- At a simultaneous shift/intervention boundary, finish the current sweep, commit, map/reset state, execute the pending pulse or leg reset once, and then begin C2V. Prior padding fills only elapsed missing slots of the current statistics interval; future slots do not contribute yet.
- The window-local message-reuse mode must reset auxiliary/control state before copying messages, so a native initializer cannot overwrite the copied V2C values.
- Use the specified common completed-sweep stopping rule and bounded force-commit fallback. Every arm uses the last live candidate at its cap; if the retiring checks are invalid, record a sticky failure and continue. No main-experiment OSD, hidden rescue, or decoder-specific candidate selection.
- Export coherent state. Check unchanged-graph pause/resume, graph remapping, intervention timing, signed-zero/tie behavior, and source-specific numeric conventions. Do not introduce MERO's clip 128 into other algorithms.
- Distinguish exact source arithmetic tests under identical replayed draws from the explicitly keyed streaming RNG. Do not claim bitwise stochastic agreement for different RNGs.
- Count actual C2V and V2C output computations, including any boundary/export completion. Do not infer total edge work from iteration counts alone.

## Required comparison

The primary modes are `cold`, `messages`, `messages_global_clock`, and `full_state`. For PriorTilt and relay, these separate message reuse, clock continuation, and auxiliary-history carry. For standard min-sum, all three reuse modes collapse to `messages`; test that equivalence and simulate only the two distinct arms. There are ten distinct primary arms.

Implement the smaller diagnostic comparisons: marginal-only initialization without prior replacement, boundary-history reset, and exact reversible active skipping. The active mode must match its dense parent before it contributes experimental results. Follow the specified sampling subsets; do not silently drop requested diagnostics or turn approximate hard-decision freezing into exact message freezing.

## Validation gate before the main study

First reproduce the public sliding-window driver's behavior on BB72 [[72,12,6]], p=0.004, six source repetitions, Z memory, W3/F1, real-column `method=0`, no shortening. Use the same reference-only `ldpc.BpOsdDecoder` backend, BP200/min-sum/alpha 1/OSD_CS10, inside both the pinned upstream driver and the new cold driver. OSD is allowed here solely as the oracle for validating window management.

Require zero per-window and final discrepancies on 1024 common shots: matrices/IDs/priors, residual inputs, commit decisions, retiring checks, correction, and observables. Add the deterministic toy fixtures and terminal/tail checks in the specification. Then record a 4096-shot independent small-code numerical sanity run with both drivers. Preserve the source's circuit and probability-conversion conventions for this fixture, separately from the main exact-merge model. Do not use an unrelated modern noise profile and label it a paper reproduction.

The specification also lists an optional 10,000-shot BB144 recorded notebook anchor. Exact BB72 public-driver agreement is the mandatory gate; do not block the task on reproducing a rare-error published curve. A failed exact gate blocks the main campaign until fixed.

Implement and execute meaningful C++ unit tests and Python integration tests for all requested kernels, graph/commit bookkeeping, state transport, RNG, counters, and worker/batch/resume invariance. Test both successful and unresolved cases, including PriorTilt and relay phase boundaries. Recheck production MERO regression smoke after integration.

## Main experiment and local resources

Use the specification's frozen starting configuration: Gong-derived BB144, p=0.003, Z memory with full physical syndrome extraction and z_only decoder view, 48 extraction repetitions, W6/F1, 256 sweeps per window, float64, and the stated PriorTilt/relay parameter profiles. Use 200,000 independent physical shot streams shared across all ten primary arms. This entails 2,000,000 primary decoder-stream executions; it is not 200,000 aggregate decoder calls.

Run the independent 1024-shot pilot first to estimate runtime and choose worker/microbatch sizes. Follow the prescribed 10,000-shot diagnostic subsets and the four small W/B checks, using the same physical main-shot IDs. Do not tune decoder parameters per mode or change the primary comparison after observing its results.

Use at most eight CPU cores total, one native thread per worker, bounded in-flight work, fixed source-block sampling identities, sparse immutable topology, O(active-window) decoder state, and compact batched output. Do not store all trajectories, allocate all-shot edge arrays, precompute all gamma tables, or write one file per shot/window. Keep at most the small bounded diagnostic reservoir. Make the run restartable without duplicated or omitted rows, and verify invariance to worker count and microbatch changes.

Show progress through `STATUS.md` and concise updates. Continue already authorized local work without routine permission requests. If a genuine external-access dependency blocks a required gate, identify it precisely and finish the unblocked work; never invent validation success. A session/runtime interruption should leave a deterministic resume command and exact completed ranges, not a falsely completed report.

## Analysis and completion

Report logical block mismatch E, any invalid-commit U, syndrome-valid logical failure W, and total failure F=E or U. Report both E/N and F/N, with explicitly labelled per-round normalizations and raw counts. Include per-window and per-shot mean/p99 iterations, cap-hit rates, commit-event and retiring-check inconsistency rates, total C2V/V2C edge work, work per extraction round, and runtime/RSS. Use paired comparisons on identical shot IDs and resample complete physical streams for uncertainty, not correlated windows.

Explain the measured effects of message reuse, clock continuation, history carry, boundary handling, and W/B. The result may show improvement, a tradeoff, or no benefit; report what the data support. Do not turn a numerical mismatch into a mechanism claim or present pilot counts as the completed main sample.

At each completed phase, run its acceptance checks, update context documentation, commit on the research branch, and push that branch when the configured remote and existing session authorization permit. Do not merge into main or commit generated large datasets. A remote push problem should not discard or block valid local implementation work.

Finish with the implemented module, tests, documented CLI commands, source/configuration manifests, small reference fixtures, compact data, an English Markdown validation report and experiment report, readable PDF/PNG figures, and a reproducibility ZIP containing code/configurations and the minimal data needed to regenerate the analysis. Exclude environments, build directories, giant trajectories, and redundant raw samples. Audit and recount the saved results before reporting completion.

Start with repository inspection and Phase 0 now, then proceed through the gated phases in the specification until the authorized task is complete.
