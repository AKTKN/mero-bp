# MERO-BP repository instructions

## Objective and scope

Implement the single selected MERO-BP decoder as a modular C++17 numerical core with a Python package. Follow `docs/algorithm.md`, `configs/mero_default.json`, and `docs/numerics.md`. Preserve the selected algorithm while optimizing allocation, storage, traversals, and Python/C++ communication. Do not implement the historical experimental model families, hyperparameter searches, postprocessing, or new control rules.

The deliverable is complete after the package integrates with the **pinned main revision** of `AKTKN/qec-decoder-sim`, runs its standard surface-code and BB72 smoke experiments, produces the requested rsmf figures and reproducible data, and the user explicitly accepts the result. Until that acceptance, the final state is `AWAITING_USER_ACCEPTANCE`.

## Start and resume

Read `STATUS.md`, `docs/implementation_plan.md`, `docs/decisions.md`, and the current phase prompt. Read the affected module documents before editing. `START_PROMPT.txt` is the initial parent-agent instruction. `prompts/RESUME.md` is the restart instruction. Inspect the real worktree, branch, upstream, and test artifacts; documentation is not evidence that an unexecuted test passed.

This extracted repository is a **setup kit**, not a completed decoder. Initial numerical/runtime phases are NOT_STARTED. Do not infer implementation completion from the presence of build configuration, specifications, or golden fixtures.

## Parent and child agents

The parent owns planning, integration, phase acceptance, STATUS updates, commits and pushes. Delegate independent work to children: source/API research, narrowly scoped implementation, independent tests, and read-only audit. Prefer at most three active children, each with explicit files/symbols, inputs, outputs, and an acceptance check. Child agents inherit the selected parent model unless the user requests otherwise.

Give each coding child a disjoint file set, or an isolated worktree and branch. Do not let concurrent children edit the same file, regenerate the same fixture, or run mutating Git commands in a shared worktree. A reviewer audits code it did not author. Child reports must identify modified files, commands, actual results, and remaining issues. The parent reviews the diff, integrates, and reruns the phase gate. Do not mark a phase complete from a child's verbal report alone.

If the local Codex client lacks child-agent support, record the concrete capability limit and perform the same roles sequentially. Never claim that delegation occurred when it did not. Project `.codex` roles are convenience definitions; do not weaken the user's client permissions to activate them.

## Algorithm invariants

- Current marginal: `R = clip((L + b) + Q)`. No direct common memory term is added to R.
- Common memory `P = gamma * (old_R - L)` enters V2C. Separate destination subtraction uses **old** accumulated C2V history.
- All new C2V messages use the previous V2C array. Use flooding, not layered updates.
- V2C excludes the current destination message through the specified prefix/suffix sums; it is not reconstructed from clipped R.
- The first two completed iterations apply zero memory by default, while histories continue to update.
- Offset pulses use only completed previous iterations, replace the old offset, and retain the absolute phase and RNG clocks.
- Stop at the first syndrome-valid hard decision. Ground-truth observables never enter decoder decisions.
- One production algorithm, float64, immutable prior, independent per-shot reset, no internal worker threads.

## Testing and optimization

Use hand-derived tiny H/syndrome/prior cases, independent exclusion-loop and history oracles, and supplied data-only regression fixtures. A reference that calls production numerical helpers is not independent. Expected values are not adjusted to accommodate a failing implementation. Fixture changes require a documented source discrepancy and independent review.

Every numerical unit has C++ tests. Run standalone CTest, meaningful Python tests, and sanitizers at the specified gates. Preserve signed zero, arithmetic ordering, history recomputation, clipping sites and integer RNG behavior. Disable fast math and FMA contraction. Do not silently replace the specified numerical semantics with a tolerance-based success criterion. Validate outputs and first-stop iterations exactly on the selected conformance suite.

Optimize after establishing scalar correctness. Keep reusable state O(E + (W_mu + W_A + W_b)N + M + K + nnz(O)); no dense Tanner matrices or full-shot/full-iteration trajectories in production. Total batch result memory includes its requested outputs, especially S by N marginals. Each retained optimization needs correctness parity and a measured speed or memory benefit. Runtime threads default to and remain one; outer simulation owns multiprocessing.

## Interfaces and documentation

Use `docs/python_api.md` and `docs/integration_contract.md` for public interfaces. Constructor parameters must expose every tunable in `configs/mero_default.json`; omitted values use that exact default. Derived mu and A are not scalar knobs; their history windows are configurable. Do not add unrelated experimental algorithm switches.

Keep per-module documentation in `docs/modules/`. On changes, record inputs/outputs/shapes, invariants, update order, memory ownership, tests and any measured performance evidence. Keep `docs/decisions.md` concise and append reasons for material changes. Include the original PriorTilt citation where its offset rule is documented.

## Git and phase gates

The user has authorized the parent to commit and push after each accepted phase. Complete and review the phase, update STATUS and the phase evidence document, commit intended files, and push to the configured remote/branch; then proceed without asking for routine confirmation. Check that the remote/branch is the user's intended MERO-BP repository. Do not invent a remote URL, create a remote repository, force-push, overwrite unrelated work, or push to qec-decoder-sim as part of an ordinary phase.

If a remote is absent or access prevents pushing, finish the local phase and preserve its commit. Record PUSH_BLOCKED and the exact missing setting; request only that missing information while continuing independent authorized local work. Do not call the push gate complete until verified. A user-configured protected branch may require a feature branch; preserve that policy.

Commit compact fixtures, configuration, code, docs, aggregate smoke results and final figures. Ignore build products, environments, caches and large simulation stores. Preserve enough manifests/checksums/commands to recreate ignored outputs. Do not change or publish a license without an existing project choice; this does not block local implementation or tests.

## Completion

The parent must inspect the actual final figures, verify the installed wheel and import-based integration, report the actual smoke counts and test/benchmark results, and leave STATUS at AWAITING_USER_ACCEPTANCE. Close the project only when the user says the result is acceptable.

## Cluster scope and acceptance

Use the exact merged main pin. Read docs/cluster_execution.md, docs/memory_budget.md and docs/cluster_test_matrix.md before implementing batching or integration. Native resource estimates do not introspect MERO and native RSS reporting does not enforce a limit. Record a matching measured resource profile; use explicit bounded process/task/microbatch/writer settings and one physical point/view per production run. Large shot requests use independent replicas with unique tracked seeds/indices and separate run directories, never multiple writers into one store.

Public detail outputs have a checked byte budget and a bounded iterator. Native integration always uses get_detail=False and never allocates hidden batch-by-mechanism arrays. C++ allocation accounting is exact for owned vector capacities; process memory and file-cache/tmpfs are measured separately.

Do not weaken upstream durability or invent summary-only configuration. Resume and end summary scan stored data, progress metadata grows with segments, and task logging scales with task count. Keep runs bounded and aggregate committed batches incrementally. Actual MERO load/resource tests and offline-wheel verification are required gates. The setup's native infrastructure tests are not completed MERO tests. If upgrading an existing implementation, follow UPGRADE_PROMPT.txt and preserve completed code, status, tests and Git history.
