# Implementation phases and parent gates

The parent executes the phases below from `START_PROMPT.txt`. It may overlap independent research, tests and coding across children with explicit file ownership. Numerical dependencies remain sequential. A phase is complete only after the parent has inspected the changes, run the required checks, recorded evidence, committed and pushed to the configured MERO repository branch. A missing remote is recorded as PUSH_BLOCKED while independent local work continues.

| Phase | Prompt | Concrete result | Main acceptance evidence |
|---|---|---|---|
| 0 | `../prompts/phases/00_environment_and_contracts.md` | Local toolchain, dependency pin, remote/branch, build/test plan | Source contract and environment verified; setup validation |
| 1 | `../prompts/phases/01_graph_and_numeric_units.md` | Graph/config, C2V, variable fields, parity/weight units | Hand-derived C++ tests, standalone CTest and sanitizers |
| 2 | `../prompts/phases/02_memory_and_offset_units.md` | Histories, gamma, keyed RNG, offset scheduler | Exact unit/known-answer/boundary tests |
| 3 | `../prompts/phases/03_scalar_decoder.md` | Complete reusable single-thread scalar engine | Tiny H/s/p decodes, reset, first-stop and all historical goldens |
| 4 | `../prompts/phases/04_python_api_and_batch.md` | Installed Python package, single/batch/detail APIs | Ownership/GIL/shape/RNG/batch tests and clean wheel install |
| 5 | `../prompts/phases/05_native_integration.md` | Native external factory, import-based driver and tiny runs | Real main provider/adapter/storage/resume tests |
| 6 | `../prompts/phases/06_optimization.md` | Profiled storage/kernel/boundary optimizations and cluster admission | Same conformance; measured RSS/threads/allocations, backpressure/resume and offline wheel |
| 7 | `../prompts/phases/07_smoke_and_figures.md` | Surface/BB72 sweep data and rsmf PDF/PNG | Actual committed counts, correct metrics/CI, visual inspection |
| 8 | `../prompts/phases/08_final_audit.md` | Independent final audit and user review package | Installed package + reproducibility + outputs; acceptance pending |

## Definition of a phase evidence record

Create `docs/phase_results/phase_XX.md` with its objective and scope, source revision/configuration, modified modules, exact commands actually executed, exit codes and concise numerical results, independent review findings and resolutions, and what remains. Do not paste very large logs or claim a test passed because a command was proposed. Link compact machine-readable summaries or sanitized local log paths when useful.

Update STATUS with the next concrete step. Include environment versions and compiler flags in the first record. Record the parent commit and pushed remote ref using actual Git output. Do not write the hash of a not-yet-created commit into its own tracked content. The next evidence update can identify the prior phase commit.

## Parallel roles

The source researcher checks pinned external APIs and citations. The core implementer owns specified C++ files. A Python implementer can work independently after the C++ boundary is frozen. The test agent owns independent expected results and tests, not the implementation it is checking. The read-only auditor checks mathematical dependencies, buffer ownership and integration identity. Parent-owned shared files include root configuration, the phase ledger and decisions.

Research and test design can run while a preceding numerical unit is implemented. Do not start performance rewrites before scalar conformance. Do not start the full figure sweep before native integration and performance/memory checks. Do not overlap multiple memory-heavy simulations merely because agents are available.

## Definition of final completion

The package must expose the requested API and all defaults, pass its meaningful numerical/interface tests, run the native standard surface and BB72 cases, produce real rsmf figures from saved data, and provide reproducible commands and measured resource usage. It should be installable from a wheel without a repository-relative data path. The core should import without the optional simulator/plot stack.

After these gates, the parent reports results and sets `AWAITING_USER_ACCEPTANCE`. It does not add a new model, parameter search or comparison campaign. The user closes the task by accepting the delivered implementation and figures.

## Cluster deliverables within the existing phases

Phase 3 supplies owned-buffer introspection; Phase 4 adds bounded public I/O; Phase 5 supplies the main-import runner and explicit scratch/profile admission; Phase 6 validates resource/transport/storage and offline deployment; Phase 7 produces streaming aggregates and actual rsmf output. See cluster_test_matrix.md for the concrete assertions. This adds engineering gates without changing the nine-phase numerical dependency order or introducing additional decoder models.
