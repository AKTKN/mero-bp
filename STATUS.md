# Project status

State: IMPLEMENTATION_IN_PROGRESS

The specification, prompts, build scaffold and data-only conformance fixtures are prepared. Main integration and cluster resource/storage design have been audited; see docs/cluster_audit.md. The production MERO-BP implementation and smoke experiments have not been run in this repository.

## Current task

Finish independent acceptance audit of the installed wheel and generated figures.

## Phase ledger

| Phase | Work | State | Evidence | Commit | Push |
|---|---|---|---|---|---|
| 0 | Environment, contracts and build scaffold | LOCAL_VERIFIED | [Evidence](docs/phase_results/phase_00.md) | See Git log | PUSH_BLOCKED |
| 1 | Sparse graph, parameters and numerical units | LOCAL_VERIFIED | [Evidence](docs/phase_results/phase_01.md) | See Git log | PUSH_BLOCKED |
| 2 | History, memory, RNG and offset units | LOCAL_VERIFIED | [Evidence](docs/phase_results/phase_02.md) | See Git log | PUSH_BLOCKED |
| 3 | Complete scalar C++ decoder | LOCAL_VERIFIED | [Evidence](docs/phase_results/phase_03.md) | See Git log | PUSH_BLOCKED |
| 4 | Python API, single/batch/detail paths | LOCAL_VERIFIED | [Evidence](docs/phase_results/phase_04.md) | See Git log | PUSH_BLOCKED |
| 5 | Native qec-decoder-sim integration | LOCAL_VERIFIED | [Evidence](docs/phase_results/phase_05.md) | See Git log | PUSH_BLOCKED |
| 6 | Correctness-preserving optimization | LOCAL_VERIFIED | [Evidence](docs/phase_results/phase_06.md) | See Git log | PUSH_BLOCKED |
| 7 | Surface/BB72 smoke experiments and rsmf figures | LOCAL_VERIFIED | [Evidence](docs/phase_results/phase_07.md) | See Git log | PUSH_BLOCKED |
| 8 | Independent audit and user review | NOT_STARTED | — | — | — |

## Parent-maintained handoff

- Current commit/branch/remote: local main, no remote configured.
- Simulator source: see `configs/upstream_lock.json`; use the exact merged main commit.
- Environment and dependency lock: [Environment](docs/environment.md) and [dependency lock](requirements/development.lock).
- Active child agents and file ownership: none at setup delivery.
- Last executed checks: setup integrity, pinned native contract tests, and TeX/PNG probe. See Phase 0 evidence.
- Next command: `cmake --preset dev` after implementing Phase 1 units.
- Blocking information: configure the intended MERO repository remote if it is not already present. Do not invent one.
- Final acceptance: pending; user approval is required after figures and evidence are presented.

For each accepted phase, add `docs/phase_results/phase_XX.md` with commands, exit status, actual tests/measurements, review findings and remaining issues. Record the commit hash in the next status update or external Git log; do not fabricate a self-referential hash in the commit being created.

## Cluster acceptance ledger

Native source/configuration and bounded infrastructure probes are setup evidence, not a MERO load test. The implementation must still supply: constructor/native high-water memory; short/long shot steady RSS; actual worker/task budgets; memory/overflow rejection; interruption/resume equivalence; bounded analyzer; shared-filesystem byte/file measurements; offline wheel import; and actual surface/BB72 figures. These are Phase 4–8 gates, not unrequested large simulation campaigns.

If applying this kit to an already implemented repository, preserve its ledger and use UPGRADE_PROMPT.txt; do not overwrite completed status with this template.
