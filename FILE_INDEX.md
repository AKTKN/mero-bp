# Setup file index

| Location | Content |
|---|---|
| START_PROMPT.txt / UPGRADE_PROMPT.txt | Fresh implementation / migration preserving existing work |
| START_HERE_JA.md | Extraction and local VSCode/Codex start instructions |
| AGENTS.md / STATUS.md | Repository rules, progress and continuation state |
| prompts/phases/00–08 | English implementation, test, audit and delivery instructions |
| prompts/roles/ / .codex/agents/ | Scoped researcher, implementer, tester and reviewer roles |
| docs/algorithm.md / numerics.md / parameters.md | Exact selected model, arithmetic and every default |
| docs/python_api.md / architecture.md | Python/C++ boundary, modules, ownership and sparse storage |
| docs/integration_contract.md | Actual main native factory and simulator interface |
| docs/modules/ | Per-module context templates for successor agents |
| docs/testing.md / tests/fixtures/ | Independent expectations and small selected reference data |
| configs/mero_default.json | Normative MERO parameter snapshot |
| configs/upstream_lock.json / requirements/integration.txt | User-selected simulator source pin |
| configs/smoke_*.yaml | Minimal integration and bounded figure sweeps |
| docs/smoke_and_evaluation.md | Exact per-family metric and rsmf figure requirements |
| docs/source_audit/ | Source hashes, API extraction and actually executed setup checks |
| CMakeLists.txt / CMakePresets.json / pyproject.toml | Modular C++/Python build scaffold |
| .vscode/ / .github/ | Local tasks and initial setup-integrity workflow |
| scripts/validate_setup.py | Integrity checker, no unimplemented decoder claims |
| docs/references.bib / THIRD_PARTY.md | PriorTilt and other primary-source attribution |
| SHA256SUMS | Checksums of delivered files before local implementation edits |

The production source/test directories are intentionally initialized for staged implementation. There is no copied multi-model experiment runtime, embedded Git history, native binary, virtual environment or full trajectory archive.

## Main/cluster additions

| Location | Content |
|---|---|
| docs/cluster_audit.md | Source-observed memory/I/O costs and executed probes |
| docs/cluster_execution.md | Process topology, replicas, scratch, storage and offline deployment |
| docs/memory_budget.md | Native capacities, copy costs and measured admission |
| docs/cluster_test_matrix.md | Concrete bounded resource/resume acceptance gates |
| docs/migration_main.md | Upgrade without replacing code, completed status or history |
| docs/modules/cluster.md | Runner/resource/analysis handoff contract |
| configs/cluster_*.yaml | Two main-schema one-point native templates |
| configs/cluster_budget.example.json | Explicitly unmeasured resource example |
| scripts/plan_cluster.py | Resource arithmetic, no simulation |
| scripts/make_cluster_configs.py | Native-validated independent replica manifest/configs |
| tests/setup/test_cluster_tools.py | Setup utility tests, not numerical tests |
| docs/source_audit/historical_code_family/ | Unchanged historical integration evidence |
