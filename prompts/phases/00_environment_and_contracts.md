# Phase 0 — Environment, contracts and repository bootstrap

You are the parent agent. Read root AGENTS.md and STATUS. This phase prepares a concrete implementation environment; it does not declare the decoder complete.

## Work

1. Run `python scripts/validate_setup.py`. Inspect the actual Git worktree, remote, current branch and upstream. If the extracted folder is not a Git repository, initialize it without discarding any files. The user authorized phase commits and pushes. If the remote is absent, finish this local phase and request only its intended URL; do not invent or create a remote.
2. Read the complete numerical/default/API contracts and the selected source audit. Verify `main` at the exact commit in `configs/upstream_lock.json`. Install or inspect that commit in an external ignored directory or a separate environment. Do not silently track main or a newer descendant. If the user changes the pin, audit real changed APIs and regenerate evidence.
3. In parallel, delegate: (a) pinned API/build-environment verification; (b) independent numerical/fixture review; (c) build/test planning. Assign disjoint outputs. Check local child-agent support; use the documented roles without changing global permissions or inventing model settings.
4. Establish Python, C++17 compiler, CMake, Ninja, NumPy/SciPy, scikit-build-core and pybind11. Use Python 3.11 or 3.12 for the primary tested development environment. Inspect the scaffold pyproject/CMake/presets and complete any environment-specific adjustments. Do not make architecture-specific binaries mandatory.
5. Install the pinned qec-decoder-sim benchmark and analysis extras from `requirements/integration.txt`. Main provides `benchmark.api.preflight` (not exported by the package root), PBS scratch/resource helpers and runtime observations. Preflight instantiates actual decoders; parse YAML separately before MERO exists. Verify TeX/RevTeX and `pdftocairo` early for the required rsmf PDF path. Record concrete missing tools; do not claim a plot path is working before it is exercised.
6. Create `docs/environment.md` with actual versions, compiler/runtime flags, commands and dependency lock paths. Freeze a reproducible development dependency lock after resolution. Do not dump credentials or entire environment variables.
7. Review and finalize file ownership, module contracts and test commands. Keep the single MERO algorithm and all its selected defaults. Initial state must not include dense trajectories or previous experimental code. A license choice is separate from local implementation; preserve any existing user license and avoid inventing one.

## Gate

- Setup checks pass, fixtures and upstream source pin are verified, and no unresolved ambiguity changes the selected default equations.
- C++/Python/build/plot prerequisites and planned test commands are recorded from actual checks.
- Parent reviews child findings, updates decisions/STATUS, records Phase 0 evidence, commits and pushes as authorized (or explicitly records a concrete push blocker).

Proceed to Phase 1. Do not stop merely to ask whether the already requested implementation should continue.

## Merged-main and cluster gate

Read the main/cluster migration audit. Check actual allocation discovery, source pin, native config schemas and build-host/compute-host separation. Plan an offline wheelhouse and MERO-specific receipt. Record the current machine's allocation and filesystem; do not assume a particular cluster CPU/RAM size. This phase does not run a giant simulation or claim a measured MERO memory bound.
