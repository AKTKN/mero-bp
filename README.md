# MERO-BP

MERO-BP is the selected sparse message-memory min-sum decoder described in [the algorithm specification](docs/algorithm.md). The intended package has a modular C++17 core and a Python interface for single-shot and batch decoding. Its prior-offset construction is attributed to Min Ye and Nicolas Delfosse, [PriorTilt](https://arxiv.org/abs/2611.13373) (2026).

**This archive is a repository setup kit.** It contains the exact selected specification/defaults, independently checked data-only test fixtures, implementation plans, agent prompts, build scaffolding and native simulator configuration. The production decoder and smoke figures are implemented locally through the phases below. No completed runtime implementation is claimed by this setup.

## Start in VSCode with Codex

1. For a new implementation, extract the archive and open the contained `mero-bp/` folder as the repository root. There is no embedded `.git` directory.
2. Use an existing intended MERO remote/branch or configure one in Phase 0. Do not point this repository's origin at qec-decoder-sim.
3. Read `START_HERE_JA.md` if preferred, then paste the complete text of [START_PROMPT.txt](START_PROMPT.txt) into the local Codex conversation.
4. The parent coordinates child agents, unit tests, audits, phase evidence, commits and pushes. Each subsequent phase has an English prompt in [prompts/phases](prompts/phases/).
5. Review the working package and actual rsmf figures at the final handoff. The agent leaves `AWAITING_USER_ACCEPTANCE` until you approve.

An initial integrity check is available before implementation:

```sh
python scripts/validate_setup.py --verify-delivery
```

The CMake configuration intentionally reports that Phase 1 is not implemented until real core source and tests exist. The setup-integrity workflow verifies files/data only. Phase 1 adds numerical CI; Phase 4 adds wheel/Python CI. Do not interpret the initial integrity workflow as decoder correctness evidence.

## Selected simulator target

Use [`AKTKN/qec-decoder-sim`, `main`](https://github.com/AKTKN/qec-decoder-sim/tree/ab548e71034f02f7458d0dd035e20768a6c8b319), pinned at `ab548e71034f02f7458d0dd035e20768a6c8b319`. This is the merged main version requested by the user; the dependency is pinned for reproducibility. The source inventory, actual API contracts and configuration preparation checks are retained in [docs/source_audit](docs/source_audit/).

The native integration entry point is `mero_bp.integrations.qec_decoder_sim:create_decoder`. It returns the native predictions, original-prior correction weight and namespaced iteration/convergence metadata. The MERO repository imports the simulator's public native APIs and standard providers. It does not require an upstream registry patch, legacy Sinter wrapper, or copied simulation engine.

## Target public API

```python
decoder = MeroBPDecoder(
    check_matrix=H,
    observable_flip_matrix=O,
    prior=p,
    parameters=None,
    get_detail=False,
)
one = decoder.decode(syndrome)
many = decoder.decode_batch(syndrome_batch)
```

Results contain `estimated_observables`, `correction_weight`, `iterations`, `converged`, and `marginals` when requested. The full input/output shape and ownership contract is in [docs/python_api.md](docs/python_api.md). Explicit shot IDs are supported for historical numerical replay; a specified syndrome-content ID makes omitted-ID native calls invariant to batch/process partitioning.

All tunables are exposed with [the selected default configuration](configs/mero_default.json): two warmup iterations, eight-step mu/A windows, gamma coefficients 0.2/0.8, destination-history weight 0.5, clipping 128 and the selected three-phase offset schedule starting at iteration 61. The current marginal contains no direct common memory term. Numerical order is specified in [docs/numerics.md](docs/numerics.md).

## Implementation phases

| Phase | Result |
|---|---|
| 0 | Environment, contracts, dependency pin and repository bootstrap |
| 1 | Sparse graph, parameters and independent numerical units |
| 2 | Marginal histories, strength, RNG and prior-offset units |
| 3 | Complete scalar C++ decoder and golden conformance |
| 4 | Python single/batch/detail interface and installed wheel |
| 5 | Native simulator factory and actual tiny integration runs |
| 6 | Measured correctness-preserving optimization |
| 7 | Standard surface/BB72 smoke sweeps and rsmf PDF/PNG |
| 8 | Independent final audit and user acceptance |

The parent owns phase gates and Git operations. Persistent handoff documents are [AGENTS.md](AGENTS.md), [STATUS.md](STATUS.md), [docs/decisions.md](docs/decisions.md), module documents and phase results. Optional project-local Codex roles and plain role prompts are included. No model or permission override is set.

## Tests and resource policy

The kit includes hand-derived unit expectations, six complete tiny H/syndrome/prior cases and five small selected historical shots. Reference fixture integrity and outputs were checked against the supplied original kernels; the new implementation must independently reproduce them. The latter data cover early/late convergence, valid wrong-logical convergence and capped nonconvergence. No previous experimental decoder code is shipped.

The runtime is single-threaded and uses one reusable sparse workspace per instance. The simulator owns multiprocessing. No full trajectories are saved, and native smoke runs do not save final marginals. Optimization must retain the selected arithmetic and pass numerical/batch/ownership tests, with actual throughput/RSS/thread measurements.

## Smoke output

Minimal configs use 32 shots per point and both xyz/z_only views. Figure configs use 1024 shots per point, p=.001,.002,.003,.005, surface distances 3/5 with rounds=d, and standard BB72 with six rounds. Figure runs use z_only. The chosen points are bounded smoke checks and are not a new parameter search.

Use the simulator's surface parity and BB block-survival per-round definitions with 95% Clopper–Pearson bounds. The thin MERO analyzer produces separate panels, saved aggregate data, vector PDF and its rasterized PNG through rsmf. Details are in [docs/smoke_and_evaluation.md](docs/smoke_and_evaluation.md). The final figures and reported counts are generated in Phase 7, not included as precomputed claims in this setup.

## Development environment

Phase 0 records actual tested versions and a dependency lock. The initial build uses CMake, Ninja, scikit-build-core and pybind11. `requirements/integration.txt` pins the external simulator revision, Stim 1.16.0 and rsmf 0.2.1. The TeX/RevTeX and pdftocairo prerequisites are checked before the smoke phase. The primary example environment is Linux/WSL; adjust the VSCode interpreter path for the local environment without changing numerical semantics.

The package's eventual install/build/test commands are established by Phase 1/4. The scaffolding does not install a dummy decoder. See [docs/provenance.md](docs/provenance.md), [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md), and [docs/references.bib](docs/references.bib) for attribution and source boundaries.

## Main and cluster update

For an existing implementation, use [UPGRADE_PROMPT.txt](UPGRADE_PROMPT.txt) and [the migration guide](docs/migration_main.md), preserving local code, tests, status and Git history. For a fresh repository use START_PROMPT.txt.

Read [the source audit](docs/cluster_audit.md), [cluster execution design](docs/cluster_execution.md), [memory accounting](docs/memory_budget.md) and [cluster test gates](docs/cluster_test_matrix.md). Native main has bounded workers/transport/storage buffers, but its external-decoder memory allowance is generic; resume validates all saved rows and progress metadata grows with segment count. The design therefore uses measured worker limits, one-point runs, bounded shot replicas, streaming analysis and a single native writer per run.

`configs/cluster_surface.yaml` and `configs/cluster_bb72.yaml` are validated one-point configuration templates, not executed runs. `scripts/plan_cluster.py` calculates a transparent allocation/disk envelope; `scripts/make_cluster_configs.py` prepares independent replica YAMLs without launching jobs. No new MERO equations or defaults are introduced. Production readiness still requires actual compiled MERO resource measurements.
