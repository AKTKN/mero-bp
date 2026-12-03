# Project status

State: AWAITING_USER_ACCEPTANCE

The implemented MERO-BP decoder passed the numerical, interface, native execution, bounded resource and offline deployment gates. The fixed standard surface and BB72 experiments and figures are ready for review.

## Phase ledger

| Phase | Work | State | Evidence | Local commit | Push |
|---|---|---|---|---|---|
| 0 | Environment, contracts and build scaffold | LOCAL_VERIFIED | [Evidence](docs/phase_results/phase_00.md) | `8799688` | PUSH_BLOCKED |
| 1 | Sparse graph, parameters and numerical units | LOCAL_VERIFIED | [Evidence](docs/phase_results/phase_01.md) | `0486311` | PUSH_BLOCKED |
| 2 | History, memory, RNG and offset units | LOCAL_VERIFIED | [Evidence](docs/phase_results/phase_02.md) | `3f4138d` | PUSH_BLOCKED |
| 3 | Complete scalar C++ decoder | LOCAL_VERIFIED | [Evidence](docs/phase_results/phase_03.md) | `2e6e7c9` | PUSH_BLOCKED |
| 4 | Python API, single/batch/detail paths | LOCAL_VERIFIED | [Evidence](docs/phase_results/phase_04.md) | `bd54b25` | PUSH_BLOCKED |
| 5 | Native qec-decoder-sim integration | LOCAL_VERIFIED | [Evidence](docs/phase_results/phase_05.md) | `2a3ac45` | PUSH_BLOCKED |
| 6 | Correctness-preserving optimization and deployment | LOCAL_VERIFIED | [Evidence](docs/phase_results/phase_06.md) | `c3d5e77` | PUSH_BLOCKED |
| 7 | Surface/BB72 smoke experiments and rsmf figures | LOCAL_VERIFIED | [Evidence](docs/phase_results/phase_07.md) | `4b79928` | PUSH_BLOCKED |
| 8 | Independent audit and user review | AWAITING_USER_ACCEPTANCE | [Evidence](docs/phase_results/phase_08.md) | See Git log | PUSH_BLOCKED |

## Handoff

- Local branch is `main`. The extracted project had no Git metadata and still has no remote. Supply the intended MERO-BP remote URL and branch to enable the authorized pushes.
- The simulator source pin is `ab548e71034f02f7458d0dd035e20768a6c8b319`. The offline simulation wheel and resource profile identify the exact build. [Deployment receipt](artifacts/summary/mero_deployment.json) · [Measured profile](artifacts/summary/mero_bb72_profile.json)
- Native raw Parquet stores remain in `runs/`. The compact counts, run identities, test commands and hashes are available with the figures. [Counts](artifacts/summary/mero_smoke.json) · [Manifest](artifacts/summary/mero_smoke_manifest.json) · [PDF](artifacts/figures/mero_smoke.pdf) · [PNG](artifacts/figures/mero_smoke.png)
- The final local verification includes 6/6 Release CTests, 6/6 ASan/UBSan CTests, 64 Python tests and 13 subtests, independent raw-count verification and byte-identical PDF/PNG replot.
- Review the implementation and figures. Final acceptance is pending.
