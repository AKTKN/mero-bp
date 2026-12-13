# Project status

State: ACCEPTED

The implemented MERO-BP decoder passed the numerical, interface, native execution, bounded resource and offline deployment gates. The user accepted the decoder, smoke results and figures on 2026-12-04 and authorized public publication.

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
| 8 | Independent audit and user review | ACCEPTED | [Evidence](docs/phase_results/phase_08.md) | `f7245c9` | PUSH_BLOCKED |

## Handoff

- Local branch is `main`. Publication awaits the intended public MERO-BP repository URL. The local checkout has no configured remote.
- The simulator source pin is `ab548e71034f02f7458d0dd035e20768a6c8b319`. The offline simulation wheel and resource profile identify the exact build. [Deployment receipt](artifacts/summary/mero_deployment.json) · [Measured profile](artifacts/summary/mero_bb72_profile.json)
- Native raw Parquet stores remain in `runs/`. The compact counts, run identities, test commands and hashes are available with the figures. [Counts](artifacts/summary/mero_smoke.json) · [Manifest](artifacts/summary/mero_smoke_manifest.json) · [PDF](artifacts/figures/mero_smoke.pdf) · [PNG](artifacts/figures/mero_smoke.png)
- The final local verification includes 6/6 Release CTests, 6/6 ASan/UBSan CTests, 64 Python tests and 13 subtests, independent raw-count verification and byte-identical PDF/PNG replot.

## Platform consumer integration

The platform consumer branch is **READY_FOR_CLUSTER_PILOT**. The public
campaign schema and simulator-owned MERO matrix adapter were tested with the
accepted native wheel. The workstation smoke completed 24 of 36 fixed-shot
points, covering 240,000 physical shots and 1,280,000 decoder rows in the
published figures. Twelve points remain below their fixed-shot targets and
are present in the portable job plan. The scheduler pilot and compute-node
receipts await a working PBS login route.

The new figures are **AWAITING_USER_REVIEW**.
[Completed local smoke reports](benchmarks/platform/reports/local-completed/README.md) ·
[Campaign commands](benchmarks/platform/README.md)

## Extended decoder campaign

The extended release is **READY_FOR_CLUSTER_PILOT** on `feat/extended-decoder-campaign`.
The published consumer uses five standard simulator adapters on the shared
Gong BB72 and BB144 matrices. Clean offline installation and the generated
PBS script rehearsal verified the 320-row pilot, exact 640-row continuation
and fresh comparison, and 160 BB144 rows across both views. Actual PBS
execution awaits a working cluster login. [Historical cluster start](benchmarks/platform/extended/CLUSTER_START_ARCHIVE.md) · [Historical pilot results](benchmarks/platform/extended/PILOT_RESULTS.md)

## Independent package installation

The upstream comparison is **READY_FOR_CLUSTER_PILOT** on compatible Linux
x86-64 hosts. Independent pip installation, replacement of a single native
wheel, local PBS emulation and all five native decoders passed verification.
BB72 committed 320 rows at 64 shots. Its two-worker continuation matched all
640 fresh rows and retained the original files. BB144 verified 160 rows across
both views and preflighted the three-rate research configuration. Real PBS
execution awaits a working cluster login. [Cluster start](benchmarks/platform/extended/CLUSTER_START.md) · [Upstream pilot results](benchmarks/platform/extended/PILOT_RESULTS_UPSTREAM.md)

## PriorTilt paper comparison

The separate BB144, BB70 and GB102 campaign is **READY_FOR_USER_REVIEW**.
The pinned simulator prepared 26 exact author inputs and 104 shared-matrix
cases. The local 256-shot screen committed 6,656 physical shots and 26,624
verified decoder rows. The BB144 16-to-32 continuation preserved every
accepted row and matched the fresh 32-shot run. The offline PBS preparation
rehearsal passed with a mocked scheduler. The first actual PBS pilot and
site resource measurements are pending user launch.
[Campaign status](benchmarks/platform/priortilt_paper/STATUS.md) ·
[Validation evidence](benchmarks/platform/priortilt_paper/VALIDATION.md) ·
[Pilot figure](benchmarks/platform/priortilt_paper/reports/local_256/paper_ler.pdf)

## Direct PBS Apptainer migration

The direct PBS Apptainer pilots cover BB72 and BB144 and preserve the
legacy preflight entry point. The BB144 pilot admits the Tesseract full view
separately within its existing allocation and writes one durable dataset.
The stock BeamSearch adapter retains the existing search settings.

Five local PBS launcher tests, 20 tests against the audited native wheel
and all six native CTest cases passed. The deployed cluster files matched
the migration manifest; the earlier PBS evidence remains the cluster smoke
record. See the [cluster start guide](benchmarks/platform/extended/CLUSTER_START.md).

## Serial / Layered study

The separate research API and Dev protocol have completed evaluation. The accepted
MERO default is unchanged. The new Release gate passed seven CTest cases,
including the five historical trajectories. The 32-shot BB144 X-memory smoke
checked 42 arms and 1,344 independent H/O evaluations with zero disagreements.
See [engine](docs/modules/study.md), [inputs](docs/modules/study_models.md) and
[diagnostics](docs/modules/study_tools.md).

The Dev stage at `9057715` covered 32,768 physical shots across eight points,
1,302,528 decoder outcomes, and 781,440 continuation steps. The separate
15,926 NC switch replays also passed independent checks. The chosen policy
and all thresholds are [frozen](benchmarks/serial_layered_study/frozen.json).
See [Cycle 1](docs/research/cycle1_diagnosis.md). Release and sanitizer
CTest passed 7/7 each. The tested CPython 3.12 wheel passed 86 pytest cases,
the optional OpenMP module passed its two-worker parity case, and the setup
suite passed 12 tests. A bounded 48-arm BB144 pipeline smoke verified all
1,536 outputs.

**AWAITING_USER_ACCEPTANCE** for the serial and layered study. The accepted
default MERO decoder is unchanged. Cluster pilots and Test ran from isolated
revisions without altering the pre-existing checkout. A first pilot detected
73 nonportable risk scores with identical decoder classifications. The
portable logarithm passed 71,898 Dev gate comparisons with no changes. Pilot
270344 matched all 1,344 paired outcomes exactly at `42dc058`.

PBS 270345 and 270346 evaluated 458,752 Test shots in nonoverlapping partitions.
PBS 270350 timed only the seven points outside the representative three and
ran after 270345 completed. Peak concurrency was two nodes. All three jobs
exited successfully. The Test audit checked 17,006,592 decoder outcomes,
6,702,080 intervention steps and 417,792 timed replays with zero discrepancies.
Final Release and sanitizer CTest passed 7/7 each. The experimental wheel
passed 91 Python tests, including the paired-analysis checks. The default
package remains accepted under the original ledger above.

[Final report in Japanese](docs/research/serial_layered_final_report_ja.md) ·
[Matched comparisons](docs/research/results/summary_ja.md) ·
[Verification](docs/research/results/verification.csv) ·
[Manifest](docs/research/results/manifest.json)
