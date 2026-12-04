# Validation evidence

The setup was checked on 2026-12-04 on a Linux x86-64 workstation with an
Intel Core i7-13700H, CPython 3.12.16 and glibc 2.35. The local MERO `main`
baseline was `245a32a6f644f0413bf266aed39af0a7f659d12c`. The two adjacent
checkouts matched the simulator pin
`ca3bab60a13f770c4afc274ccc0d0cd25d006d2f` and the catalog pin
`06f02b22915da8e59ae7ab961a602fe740096f6f`. The simulator worktree acquired
local ignore entries for `scripts/extract.sh` and `scripts/fetch_cluster.sh`
during setup. The installed package files match the reviewed revisions.
[Deployment receipt](provenance/deployment.json)

## Installation and exact inputs

- A new venv installed independently built wheels with `pip install
  --no-index --find-links <package-first-final-wheelhouse> -c <sim-constraints>
  --report <receipt> 'qec-decoder-sim[benchmark,analysis]' qec-benchmark-catalog
  mero-bp relay-bp priortilt-rs beam-search-decoder pytest <rsmf-wheel>`.
  `pip check` succeeded. The simulator's `package_doctor.sh` verified all six
  selected packages outside the source import paths. Byte comparison found
  269 installed simulator files, 206 catalog files and eight MERO Python
  files identical to their checked-out counterparts. The receipt gives
  wheel SHA-256s, module paths relative to site-packages, and binary hashes.
- `scripts/audit_paper.py --author-source <checkout> --beam-source <checkout>
  --native` verified 78 published comparator records, 273 native PriorTilt
  phase probes, 15 Relay seed/batch cases and eight BeamSearch sidecar cases.
  The audit documents the settings omitted from CSV metadata. [Paper audit](PAPER_AUDIT.md)
- The `catalog/build_snapshot.py --check` and `catalog/stage.py` commands
  in the input guide authenticated and exported all 26 exact circuits.
  Offline staging reproduced the catalog audit SHA-256
  `797d5061595ee100be9b0e00cf86518faeea60183cc5947d2eef70dd8320a1ed`.
  The strict raw DEMs had zero detector-identical observable conflicts and
  zero empty detector supports. Every prepared H/O column and float64 prior
  matched the author's conversion in source order. [Catalog audit](catalog/matrix_audit.json)
- `scripts/generate.py --check` passed all 13 YAMLs through the installed
  campaign parser. `scripts/validate.py` ran per code with `--memory-limit
  2GiB`, a shared read-only cache, both offline input routes and the same
  preparation root. Catalog and portable plans had identical scientific
  records for all 26 physical points and 104 cases. The entire BB144 p=0.003
  portable prepared folder opened after relocation to a path with spaces.
  All 26 source, physical-point, sample-set and point-store IDs were distinct
  and all 104 case IDs were distinct. Native preflight resolved four cases
  per complete detector view and reserved 30,113,660,928 bytes in its
  aggregate storage model at the million-shot cap. An earlier local
  preflight at 4 GiB hit fluctuating workstation memory availability and
  was repeated successfully at 2 GiB. A whole-roster readback against the
  relocated portable input root reproduced `resolved_points.json` byte
  for byte. [Resolved parameters, seeds and identities](provenance/resolved_points.json)
- All 28 benchmark tests passed with the staged-input, pinned simulator
  and test dataset paths supplied. The unchanged core passed 20 Python
  tests from `python -I -m pytest -q tests/python`. Standalone
  `ctest --test-dir build/release --output-on-failure` and the corresponding
  `build/asan-release` run each passed six tests.

## Continuation and independent scoring

The fixed 32-shot check covered BB144 p=0.003 and BB70 and GB102 p=0.001
in both bases. Each code committed 256 rows across eight cases, for 768
decoder rows on 192 physical shots. The tests replayed the Stim batch by
sample identity and checked every stored truth row. A nonzero syndrome
from each physical point was scored independently against each selected
native correction, for 24 checks of `H e`, `O e`, original-prior cost and
available native counters. The initial independent Relay check needed a
tuple for the native gamma interval. The adapter already supplied that
type, and the corrected check passed. Cost checks against independent
logarithm summation allow float64 summation-order rounding. Comparisons
of committed continuation rows use exact bytes for the cost as well.

For BB144 the 16-shot-per-basis prefix used a single coordinator CPU.
The same lock continued to 32 shots per basis using a two-CPU runtime.
A fresh single-CPU run to 32 used a separate dataset. Public-reader
verification checked exact coverage and bitwise equality of truth,
predictions, costs and typed metadata keyed by full case and absolute
shot identity. All 128 prefix rows and all 256 final rows matched.

To reproduce the representative results from the repository root, select
the validated interpreter and an unused work directory. The temporary
runtime files below write only into that directory. Set `inputs` to the
staged catalog and portable inputs from the main README, and `SIM` to the
pinned simulator checkout.

```bash
set -euo pipefail
paper=benchmarks/platform/priortilt_paper
work="$PWD/runs/priortilt_paper/continuation-check"
export QEC_BENCHMARK_CATALOG_CACHE="$inputs/catalog-cache"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
mkdir -p "$(dirname "$work")"
mkdir "$work"
runtime() {
  printf 'schema_version: 1\nexecution: {cpus: %s, memory_limit: 2GiB}\nstorage: {path: "%s"}\n' \
    "$1" "$work/$2" > "$work/$3.yaml"
}

lock="$work/prepared/bb144/p0p003/benchmark.lock.json"
qec-benchmark prepare "$paper/configs/bb144/p0p003.v4.yaml" --offline --output "$lock"
runtime 1 resume/bb144 serial
runtime 2 resume/bb144 resumed
runtime 1 fresh/bb144 fresh
qec-benchmark run --lock "$lock" --runtime "$work/serial.yaml" --max-shots 16
cp -a "$work/resume/bb144" "$work/prefix-bb144"
qec-benchmark run --lock "$lock" --runtime "$work/resumed.yaml" --max-shots 32
qec-benchmark run --lock "$lock" --runtime "$work/fresh.yaml" --max-shots 32

for code in bb70 gb102; do
  lock="$work/prepared/$code/p0p001/benchmark.lock.json"
  qec-benchmark prepare "$paper/configs/$code/p0p001.v4.yaml" --offline --output "$lock"
  runtime 2 "pilot/$code" "$code"
  qec-benchmark run --lock "$lock" --runtime "$work/$code.yaml" --max-shots 32
done

MERO_PAPER_VALIDATION="$work" QEC_PAPER_TEST_SIM="$SIM" QEC_PAPER_TEST_PORTABLE="$inputs/portable" \
  python -m pytest -q "$paper"
```

## PBS and resource gate

`bash -n scripts/campaign.sh`, CLI help, invalid selector tests, the single
rate dry-run and the full-list dry-run passed. The generated BB144 p=0.003
plan at the 256-shot override is summarized below. With the example site
profile, the path variables resolve to absolute shared locations.

| Plan item | BB144 p=0.003 pilot |
|---|---|
| Collection | `priortilt_paper_bb144` |
| Physical shards | X and Z, four cases each |
| Target | 512 physical shots and 2,048 decoder rows |
| Simulation allocation | `select=1:ncpus=2:mem=4gb`, walltime `02:00:00` |
| Per-code results | `$QEC_PAPER_RUN_ROOT/bb144` |
| Per-rate lock | `$QEC_PAPER_WORK_ROOT/bb144/p0p003/prepared/benchmark.lock.json` |
| Attempt plan | `$QEC_PAPER_WORK_ROOT/bb144/p0p003/jobs/attempt-1/job-plan.json` |

The full dry plan listed 13 preparation jobs, 26 simulation jobs, 104
cases and three per-code verification jobs. The mocked PBS tests covered
quoted paths, repeated attempts, active job guards, per-code runtime
override isolation and artifact/source substitutions. An emulated PBS
preparation job ran the actual upstream launcher offline, using a two-slot
mock `PBS_NODEFILE`. It preflighted both points, rendered two simulation
scripts carrying the 256-shot override and passed `ready.sha256` verification.
The rehearsal used an inert scheduler. Actual PBS allocation, filesystem
behavior and process-tree measurements are pending the first site pilot.
[PBS setup, launch and profiling commands](PBS_NOTES.md)

## Bounded 256-shot resource screen

`scripts/pilot.py --code CODE --prepared <validated-root> --output
<screen-root> --shots 256` was run locally for each code with two execution
CPUs, one native worker and a 2 GiB planning limit. Changing available memory
caused the simulator to refuse BB144 p=0.004 Z before decoding in its first
attempt. Native preflight accepted two CPUs and 1 GiB for the remaining
BB144 shards. Each was run with `qec-benchmark run --lock <same-lock>
--runtime <same-dataset-1GiB-runtime> --shard <full-point-store-id>
--max-shots 256`. The other completed point stores kept their committed data.

The public `qec-benchmark verify` command passed on all three code datasets.
The analyzer independently counted 6,656 physical shots, 26,624 decoder
rows and 156 paired comparisons on common 256-shot prefixes. BeamSearch
had 44 observable mismatches and 45 failure-union events across its pilot
rows. The count difference illustrates the two reported metrics. Neither
the pooled counts nor the point estimates support performance rankings
at this sample size. [Case counts](reports/local_256/case_counts.csv) ·
[Matched comparisons](reports/local_256/paired.csv) · [Work counters](reports/local_256/work.csv)

| Code | Verified cases | Decoder rows | Observed CPU seconds | Projected CPU hours at 1M | Projected Parquet GiB at 1M |
|---|---:|---:|---:|---:|---:|
| BB144 | 40 | 10,240 | 1,939.79 | 2,104.81 | 1.21 |
| BB70 | 32 | 8,192 | 119.66 | 129.84 | 0.84 |
| GB102 | 32 | 8,192 | 229.45 | 248.97 | 1.00 |
| Total | 104 | 26,624 | 2,288.90 | 2,483.62 | 3.05 |

Observed point wall time summed to 2,295.98 seconds. The slowest point took
647.18 seconds for 256 physical shots. The 104 Parquet files totaled
837,719 bytes. Observed peaks were 400.3 MiB for a whole point's process
tree, 246.7 MiB across its child processes, 159,624 KiB at the native worker,
497,408 bytes buffered by the writer and 112,000 bytes in reserved results.
These process-tree samples may miss short peaks. Native decoder time
includes the adapter and sidecar calls. The measurement receipt includes
counts, wall and CPU seconds, process statistics and the worker geometry
by point. [Resource receipt and projection](reports/local_256/resources.json)

The million-shot projection scales the recorded runtime and compression
separately for each point. At this workstation geometry the resulting
2,491 point wall-hours correspond to about 4,983 allocated CPU-hours with
two CPUs per job. Scaling the pilot file sizes gives 3.05 GiB of Parquet.
Native preflight plans 28.05 GiB including its per-point allowance. With
a five-minute checkpoint interval, this timing would allow about 29,900
checkpoint opportunities across the full roster before accounting for job
restarts. Segment sizes, compaction, RSS peaks and scheduler timing need
measurement in the PBS allocation. The two-hour template is for the
pilot. [Profiling procedure](PBS_NOTES.md)

The two three-panel rsmf figures were rendered, visually inspected and
recreated byte for byte from the compact figure data at the fixed TeX epoch.
The mismatch plot includes separately labeled author references. The
failure-union plot shows the local pilot counts and intervals.
[Paper LER figure](reports/local_256/paper_ler.pdf) ·
[Failure-union figure](reports/local_256/failure_union_per_cycle.pdf) ·
[Figure data](reports/local_256/figure_data.json) · [Checksums](reports/local_256/SHA256SUMS)

```bash
paper=benchmarks/platform/priortilt_paper
SOURCE_DATE_EPOCH=1796342400 FORCE_SOURCE_DATE=1 \
  python "$paper/scripts/analyze.py" --from-summary "$paper/reports/local_256/figure_data.json" \
  --output "$PWD/runs/priortilt_paper/local-256-replot" --plot --failure-plot
```
