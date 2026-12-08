# Integer Relay-BP

Standalone C++17 implementation of the IBM-style integer Relay-BP reference
and two floating-point controls. The existing `mero_bp` and `relay_bp`
packages keep their own decoder APIs. This benchmark calls the historical
Rust Relay-BP extension separately as FP-EXISTING.

- `include/`, `src/` and `CMakeLists.txt` contain the sparse core and pybind11 module.
- `tests/native/` contains exhaustive arithmetic checks and a scalar decoder oracle.
- `configs/` defines the BB144 benchmark, the two experiments and all shot budgets.
- `experiments/` prepares verified offline datasets, decodes, evaluates, and publishes reports.
- `scripts/` builds and runs on PBS, queues and resumes jobs, and checks job health.
- [Arithmetic](docs/arithmetic_specification.md), [paper mapping](docs/reference_mapping.md)
  and [hardware costs](docs/hardware_cost_model.md) define the numerical conventions.

## Build and test

Use the existing `qec-decoder-sim` Conda Python locally. Invoke the following
from `integer-relay-bp`. The compute job builds its own Release binary using
the established Apptainer environment and existing pybind11 headers.

```bash
conda activate qec-decoder-sim
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
cmake -S . -B .build/native -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$(command -v python)" \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build .build/native --parallel 4
ctest --test-dir .build/native --output-on-failure
PYTHONPATH="$PWD/.build/native" python -m pytest -q tests/workflow tests/analysis

cmake -S . -B .build/sanitized -DCMAKE_BUILD_TYPE=Debug \
  -DINTEGER_RELAY_BP_BUILD_PYTHON=OFF -DINTEGER_RELAY_BP_SANITIZERS=ON
cmake --build .build/sanitized --parallel 4
ctest --test-dir .build/sanitized --output-on-failure

python -m pip wheel --no-build-isolation --no-deps --wheel-dir .build/wheel .
```

## Numerical experiments

The five physical rates are 0.001, 0.0015, 0.002, 0.0025 and 0.003.
Every arm uses X-memory, 12 syndrome rounds, flooding, one first
solution, initial gamma 0.125, and a total limit of 18,080 iterations.

Experiment A runs FP-EXISTING, FP-IBM and FP-G8, INT4-IBM and INT4-EXACT,
the N=1–6 fixed-scale formats at S=2, and the three range-matched
formats N=3,2,1 with S=7/7.5, 3/7.5 and 1/7.5. INT4-IBM is also the
INT4 fixed-scale row. The integer arms use M=8 during both phases.

Experiment B shares INT4-IBM as its G8 reference. Reduced multiplication
uses the following subsequent-leg coefficient alphabets, ordered from
lowest to highest nominal gamma. The initial leg always uses beta=7,
M=8.

| Arm | M | Coefficients beta_int |
|---|---:|---|
| G8 | 8 | 10, 9, 8, 7, 6, 5, 4, 3 |
| G4 | 8 | 10, 8, 5, 3 |
| G2 | 8 | 9, 4 |
| G1 | 8 | 7 |
| DYADIC-G4 | 4 | 5, 4, 3, 2 |
| DYADIC-G2 | 4 | 5, 2 |
| G8-ROUND-CONTINUOUS | 8 | 10 down to 3, with probabilities induced by rounding |

The default two-family campaign has 19 unique configurations and 95
physical-rate/configuration points. To prepare a follow-up with another
precision, pass both `--memory-bits` and `--memory-scale-llr` to `plan`,
and select `--family B` or individual configuration IDs. The generated
configuration IDs retain the selected scale and can be used by the runner.

## Prepare inputs and run the local smoke

Use the previously cached author circuit artifacts. The workflow checks the
p=.002 and p=.003 circuit hashes and reproduces the p=.003 circuit through
the same noise-only substitution used by the historical BB144 study. It
also requires the historical p=.0025 raw DEM, matrix and cohort hashes.
Prepared data contains the author final MX measurement convention,
original detector order, 12 logical observables, compact matrix data,
and the full physical DEM. The physical Stim RNG regenerates each
256-shot block from its immutable seed. On PBS, one preparation job
writes a shared read-only bit-packed cohort per physical rate and verifies
a seed witness against the workstation. All decoder jobs memory-map that
same cohort. The range archive occupies 119 logical bytes per shot.
Local iteration on the runner can replay blocks directly.

```bash
export PYTHONPATH="$PWD/.build/native"
workflow=experiments/workflow.py
cache="$HOME/workspace/mero-bp/experiments/structural_memory_benchmark/reports/campaign/catalog-cache"
python "$workflow" prepare --root .build/smoke --datasets .build/datasets \
  --stage pilot --catalog-cache "$cache"
python "$workflow" plan --stage smoke | tail -n +2 |
  while IFS=$'\t' read -r p config start stop total; do
    python "$workflow" run --root .build/smoke --datasets .build/datasets \
      --stage smoke --workers 5 --p "$p" --config "$config"
  done
python experiments/analyze.py --root .build/smoke --output .build/smoke/tables
python experiments/plot.py --input .build/smoke/tables --output .build/smoke/figures
```

Per-shot rows carry global shot IDs, first-solution iterations, convergence
leg, residual-check count, outcome and converged observable XOR. The point
manifest carries the physical error rate, decoder identity, source SHA,
package/binary fingerprints, and sampling provenance. The evaluator verifies
original H and O parities independently. Outcome codes 0, 1 and 2 denote
correct convergence, wrong convergence and nonconvergence. The primary
failure rate counts 1 and 2 per block shot. Logical errors among converged
shots, per-observable errors, and unconditional wrong convergence are
reported individually.

## Prepare, submit, monitor and resume on PBS

Use a new stage outside the research checkout. Place its clean GitHub
checkout at `source/`, exact Git SHA in `SOURCE_SHA`, and the verified
offline inputs in `state/datasets/`. Only dataset and configuration
preparation happens locally; compute jobs use the existing container
through `qec-exec`. Run the following from the stage root. A completed
smoke unlocks the pilot. Primary jobs reuse complete pilot checkpoints after checking the full point
identity. Extended-statistics ranges start beyond their completed prefix.

```bash
pkg=source/integer-relay-bp
workflow="$pkg/experiments/workflow.py"
scheduler="$pkg/scripts/scheduler.py"
mkdir -p state/plans
python3 "$workflow" plan --stage smoke >state/plans/smoke.tsv
python3 "$workflow" plan --stage pilot >state/plans/pilot.tsv
python3 "$scheduler" submit smoke
python3 "$scheduler" submit pilot --concurrency 2
python3 "$scheduler" monitor --stop-on-error

# After the pilot report passes, size and queue primary ranges.
python3 "$scheduler" plan-primary
python3 "$scheduler" submit primary --concurrency 2
```

The full primary plan includes both experiments and computes their shared
reference once. For separate submissions, use separate versioned stages
with pilot plans produced by `plan --stage pilot --family A` or
`--family B`. Pilot and primary jobs use one 96-core PBS node apiece.
At most two job chains are eligible to run concurrently. Setup, two
successful dependency chains and aggregation share the same campaign
budget. `state/submissions/` contains the exact requested allocation,
job name, ID, configuration plan and dependencies. Job logs live at
`logs/<PBS_JOBID>/job.log`. Cancellation is scoped to IDs recorded in
the stage whose scheduler owner and job name also match.

For a failed phase, inspect its logs and retained checkpoints. Re-submit
with the same phase, plan and lane options plus `--resume` after verifying
the recorded failure is resolved. Finished ranges are skipped. Individual
chunk files publish atomically, and disjoint job ranges use leases on
the same point rather than competing writers.

The default primary count is 1,000,000 shots per point. Extended counts
are selected per physical rate and arm and require a completed prefix.
Plan 10M before 100M. The scheduler validates the interval coverage and
the analysis combines disjoint prefixes via `--additional-root`. Large
extended intervals can be split at 4,096-shot boundaries relative to
their starting shot, using measured runtime and the site's wall clock.

```bash
python3 "$workflow" plan --stage extended --p 0.001 --config INT4-IBM \
  --total 10000000 --max-range-shots 262144 >state/plans/extended.tsv
# Set the 4096-aligned range size using observed throughput and the node walltime.
python3 "$scheduler" submit extended --plan state/plans/extended.tsv --concurrency 2
```

For reporting from completed data on a compute node or locally with the
same Python dependencies, use

```bash
python "$pkg/experiments/analyze.py" --root state/primary --output report/tables
python "$workflow" probes --root state/primary --datasets state/datasets \
  --cohorts report/tables/diagnostic_cohorts.csv --output report/trapping
python "$pkg/experiments/analyze.py" --root state/primary --output report/tables
python "$pkg/experiments/plot.py" --input report/tables --output report/figures
```

The report includes finite budgets, exact binomial bounds, paired tests
and intervals, Holm-adjusted p-values, adjacent-point slopes, occupancy,
memory-mode and hardware reports, and single-thread CPU timing. As
numerical figures are produced, their interpretation stays subject to
review. Five finite physical rates and an iteration cutoff cannot establish
an asymptotic error floor.
