# Serial / Layered decoding study

See the [Cycle 1 decisions](../../docs/research/cycle1_diagnosis.md),
[physics and sample preparation](../../docs/modules/study_models.md),
[horizontal min-sum kernel](../../docs/modules/study.md), and
[interventions and cost comparisons](../../docs/modules/study_tools.md).

The accepted `MeroBPDecoder` is unchanged. Import `mero_bp.study.StudyDecoder`
for this experiment. A minimal example is below.

```python
from mero_bp.study import Policy, StudyDecoder
from mero_bp.schedules import build_schedules

d = StudyDecoder(H, O, prior, memory="pulse", diagnostics=True)
tables = build_schedules(H, time_rounds)
start = d.plan(tables["timeblock"], "alternating")
other = d.plan(tables["serial"], "alternating")
policy = Policy(cap=256, switch_at=128, threshold=threshold_from_dev)
work = d.decode(syndrome, shot_id, start, policy, other)
hard, estimated = d.candidate()
selected = d.metrics()
active, winner_streak = d.diagnostics()
```

`work.first` is the initial stop, or the state at the cap. `work.sweeps` and
`work.depth` include all continuation work. `selected` describes the candidate
chosen by prior cost. The risk score is evaluated at the initial stop. The
runner pairs each online arm with its own no-hold arm to verify first-valid
sweeps, score and NC status before computing the confidence curves. The exact
BB144 ordering is implemented in `run.prepare`.

## Reproduce the campaign

Run in Linux with Python 3.12 and the dependencies in the input notes.
The local workflow used a separate build and the pinned simulator environment.
The machine running the offline replay needs only the regular wheel, NumPy
and SciPy. Set BLAS thread limits before starting Python.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
d=benchmarks/serial_layered_study
r=build/serial-runs
inputs=build/serial-inputs
mkdir -p "$r"
python "$d/models.py" "$inputs/dev" --split dev
for file in "$inputs/dev"/*.npz; do
    python "$d/run.py" "$file" "$r/dev/${file##*/}" --workers 11 --revision "$(git rev-parse HEAD)"
done
python "$d/analyze.py" "$r/dev" "$r/tables/dev" --split dev
python "$d/freeze.py" "$inputs/dev" "$r/dev" "$r/reproduced.json" --workers 7
python "$d/models.py" "$inputs/test" --split test
```

Dev used revision `9057715c9b37eed6d5221b19b0e8e74cdcd8abd7` and 15 intervention
plans. Test adds two controls that subdivide greedy layers and permute whole
time blocks. To reproduce original Dev outputs, build and run the Dev stage at
that revision and analyze with the current scripts. Compare sample/model hashes
and scientific rows, since elapsed time, invocation and environment metadata
affect file hashes. The committed `frozen.json` determines every Test variant.
The 1%, 2%, 5% values specify Dev quantiles. Ties are kept, and the achieved
Test continuation fraction can differ. Do not pool repeated shots from pilots
or timing into the evaluation.

Each allocated worker group runs its own rank for all ten points. The example
shows a single point. Run ranks 0 and 1 in distinct single-node allocations.
Adjust workers to the allocation and measured memory. One CPU belongs to the
coordinator. The three representative timings use BB144 X .004, BB72 X .004,
and GB102 X .003. The uninstrumented timing pass excludes the warmup and row
checks from the CPU clock. It uses one fixed physical core per method. Multiple
methods can run on disjoint cores concurrently.

```sh
point=bb144_X_0.004
python "$d/run.py" "$inputs/test/$point.npz" "$r/test/$point.r$rank.npz" \
    --part "$rank" --parts 2 --workers 95 --freeze "$d/frozen.json" --revision "$(git rev-parse HEAD)"
python "$d/timing.py" "$inputs/test/$point.npz" "$r/timing/$point.timing.npz" \
    --workers 48 --freeze "$d/frozen.json" --revision "$(git rev-parse HEAD)"
python "$d/analyze.py" "$r/test" "$r/tables/test" --split test
python "$d/timing_summary.py" "$r/test" "$r/timing" "$r/tables/test"
python "$d/plots.py" "$r/tables/test" "$r/figures"
```

The site launcher runs `offline.py` with the established Apptainer helper.
The pilot verifies a wheel digest before unpacking it once in the private
stage. It must match the local BB144 Dev first 32 rows across all 42 methods.
Subsequent jobs check the binary, source and policy digests before starting.
A point is only published after checking every range. Partial points, duplicate
ranks, calibration on the wrong split and incompatible near-matches are rejected.

The optional `MERO_STUDY_OPENMP=ON` CMake flag builds a separate extension for
`mero_bp.study_batch.decode_study_batch`. Each thread owns an independent
decoder. The default library does not link OpenMP. The measured campaign uses
only one level of parallelism, the outer worker processes.

## Read the results

- `metrics.csv` separates nonconvergence, syndrome-valid logical errors, their
  union with Wilson intervals, and observable mismatches irrespective of
  convergence. Both per-round transforms are one minus the corresponding
  block survival probability to the power 1/rounds.
- `pairs.csv` contains every pair in matched order with exact McNemar
  probabilities and Holm adjustment within each physical point.
  `switch.csv` tracks complementarity against an independent target schedule.
- `risk.csv` samples tied risk–coverage curves. The dynamic score increases
  with risk. The static score is the negative minimum absolute marginal.
  The fixed 1.5 gate is in `metrics.csv`. Blank ratio cells are undefined.
- `h5.csv` describes actual exposure and outcomes in the same first-MC cohort.
  `h5_pairs.csv` compares predeclared interventions within each point. The
  shared cohort is deduplicated by point and shot in `h5_cohort.csv`. The
  depth of a forward dependency chain and the number of scheduled layers are
  different quantities. Timing plots use total scheduled layers.
- `timing.csv` verifies per-shot replay against the main run. Nondominance
  is calculated on measured point estimates. Neither CPU clocks nor layer
  counts are measured FPGA latency. `audit.csv` carries source and data hashes.

## Final all-point audit

The final report includes a timing pass at every physical point. The second
timing job runs only the seven points outside the three representative
conditions. For each such point, use the same timing command above with the
appropriate input name. The worker count is an upper bound and the interpreter
reserves one CPU for coordination. The BLAS and decoder thread limits are one
even when many different methods are timed on disjoint cores.

For the recorded campaign, redirect each sample preparation command to
`$inputs/{dev,test}-manifest.jsonl`, choosing the corresponding split.
Store the production release receipt in `$r/cluster-meta/release.json`, with
the source commit in `revision`, native extension SHA-256 in `core` and
policy SHA-256 in `frozen`. Retain the original Dev files used for the freeze.
The audit checks their hashes. If repeating the campaign from scratch, retain
a new freeze that records the new Dev output hashes.

```sh
python "$d/audit_campaign.py" "$inputs" "$r"
python "$d/report_tables.py" "$r/tables/test" "$r/tables/summary_ja.md"
python "$d/plots.py" "$r/tables/dev" "$r/figures/dev"
python "$d/plots.py" "$r/tables/test" "$r/figures/test"
```

Use the same Test analysis, timing summary and plotting entry points with the
source of the report to regenerate the final tables and figures. Source changes
after the compute revision are confined to reporting, audit and tests.

- `verification.csv` cross-checks the prepared physics, distinct split
  identities, input and output hashes, policy, full shot coverage, number of
  interventions, and measured replays. The row scan itself happens on the
  compute node before publishing each independent output.
- `postselection.csv` counts flagged initial MCs, lower-cost replacements,
  logical rescues and regressions. A lower cost can describe another member
  of the same class. Saved sweeps refer to the same flagged set continued
  for 128 steps.
- `alternatives.csv` counts the union of matched successes on three fresh
  trajectories with identical history rules. These are truth-selected
  diagnostics. Only the online transitions in `switch.csv` can claim actual
  recovery from a shared state.
- `lower_or_equal_fraction` and `higher_fraction` partition MCs by the
  exact prior-odds comparison after local triple contractions. Neither
  establishes global optimality of a logical coset.

See the [report in Japanese](../../docs/research/serial_layered_final_report_ja.md)
and [all-point appendix](../../docs/research/results/summary_ja.md).
