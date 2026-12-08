# BB144 selective bounded disordered-memory BP

This experiment compares six float64 min-sum decoders and the established
Relay-BP-1 baseline on one million matched shots at \(p=0.0025\). See
[bb144.json](bb144.json) for the scientific parameters, seeds and checkpoint
layout.

## Benchmark input

The circuit is the BB144 \([[144,12,12]]\) X-memory experiment with 12 rounds.
Previous Relay campaigns used the author circuit from the PriorTilt-paper
catalog. The source snapshot has neighboring \(p=0.002\) and \(p=0.003\)
artifacts. We verify both hashes and reproduce the \(p=0.003\) artifact byte
for byte by changing the probability on DEPOLARIZE1, DEPOLARIZE2, M and MX
instructions. The same substitution gives \(p=0.0025\). The gate sequence,
measurement order and observable definitions come from the author circuit.

The simulator prepares the undecomposed physical DEM separately from the
decoder matrix model. The sampler reads the entire raw DEM. Decoder columns
merge only faults with identical detector and observable signatures. Before
execution we require \(H\) to have shape \(936\times8784\), \(O\) to have shape
\(12\times8784\), and the detector map to be the identity. The check degrees
range from 16 to 35, so the inherited degree-one C2V safeguard is dormant.
Preparation and run manifests record source, DEM, matrix, sampler, binary and
configuration identities. Every correction is checked against \(H\) and \(O\)
in the evaluator. Only the syndrome and memory seed enter the decoder.

The earlier Relay, EMO and structural runs cover other physical rates. This
experiment generates a new fixed-block Stim cohort. The simulator's
sample-model hash, root seed, versioned block-seed scheme and 256-shot block
size determine the sample for each global shot ID. Physical shots and
observable truth are available offline through that cohort specification.

## Decoder

For each variable, the C++ decoder computes \(Q=\sum_a m_{a,i}\),
\(b_\mathrm{raw}=\gamma(R_\mathrm{prev}-L)\), \(R=L+Q+b\), and
\(v_{i,a}=R-m_{a,i}\). In a bounded arm, \(b=\mathrm{clip}(b_\mathrm{raw},-L,L)\).
The hard decision is \(R<0\). The decoder uses the existing sparse MERO
min-sum kernel with \(\alpha=1\) and stops at the first syndrome-valid
correction. On late arms it applies the new gamma immediately and retains the
marginal and ordinary messages across leg boundaries.

All six arms begin with 60 zero-memory iterations. Up to 901 subsequent
legs have 20 iterations each. Before each leg the native engine generates
one Uniform[-0.24, 0.66) value per variable, indexed by the common shot seed,
leg and variable. It then applies the selection mask. Fields and masks stay
fixed through the leg. An inactive variable contributes exactly zero direct
bias. The memory clock and Stim block clock are independent.

- DENSE uses every variable.
- PRONE uses the final six values of \(L+Q\). The variable qualifies when the
  mean is strictly below \(0.5L\).
- COMP counts cavity-parity residuals among the preceding leg's final six
  completed outgoing V2C states. An event has odd residual and a normalized
  gap of at most 0.2 between the two cheapest flips. The gap denominator is
  the second-smallest cost plus \(10^{-12}\).
  The next active set is the union of both candidates from all events of
  checks with at least two events. Equal costs rank by ascending variable
  column. The kernel obtains the cavity parity and both minima from the
  same V2C scan used for the next min-sum update. Empty sets run the next
  leg with zero memory.

The external Relay-BP-1 control uses the released Rust API with the prior
benchmark settings. It starts with 80 iterations and gamma 0.125, allows 300
60-iteration relay legs with the original reset semantics, and uses the
established fixed seed 0 and subsequent gamma interval [-0.24, 0.66). It
stops after the first valid solution.

## Local validation

Use the installed Python from the *qec-decoder-sim* Conda environment and
an offline catalog cache containing both result-checked author artifacts.

```bash
cd experiments/selective_disordered_memory
p="$HOME/anaconda3/envs/qec-decoder-sim/bin/python"
cache="$HOME/workspace/mero-bp/experiments/structural_memory_benchmark/reports/campaign/catalog-cache"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
"$p" build_native.py .build/native
PYTHONPATH="$PWD/.build/native" "$p" -m pytest -q tests
"$p" prepare.py .build/prepared "$cache"
"$p" smoke.py .build/prepared .build/native .build/validation --workers 3
"$p" analyze.py .build/validation/resumed .build/validation/report
```

The unit tests compare trace states with a scalar Tanner-graph oracle. The
128-shot BB144 smoke covers multiple memory legs, compares every row across
checkpoint sizes and rank/worker assignments, verifies committed files
survive a resume, and exercises analysis and the timing harness.

## PBS execution

Stage this branch in a separate directory with the structure below. The
one-off dependencies archive contains the existing pybind11 3.1.0 headers
and rsmf 0.2.1 package and their metadata. Build the archive on the workstation
with the paths rooted at `dependencies/` and a `dependencies/SHA256SUMS` file
generated from inside that directory. The pilot uses the existing
`qec-exec` Apptainer environment and builds the module in the stage. Its
runtime, results and logs live outside the Git checkout.

```text
$HOME/research/mero-bp-selective-memory-bb144/
  SOURCE_SHA
  dependencies.tar.gz
  source/
  state/
  logs/
```

Submit from the stage directory. The pilot requests one 4-CPU allocation,
16 GiB and up to 35 minutes. It prepares one model, verifies native and
analysis tests, runs the smoke and writes the admission receipt. After it
finishes successfully, use the count of idle 96-CPU nodes, capped at three,
for the production submission.

```bash
cd "$HOME/research/mero-bp-selective-memory-bb144"
submit=source/experiments/selective_disordered_memory/cluster/submit.sh
bash "$submit" pilot
/opt/pbs/bin/qstat -xf "$(cat state/submissions/pilot.jobid)"
bash "$submit" production 3
/opt/pbs/bin/qstat -u "$(id -un)"
```

Each production rank requests one 96-CPU node, 256 GiB and 24 hours in
`workq`. It uses 95 worker processes and one writing coordinator. The twelve
logical shard directories hold disjoint shot ranges and each has one writer.
A checkpoint contains up to 1,024 shots and all seven decoders. Checkpoint
publication uses an atomic rename after syncing the file. The analysis job
uses one CPU and runs after all production ranks exit successfully.

Job IDs and requested allocations are in `state/submissions` and logs are
under `logs/<jobid>`. Retry a confirmed failed rank at its original assignment.
The existing checkpoint files are validated and skipped. A failed analysis
can be resubmitted against the current rank IDs.

```bash
bash "$submit" resume-rank 0
bash "$submit" retry-analysis
```

To aggregate independently on an allocated compute node or a workstation,
run the following with the staged rsmf package accessible to Python. Add
`--no-plots` to aggregate tables without rsmf, or use `--plot-only` to
render from existing tables.

```bash
python source/experiments/selective_disordered_memory/analyze.py \
  state/production new-report-directory
```

## Analysis

Outcome codes 0, 1 and 2 represent correct convergence, wrong logical
convergence and non-convergence. The total failure rate includes codes 1
and 2. The report derives the iteration-budget curves from the first-stop
records and uses paired 3-by-3 transitions and exact McNemar tests.
Holm correction applies within the clipping, mask-selection and external
Relay comparison families. DENSE-U versus Relay-BP-1 measures the combined
initial-phase, leg schedule, reset and memory-field protocol differences.

Mechanism diagnostics are computed on deterministic subsamples of shots
that reach the memory stage. For correctly converged shots the stride is
64, and for wrong or non-converged shots it is 8. Histograms use recorded
bin bounds. Large applied bias means \(|b|/L \ge 1\). Candidate changes
measure consecutive competitive events in a history window. Resolved
checks are evaluated between completed windows. Diagnostics do not save
per-iteration production trajectories.

The independent 2,048-shot timing run rotates arm order on a single CPU.
It measures decoder-only process CPU time and records native workspace
size. Instrumented replay separately measures active-set/field construction
and the variable-update stage. Bounded-vs-unbounded update timings estimate
the clipping overhead within that stage. The six experimental arms share
the same C++ backend, compiler and settings. Relay-BP-1 timing comes from
the external Rust implementation and is reported with that distinction.
