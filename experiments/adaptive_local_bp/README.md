# BB144 adaptive local layered and serial BP

Compare 13 min-sum configurations on the one million matched shots from
[the selective-memory experiment](../selective_disordered_memory/README.md)
and reuse its original Relay-BP-1 results. The verified production manifest
and model in [bb144.json](bb144.json) identify BB144 X memory, 12 rounds, and
\(p=0.0025\). Each run verifies the original raw DEM, the \(936\times8784\)
detector matrix, the 12-row logical-observable matrix and the exact Stim
sample-set identity. Production retains a compact Relay-BP-1 view with one
iteration count and outcome per shot. It does not copy or regenerate the
historical decoder checkpoints.

## Algorithms

All configurations use flooding for sweeps 1–60. F continues with flooding.
GL and GS switch to global layered and serial updating at sweep 61. LL and LS
use local layered and serial updating from sweep 61. LL-LS switches from
local layered to local serial at sweep 121. Continuation stages are 20
sweeps, and each run stops at its first complete syndrome-consistent sweep
or after 600 sweeps.

The decoder uses the existing float64 min-sum check kernel with
\(\alpha=1\). Cavities are \(v_{i,a}=R_i-m_{a,i}\), where
\(R_i=L_i+Q_i+b_i\) and \(Q_i=\sum_a m_{a,i}\).
A flooding group computes all its check outputs from a single pre-group
state. A check commits every newly computed edge together, updating
\(Q\) and \(R\) by the change in that edge's C2V value. Disjoint checks in a
layer can commit in sequence with the same mathematical update. The
decoder checks syndrome parity once after the entire sweep. The inherited
degree-one check safeguard is dormant on this BB144 graph, whose check
degrees range from 16 to 35.

The rolling mean covers the six latest completed values of \(L+Q\).
Any variable with a mean strictly below \(0.5L\) enters the cumulative set
for the rest of the shot. At each stage boundary, the local modes restrict
the fixed graph coloring to checks directly adjacent to the cumulative
set. Within each local sweep, inactive checks update as a flooding group
before active checks update in layered or serial order. The chosen sets stay
fixed during a stage. The layer order and the serial check order each have
their own shot-keyed stream and are reshuffled every sweep.

MS uses \(b=0\). PDM draws one field of \([0,0.66)\) strengths per shot. At
the beginning of each sweep it sets
\(b_i=\gamma_i(R_i^\mathrm{prev}-L_i)\) and computes
\(R_i=L_i+Q_i+b_i\) before gathering the current cavities. The bias stays
fixed during all check updates in that sweep. PDM-INIT uses this same rule
through sweep 60, and sets the strengths and direct bias to zero in sweep
61 while retaining C2V and \(Q\). This benchmark follows the start-of-sweep
bias convention in the specification. The previous selective DMem kernel
formed checks using the previous outgoing messages and added its bias in
the following variable update.

The native grouped entry point executes one MS prefix and one PDM prefix
per shot. It clones the C2V state, \(Q,R,b\), the memory field, rolling history,
cumulative variables and sweep clock for the relevant continuations.
Workers discard these states after the shot. Parity and logical evaluation
use the original matrices after each decoder returns.

## Validation and workstation reproduction

Use the qec-decoder-sim Conda environment and the previous exact model,
manifest and first result checkpoint downloaded into the local reference
tree. The same reference tree on the cluster already contains every shot.

```bash
cd experiments/adaptive_local_bp
p="$HOME/anaconda3/envs/qec-decoder-sim/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
"$p" build_native.py .build/native
PYTHONPATH="$PWD/.build/native" "$p" -m pytest -q tests
"$p" smoke.py .build/reference .build/native .build/validation --workers 3
"$p" analysis.py .build/validation/resumed .build/validation/report
```

Native tiny-graph tests use an independent scalar oracle for flooding and
ordered groups. The disk-backed BB144 smoke checks exact replay across
checkpoint sizes and worker/rank assignments, resume preservation,
shared-prefix equality against standalone decoding, the 121-sweep hybrid
switch, and reproduction of Relay-BP-1 on selected held-out rows.

## PBS

The experiment uses the site's existing qec-exec Apptainer environment.
Clone the branch in the stage's `source/` directory and record its verified
SHA in `SOURCE_SHA`. The pilot reads the previous study's model and dependency
archive, builds the isolated native module once on the compute node, runs
unit and smoke validation, and extracts the historical Relay-BP-1
reference within the allocation. The pilot requests 4 CPUs, 16 GiB and a
35-minute limit.

```bash
cd "$HOME/research/mero-bp-adaptive-local-bp-bb144"
submit=source/experiments/adaptive_local_bp/cluster/submit.sh
bash "$submit" pilot
/opt/pbs/bin/qstat -xf "$(cat state/submissions/pilot.jobid)"
/opt/pbs/bin/pbsnodes -aS
bash "$submit" production 3
/opt/pbs/bin/qstat -u "$(id -un)"
```

Use the number of available 96-CPU nodes up to three for the production
command. One rank requests 96 CPU slots, 256 GiB and up to 24 hours in
`workq`. Each rank has 95 decode workers, one coordinator and disjoint
512-shot checkpoint ownership. Each chunk contains all 13 new outcomes.
The one-CPU analysis job starts after all production ranks succeed. It
runs the independent 2,048-shot timing pass and writes tables and PDFs
under `logs/<jobid>/report/`.

```bash
bash "$submit" resume-rank 0
bash "$submit" retry-analysis
```

The resume commands require a confirmed failed PBS job and preserve valid
existing checkpoints. Manual aggregation can use
`python analysis.py RUN REPORT` with rsmf installed, or add
`--no-plots` to produce only tables. `--plot-only` renders from written tables.

## Measurements

A complete sweep visits each check once. Cumulative scheduling depth counts
one unit per flooding group, layer or serial check. It represents ideal
dependency depth. Standalone CPU timing rotates arm order on a single
thread and excludes physical sampling, parity classification and report
writing. A separate instrumented replay estimates the time spent
constructing active sets and shuffling orders.

The report includes full and conditioned failure curves, matched-budget
comparisons with historical Relay-BP-1, paired outcome transitions, exact
McNemar tests with Holm correction, active-region growth by outcome, and
depth and timing summaries. A non-converged shot counts as a failure, and
its convergence time is treated as infinite at all finite budgets.
The hypothetical fallback fraction is the non-convergence rate.
Local-region diagnostics use every 32nd correct shot and every fourth
failed shot that reaches the continuation phase.
