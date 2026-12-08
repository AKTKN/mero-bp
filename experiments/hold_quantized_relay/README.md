# BB144 sample-and-hold memory and integer Relay-BP

The experiments share the original BB144 X-memory DEM, detector and
observable matrices, and exact one-million-shot cohort at \(p=0.0025\)
from [the selective-memory campaign](../selective_disordered_memory/README.md).
The [configuration](bb144.json) pins the source and sample identities.
The 12-round detector matrix has 936 rows and 8,784 fault columns.
The experiment replays the original fixed-size Stim blocks and reuses the
stored Relay-BP-1 outcomes and stopping sweeps. The latter took 999,829
correct convergences, 149 wrong convergences and 22 non-convergences at
the full 18,080-sweep budget.

The original Relay-BP-1 settings match the specification. The first leg
uses 80 sweeps and gamma 0.125. Up to 300 subsequent legs each use 60
sweeps and variable-wise Uniform[-0.24, 0.66) memory. Every shot starts
the original deterministic StdRng stream at seed 0. All arms receive
the same underlying continuous gamma samples at each leg. The previous
marginal is inherited at leg boundaries and ordinary messages reset.
The float implementation preserves the original LLR conversion, the
effective-prior arithmetic, prefix/reverse-suffix ordering, and the
zero-marginal decision \(R\le0\). It returns the initial-leg candidate
if the final budget is exhausted, matching the established Relay
first-solution implementation.

## A. Sample-and-hold

A compares refresh every 3, 6 or 20 sweeps, or once per leg. Each sweep
first calculates C2V from the previous outgoing messages. At one-based
leg sweeps \(j\) satisfying \((j-1)\bmod K=0\), with \(K\) the configured
interval, the new effective prior is \(L(1-\gamma)+R_\mathrm{prev}\gamma\).
It remains fixed between refreshes, including the first-leg schedule.
The prior contribution enters both the new marginal and the outgoing
messages in the original float operation order. The original K=1
algorithm is used only for compatibility checks and timing.
The diagnostic subset records the time course of bias and marginal
statistics on matched difficult shots.

## B. Quantized Relay-BP

B compares magnitude bits \(3,4,5,6\) at nominal full scales
\(A_0=16\) and \(2A_0=32\) with six gamma fractional bits. It adds the
4- and 5-bit \(A_0\) variants with three gamma fractional bits, and
one float control GAMMA-Q6. Quantization uses \(\Delta=A/2^B\).
Finite prior LLRs range from 4.672738 to 6.618739. The maximum variable
degree is 6.

The integer graph uses signed, symmetric edge saturation at
\(\pm(2^B-1)\). Prior LLRs convert before decoding, and the decoder
rounds to nearest with ties away from zero for quantization and signed
fixed-point products. The integer min-sum check uses first/second
minima and parity. Wide intermediate sums and products retain
\(R_\mathrm{int}=L_\mathrm{int}+Q_\mathrm{int}+
\operatorname{roundshift}(g_\mathrm{int}(R_\mathrm{old}-L_\mathrm{int}))\)
without marginal clipping. Saturation is applied to each outgoing
extrinsic edge after subtracting that edge's C2V contribution.
The run manifest records actual representation widths, nominal required
widths, scales, and conservative marginal bounds per configuration.
The optimized integer accuracy path can skip whole repeated cycles
during a relay leg when the full outgoing messages and wide marginal
match a previously visited state. It stops on the same literal sweep
and accounts for both executed and logically elapsed sweeps. Standalone
timing and mechanism probes execute the literal iterations. CPU timings,
work counts and theoretical storage requirements are reported independently.

Both families evaluate literal first-solution outcomes from the original
detector and logical matrices. In either family a non-converged shot
counts as a decoding failure. The paired tests use the same baseline
shot ID and exact McNemar with Holm adjustment within family and metric.

## WSL validation

Use the installed qec-decoder-sim environment and a copy of the exact
reference model, production manifest and first prior checkpoint.
The previous local adaptive BP validation already contains this
bounded reference at `experiments/adaptive_local_bp/.build/reference`.

```bash
cd experiments/hold_quantized_relay
p="$HOME/anaconda3/envs/qec-decoder-sim/bin/python"
reference=../adaptive_local_bp/.build/reference
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
"$p" build_native.py .build/native A
"$p" build_native.py .build/native B
PYTHONPATH="$PWD/.build/native" "$p" -m pytest -q tests
"$p" smoke.py "$reference" .build/native .build/smoke --workers 3
"$p" analysis.py .build/smoke/resumed/A .build/smoke/report/A
"$p" analysis.py .build/smoke/resumed/B .build/smoke/report/B
```

The smoke checks each new arm on the exact BB144 input, compares
stored results across worker/rank and checkpoint changes, checks reuse
of old committed chunks and checks K=1 against the original Rust API
and historical results. Its small trace subset is separate from the
production data.

## PBS

Use the existing site Apptainer and stage a dedicated checkout with its
verified commit in `SOURCE_SHA`. The pilot builds both native modules,
validates both studies and generates their compact baseline reference
from the historical checkpoints. The two family runs hard-link that
single compact reference and store their own immutable checkpoints.

```bash
cd "$HOME/research/mero-bp-hold-quantized-relay-bb144"
submit=source/experiments/hold_quantized_relay/cluster/submit.sh
bash "$submit" pilot
/opt/pbs/bin/qstat -xf "$(cat state/submissions/pilot.jobid)"
/opt/pbs/bin/pbsnodes -aS
bash "$submit" production A 3
/opt/pbs/bin/qstat -u "$(id -un)"
# Queue B after A releases its last allocation.
bash "$submit" production B 3 "$(cat state/submissions/A-analysis.jobid)"
```

The pilot reserves 4 CPUs and 16 GiB for up to 50 minutes. Each
production node reserves 96 CPUs and 256 GiB in `workq` for up to
24 hours. One coordinator and 95 workers process that rank's disjoint
parts of the common cohort. The 512-shot checkpoints are published
atomically. Each family's one-CPU dependent analysis job takes the
same evenly spaced 256-shot subset for standalone timing. The 99.9th
percentile interpolates the upper order statistics of that subset. Each
family outputs its independent report under `logs/<analysis-job>/report/`.

```bash
bash "$submit" resume-rank B 0
bash "$submit" retry-analysis B
python source/experiments/hold_quantized_relay/analysis.py state/production/B new-report
```

The resume commands require confirmed failed jobs and continue from
validated committed checkpoints. The report includes finite-budget
failure curves, paired outcomes, convergence tails, CPU timings and
mechanism diagnostics. Sampled mechanism diagnostics use distinct
deterministic strides for correct, wrong and non-converged outcomes.
A separate fixed set of selected historical difficult shots is used
to generate short trajectory probes without saving production states.

The non-convergence supplement replays up to eight matched, already
committed non-converged shots per arm beyond the stride-based sample.
It uses the original binary hashes and verifies the stored stopping
sweep and evaluator outcome. Its PBS job produces separate refreshed
reports and verifies that the accuracy, paired, timing, and work tables
are byte-for-byte equal to the first reports.
