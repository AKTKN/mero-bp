# Smoke analysis and figures

Status: planned; update with actual symbols and tests during implementation.

## Files and ownership

python/mero_bp/benchmark/run.py and analysis.py with thin scripts/run_smoke.py and scripts/analyze_smoke.py entry points planned in Phases5/7. Parent assigns file ownership before concurrent edits.

## Interface

Native ExperimentSpec/run/open_run; lazy committed batches; compact aggregate CSV/JSON; rsmf vector PDF and rasterized PNG.

## Invariants

Reuse native sampler/runtime/storage. Separate endpoint mismatch from MERO convergence. Preserve surface parity and BB block-survival per-round transforms with exact binomial intervals and zero-event limits.

## Verification and resources

Counts/range completeness, synthetic metric/CI tests, upstream convention cross-check, native data hashes and actual visual inspection. Stream batches; retain no full marginal/message trajectories.

## Implementation record

Record actual public symbols, buffers/lifetimes, executed test names and the relevant docs/phase_results record here. Add measured performance changes only after the corresponding parity tests pass.

Cluster analysis retains batch-local arrays and fixed counts/histograms, reads the MERO convergence namespace and rejects duplicate replica coverage. Do not copy all-shot truth/seen arrays from older examples. See modules/cluster.md and cluster_execution.md.
