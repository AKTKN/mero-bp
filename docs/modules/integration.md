# Native simulator adapter

Status: planned; update with actual symbols and tests during implementation.

## Files and ownership

python/mero_bp/integrations/qec_decoder_sim.py. Parent assigns file ownership before concurrent edits.

## Interface

PreparedView plus parameter mapping produces native descriptor and bool[B,M] -> DecoderBatch. All exact symbols are pinned in integration_contract.md.

## Invariants

Set raw-only requirements; use native dem_matrices; preserve raw columns; no second detector projection. Map prior cost and namespaced iteration/convergence metadata. Core import remains independent of optional simulator.

## Verification and resources

Actual native loader/schema checks, standalone equivalence, content-ID batch invariance, selected surface/BB72 raw models, original-prior cost/model identity and tiny serial/process/resume runs.

## Implementation record

Record actual public symbols, buffers/lifetimes, executed test names and the relevant docs/phase_results record here. Add measured performance changes only after the corresponding parity tests pass.
