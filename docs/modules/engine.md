# Workspace, iteration order and stopping

Status: planned; update with actual symbols and tests during implementation.

## Files and ownership

workspace.hpp/.cpp; decoder.hpp/.cpp. Parent assigns file ownership before concurrent edits.

## Interface

Immutable graph/config plus one syndrome and uint64 ID; final observable vector, original-prior cost, iterations, convergence and optional final R.

## Invariants

Flooding boundary before node updates. Independent per-shot reset including zero-syndrome fast exit. Stop first valid parity; on cap return last candidate. No truth, restart, postprocessing or best-so-far fallback.

## Verification and resources

Six tiny complete decodes, all five archived goldens, bounded intermediate probes, cap/phase/reset cases and reuse after error. One reusable workspace, no production trajectory or inner threads.

## Implementation record

Record actual public symbols, buffers/lifetimes, executed test names and the relevant docs/phase_results record here. Add measured performance changes only after the corresponding parity tests pass.
