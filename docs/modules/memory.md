# Marginal history and strength

Status: planned; update with actual symbols and tests during implementation.

## Files and ownership

memory.hpp/.cpp; marginal ring fields in workspace. Parent assigns file ownership before concurrent edits.

## Interface

Prior L(N), previous completed R history and configured windows produce mu/A/gamma/P. New m and old h produce new h after outgoing v consumes old h.

## Invariants

Initialize each history slot with L; warmup updates rings/h while applied gamma=0. Default ring index and eight-pass physical-slot recomputation must match numerics.md. No hidden gain/h clamp.

## Verification and resources

Constant and alternating histories, unequal windows, initialization/wrap/recompute, first active memory update, old/new-state ordering. Shared ring when windows match; bounded O((W_mu+W_A)N) general storage.

## Implementation record

Record actual public symbols, buffers/lifetimes, executed test names and the relevant docs/phase_results record here. Add measured performance changes only after the corresponding parity tests pass.
