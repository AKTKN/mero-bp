# Offset statistics, schedule and keyed RNG

Status: planned; update with actual symbols and tests during implementation.

## Files and ownership

prior_offset.hpp/.cpp; rng.hpp. Parent assigns file ownership before concurrent edits.

## Interface

Completed clipped R/v summaries, immutable L, original variable ID, shot ID, global seed and absolute pulse index produce held offset b(N).

## Invariants

Default first pulse61 reads55-60; six-pass hold; phases at781/6061; strict comparisons; replace not accumulate. General windows are explicitly summed oldest first at pulse. Integer wraparound is uint64.

## Verification and resources

RNG known-answer vectors, window/phase boundaries, strict-equality tests, offset replacement/clearing and node-summary versus full-edge oracle. Default O(N) accumulators; general O(W_b*N) rings; no edge-by-time state.

## Implementation record

Record actual public symbols, buffers/lifetimes, executed test names and the relevant docs/phase_results record here. Add measured performance changes only after the corresponding parity tests pass.
