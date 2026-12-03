# Check and variable calculations

Status: planned; update with actual symbols and tests during implementation.

## Files and ownership

check_update.hpp/.cpp; variable_update.hpp/.cpp; hard_decision.hpp/.cpp. Parent assigns file ownership before concurrent edits.

## Interface

Frozen old V2C(E) and syndrome(M) produce current C2V(E). Node fields and old h produce independent R and outgoing v. Final hard bits produce H/O parity and original-prior weight.

## Invariants

Two minima with multiplicity and signbit; prefix/suffix order; R excludes common P; v includes P and old-h subtraction; independent clipping. Signed-zero carry/subtraction rules are normative.

## Verification and resources

Literal independent edge-exclusion oracle, hand-derived fields, raw-versus-clipped example, repeated minima, signed zero, packing and weight cases. Reusable prefix scratch O(max variable degree).

## Implementation record

Record actual public symbols, buffers/lifetimes, executed test names and the relevant docs/phase_results record here. Add measured performance changes only after the corresponding parity tests pass.
