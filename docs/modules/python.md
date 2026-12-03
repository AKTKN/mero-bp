# Bindings and public Python API

Status: planned; update with actual symbols and tests during implementation.

## Files and ownership

cpp/src/bindings.cpp; python/mero_bp/decoder.py; parameters/result modules. Parent assigns file ownership before concurrent edits.

## Interface

Constructor H/O/prior/parameters/get_detail; decode and decode_batch with explicit packed flags and optional IDs. Result shapes/dtypes are in python_api.md.

## Invariants

Retain input/output ownership while GIL is released. Return owning arrays. Nonblocking instance busy guard with RAII cleanup. Default syndrome-content hash is stable; explicit IDs override it.

## Verification and resources

Single/batch/chunk/process equality, empty/noncontiguous/invalid input, copy lifetimes, GIL and guard, config serialization, wheel install. Output marginal memory is O(S*N) only when requested.

## Implementation record

Record actual public symbols, buffers/lifetimes, executed test names and the relevant docs/phase_results record here. Add measured performance changes only after the corresponding parity tests pass.
