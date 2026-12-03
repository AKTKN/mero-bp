# Sparse graph, prior and configuration

Status: planned; update with actual symbols and tests during implementation.

## Files and ownership

cpp/include/mero/graph.hpp; cpp/src/graph.cpp; parameters.hpp/.cpp. Parent assigns file ownership before concurrent edits.

## Interface

H(M,N), O(K,N), prior(N). Owned immutable sparse check-major edges and variable permutation; original column IDs retained. Configuration matches configs/mero_default.json.

## Invariants

Validate binary values before narrowing, reject sparse duplicates, check dimensions and allocation products. Empty rows/columns and arbitrary observable counts are explicit. Positive finite prior LLR domain and explicit prior units.

## Verification and resources

Dense/CSR/CSC equivalence, canonical order, degree-zero/one, invalid inputs, K=0/K>64 and independent sparse GF(2) products. Memory O(E+nnz(O)+M+N+K).

## Implementation record

Record actual public symbols, buffers/lifetimes, executed test names and the relevant docs/phase_results record here. Add measured performance changes only after the corresponding parity tests pass.
