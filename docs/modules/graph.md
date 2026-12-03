# Sparse graph, prior and configuration

## Files and ownership

`cpp/include/mero/graph.hpp` declares the topology types and `cpp/src/graph.cpp` builds the owned graph. Prior conversion and scientific configuration are defined separately in the parameter module.

## Interface

`Graph(CsrMatrixView checks, CsrMatrixView observables, optional<size_t> max_bytes)` takes H(M,N) and O(K,N) as borrowed canonical CSR with implicit binary ones. A view contains the shape, nonzero count and pointers to `rows + 1` uint64 offsets and `nonzeros` uint32 column IDs. The binding validates dense/CSR/CSC entry values and raw sparse coordinates before supplying canonical views.

The graph owns six contiguous vectors accessible via const references. `check_offsets()` and `edge_variables()` traverse H in ascending check and original variable order. `variable_offsets()` and `variable_edges()` index the same check-major edges from each original variable in ascending check order. `observable_offsets()` and `observable_variables()` traverse O independently. `max_variable_degree()` gives the size of the reusable prefix scratch for the variable update.

## Invariants

The C++ constructor validates matching column counts, representable dimensions and buffer sizes, CSR offset bounds and monotonicity, column bounds and strictly increasing column IDs within each row before copying the topology. Empty checks, isolated variables, empty observable rows and K=0 use the same CSR representation. Observable parity supports K>64. Only the H nonzero count is restricted to uint32 for edge IDs. Observable offsets retain uint64 representation and their capacity is checked separately.

## Verification and resources

`Graph::planned_bytes()` checks requested capacities without reading the borrowed CSR buffers. Construction checks the byte limit against the plan and actual vector capacities. `memory_breakdown()` reports capacities by vector and `memory_bytes()` sums them. With exact vector reservations the payload is `8*E + 8*(M+N+K+3) + 4*nnz(O)` bytes. The variable permutation is built using the owned offsets as temporary insertion cursors and restoring them after the check-major traversal.

## Implementation record

The Phase 1 gate covers canonical traversal, sparse GF(2) products and invalid or oversized topology. Dense/CSR/CSC equivalence belongs to the Python gate. See the corresponding phase records for executed checks.
