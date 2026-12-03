# MERO-BP conformance fixtures

These are **data-only** fixtures for the fixed MERO-BP default algorithm. They contain neither prior experimental decoder implementations nor full-shot trajectories.

## Tiny cases

`tiny_golden_cases.json` contains hand-derived C2V, marginal-history/gain, V2C/common-memory, recipient-history, pulse-boundary, keyed-RNG, and complete small-graph cases. `prior_llr` specifies exact core-test inputs. The companion `prior` probabilities exercise the public probability-input boundary; floating-point log conversion and resulting marginal comparisons should use a declared tight tolerance where needed. Expected decisions, iteration counts, convergence flags, and observable bits are exact.

`tiny_fixture_validation.json` records replay of the six complete tiny cases against the supplied portable reference implementation. Signed-zero cases must assert `signbit` or bits, not merely numerical equality. The artificial prefix/suffix case deliberately exceeds ordinary message scales to distinguish two summation algorithms.

## Historical regression graph

`bb144_graph.npz` contains:

- scalar dimensions `num_checks`, `num_variables`, `num_observables`;
- `check_indptr`, `check_indices`: uint8-one-valued CSR for the binary H matrix;
- `observable_indptr`, `observable_indices`: uint8-one-valued CSR for the binary O matrix;
- `prior`: probability vector;
- `prior_llr`: authoritative binary64 LLR vector from the supplied archived graph.

The matrix shapes are `(936, 8784)` and `(12, 8784)`; H has 30,672 nonzero entries. Matrix rows and columns retain their original IDs.

`bb144_shots.npz` contains five shots. All packed bit arrays use little-endian bit order within bytes. Only the first M, K, or N bits are meaningful, respectively; padding bits are zero.

- `shot_ids`: explicit uint64 keys, required for this regression;
- `syndromes_packed`: `(5, ceil(M/8))` input syndromes;
- `expected_predictions_packed`: `(5, ceil(K/8))` final predicted observables;
- `expected_corrections_packed`: `(5, ceil(N/8))` final hard decisions;
- `expected_iterations`, `expected_converged`, `expected_residual_weight`;
- `expected_final_marginals`: `(5, N)` final binary64 marginals;
- `truth_observables_packed`: evaluation-only truth, never input to decode;
- scalar `max_iterations=18060`, `seed=2026120101`.

The five cases cover early convergence (7), second-phase convergence (860), third-phase convergence (6140), wrong but syndrome-valid convergence (34), and reaching the cap (18060, residual weight 8). The last case's observable prediction happens to equal its truth; this does not make the candidate syndrome-valid. The decoder must report false convergence for it. Evaluation must preserve the distinction between observable mismatch and nonconvergence.

Expected endpoints were taken from the supplied archived results. Correction bitstrings and marginals were reproduced from that algorithm. Both a newly compiled portable scalar reference and the frozen original AVX512 reference matched all five endpoints, all correction bits, and all final marginal bit patterns. The provenance file records exact source hashes, compile options, and validation results.

Use the 7-iteration case in the fast test tier. Run all five in a regression tier before optimizing, committing a completed decoder phase, or changing compiler flags. Test batch execution in original and shuffled order and with different chunk boundaries using explicit shot IDs. Reuse a workspace after the cap-reaching case, then decode an early/zero-syndrome case to detect incomplete state reset. Public API tests must not access `truth_observables_packed` during decoding.

These selected cases are conformance inputs, not a measurement of MERO-BP's logical error rate. Surface-code and BB72 smoke experiments should use separately generated samples through qec-decoder-sim.
