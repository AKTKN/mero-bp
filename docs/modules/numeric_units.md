# Check and variable calculations

`check_update_row` maps the previous check-local V2C values and a syndrome bit to current C2V messages in check-major order. `check_update` applies it to each CSR check. The kernel preserves tied minima and signed zeros, handles empty checks, and applies the configured saturation to degree-one constraints.

`update_variable` accepts a variable's ordered edge IDs, current C2V, previous marginal, old edge histories, prior, strength and offset. It writes the new marginal, V2C and C2V history plus positive and negative extrema across that marginal and outgoing edges. The caller supplies prefix scratch with at least the variable's degree. Q starts at positive zero. The marginal excludes common memory. V2C uses ordered prefix/reverse suffix sums and subtracts old destination history before the corresponding history entry is updated. Both outputs apply independent clipping.

`hard_decisions` sets a bit for each nonpositive marginal. `multiply_gf2` handles H or O in sparse row order, `syndrome_matches` tests H against the requested syndrome, and `pack_bits` uses zero-padded little-endian bytes. `correction_weight` sums immutable prior LLRs in original variable order.

`Parameters::validate` checks the canonical C++ defaults and overrides under the schema in [parameters.md](../parameters.md). Checked allocation arithmetic lives in `capacity.hpp`. `prior_log_odds` validates probabilities before evaluating the specified logarithm and validates supplied LLRs directly.

Standalone Phase 1 tests cover both syndrome signs, ties, signed zeros, an independent exclusion oracle, hand-derived marginal and edge values, old history, GF(2) products, ordered correction cost, and invalid topology and parameters. [Evidence](../phase_results/phase_01.md)
