# Phase 1 — Sparse graph, parameters and numerical units

Implement the foundational C++17 units under the parent agent's control. Read `docs/algorithm.md`, `docs/numerics.md`, `docs/parameters.md`, `docs/architecture.md`, `docs/testing.md` and `cpp/AGENTS.md`.

## Ownership and implementation

Give one child graph/config implementation, another independent hand-derived numerical tests, and another numerical-unit implementation only after their function boundaries are fixed. Parent owns common headers/build integration; a separate reviewer reads the combined diff.

Implement an immutable sparse graph with one check-major edge set and a variable-edge permutation; an independent sparse observable matrix supports arbitrary K. Preserve original column IDs. Validate binary entries, shapes, duplicates and sizes before narrowing. Never allocate a dense H/O for sparse input. Include degree-zero/one checks, isolated columns, zero observables and graph memory accounting.

Implement validated parameter structures reflecting every field of `configs/mero_default.json`. Use one canonical default definition exposed consistently to Python later; compare serialization to the normative snapshot. Check uint32 iteration bounds, uint64 seed bounds, window/phase arithmetic and allocation-size multiplication. Do not add hidden gain clips, epsilons, prior clipping or old model switches.

Implement separately testable check-min-sum, variable-field, clipping, hard-decision, parity/observable and correction-weight units. Keep the core independent of Python/Stim/qec. Use CTest with a small explicit test harness whose checks remain active in Release, or a documented pinned test dependency. Avoid C `assert` as the sole test mechanism because NDEBUG removes it.

## Required numerical tests

- Check messages from `(2,-3,4)` at syndrome 0 are `(-3,2,-2)`; syndrome 1 reverses signs. Verify duplicate minima, sign XOR, signed zeros and degree-one saturation.
- Use the hand-derived variable update in the fixture/test plan. Verify P affects V2C but not R, destination subtraction uses each old h, and independent clipping differs from reconstructing v from clipped R.
- Compare two-minimum C2V to an independent literal edge-exclusion oracle over deterministic random small inputs, including ties and zeros. The oracle must not call the optimized helper.
- Validate sparse GF(2) H/O products against small dense hand calculations. Test K=0, K>64, little-endian packing and padding.
- Verify prior-log-odds correction weight from original L and candidate bits. Reject invalid input types/ranges deterministically.
- Verify canonical edge order and equality of dense/CSR/CSC inputs after the declared duplicate policy.

## Gate

Run standalone Debug and Release CTest, plus AddressSanitizer/UndefinedBehaviorSanitizer on supported platforms. Include meaningful nontrivial tests; a library that compiles without tests does not pass. Update the graph/numeric/config module documents with exact signatures, dimensions and ownership. Parent audits, records results, commits and pushes, then starts Phase 2.

## Merged-main and cluster gate

Add checked dimension/index/offset/capacity/byte-product arithmetic before allocation and negative tests that reject huge requests without allocating them. Keep H/O sparse. Record actual graph array types/capacities; use uint32 IDs with checked limits and uint64 CSR offsets unless another audited layout is chosen. Do not use dense conversion to simplify a test.
