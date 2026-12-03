# Phase 2 — Histories, strength, keyed RNG and offset units

Implement MERO's stateful numerical units without integrating another algorithm family. Follow `docs/algorithm.md` and `docs/numerics.md` exactly.

## Work and delegation

Assign memory/ring implementation and offset/RNG implementation to separate children with nonoverlapping files. Have an independent test agent derive expected values and a reviewer check temporal dependencies. Parent freezes shared parameter/state interfaces before coding.

Implement marginal-history rings initialized with L, mu/A computation, positive-part variation, the selected gamma formula, two-pass warmup masking and periodic physical-slot re-summing. Expose independent configurable mean and absolute windows. With default matching windows, share storage without changing arithmetic. Implement common P and accumulated C2V history using old R/h and the specified exact-zero handling.

Implement the portable uint64 keyed generator and immutable seed/keying rules. Include known-answer vectors, uint64 wraparound, absolute pulse index, original variable identity and strict uniform comparisons. Do not use a mutable standard random distribution or batch index.

Implement offsets with configurable first pulse, period, window and phase table. The first default pulse at61 consumes passes55–60; phase2 begins781 and phase3 begins6061. Offsets replace and hold, and L is immutable. Store node-level extrema and marginal summaries; the default window=period path can use O(N) block accumulators. General window/period overrides must use the prescribed rolling window and oldest-to-newest sum.

## Required tests

- L=2 with eight R=2 gives mu=A=2 and unmasked gamma=.1; alternating ±2 gives gamma=.5. Warmup applies zero, but both histories advance.
- Ring initialization, each replacement, the eighth-pass re-sum and wraparound match an independent oracle. Test unequal/nondefault windows and a nondefault recompute interval.
- Current gamma depends only on prior completed R. The new h cannot appear in the current recipient subtraction.
- Compare reduced node-extrema history to a test-only dense edge-history oracle, including isolated variables and multiple edges.
- Assert eligibility equality is ineligible, u=pi uses the negative branch, b is replaced rather than accumulated, and ineligible nodes clear prior b.
- Exercise iterations54/55/60/61/66/67/780/781/6060/6061 and the corresponding pulse numbers. Test a cap before first bias, disabled offsets, and nondefault aligned phases.
- Replay all keyed-RNG vectors from `tests/fixtures/tiny_golden_cases.json` independently of production helper generation.

## Gate

Run CTest and sanitizers for the affected modules. Document storage counts and temporal contracts in `docs/modules/memory.md` and `docs/modules/offset.md`. Parent reviews the actual arithmetic and test independence, updates phase evidence/STATUS, commits and pushes, then proceeds to Phase 3.

## Merged-main and cluster gate

Specify exact history capacities for differing windows and default shared histories. Compare node-summary offset histories with a tiny full-edge oracle, preserving the chronological numerical order. Allocate once; history length may affect workspace, but iteration cap must not. Reject capacity overflow before construction.
