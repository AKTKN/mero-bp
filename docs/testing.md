# Test design and staged completion gates

The selected MERO-BP algorithm and archived selected-model outputs define numerical conformance. A Python or C++ oracle that merely calls the production helpers is not an independent reference. Use hand-derived small examples, a straightforward test-only implementation, and compact archived golden fixtures for complementary checks.

## Unit tests by numerical module

1. **Graph input.** Test dense and sparse equivalent inputs, a rectangular H, multiple observables, isolated variables, empty batches, zero observables, duplicate coordinates, invalid binary values, invalid shapes and index overflow. Compare check and variable traversal to the explicitly specified edge order. Store no mutable aliases to caller-owned matrices unless that ownership contract is intentional and tested.
2. **Check update.** For incoming messages `(2,-3,5)` and syndrome bit 0, the outgoing messages are `(-3,2,-2)`; syndrome bit 1 reverses these signs. Test repeated minimum magnitudes, one zero, two zeros, +0.0 versus -0.0, all-positive inputs and all-negative inputs. Define degree-one and empty-check handling from the normative decoder contract. Test a two-minimum optimized implementation against the independent exclusion loop, including ties and signed zero.
3. **Memory statistics.** With prior LLR L=2 and eight prior marginals all equal to 2, mu=A=2 and the unmasked default strength is 0.1. With alternating `(+2,-2)` repeated four times, mu=0, A=2, V=2 and the strength is 0.5. The first two iterations force the applied strength to zero. Test the first active iteration, initialized missing history, ring replacement, window changes and the prescribed periodic sum recomputation.
4. **Variable update.** Set L=2, offset b=0.25, incoming C2V `(1,-0.5,0.75)`, old marginal 3, gamma=0.4, lambda=0.5 and old C2V history `(0.2,-0.4,0.6)`. Then Q=1.25, P=0.4, current marginal R=3.5, and the raw outgoing V2C messages are `(2.86,4.48,3.03)`. The new C2V histories are `(1.08,-0.66,0.99)`. These calculations verify that P changes V2C without entering R, that each destination uses its own old history, and that h is not updated too early. Use a configurable clip of 3 in the unit test: R becomes 3, while V2C becomes `(2.86,3,3)`. Reconstructing V2C from the clipped R would give the wrong first and third values.
5. **Offset summaries.** Give a six-step table of marginal values and positive/negative outgoing-message extrema and calculate eligibility and positive/negative offsets independently. Test equality at the strict eligibility threshold, ineligible nodes returning zero, pulse replacement rather than addition, six-step holding, and crossings at iterations 61, 781 and 6061. Verify reduced node-summary storage against a dense test-only edge-history buffer.
6. **RNG and identities.** Store known-answer integer vectors for the exact keyed generator and content-derived shot-ID hash. The vectors cover zero, maximum uint64, variable-ID extremes and multiple absolute rounds. Assert output identity under single/batch calls, input permutation with matching IDs, chunked batches and independent worker processes. The same syndrome with omitted shot_id must produce the same derived ID.
7. **Hard decisions and parity.** Test R<0, R>0, +0 and -0 explicitly; the selected convention is `R<=0`. Test H times candidate and O times candidate over GF(2), multiple packed bytes, empty observable sets and nonzero padding bits. Convergence means syndrome consistency only; logical correctness requires external truth and is measured by simulation.
8. **Schedule and stop.** Test the initialization state, zero-syndrome exit, first-valid stopping, iteration cap, offset boundary before/after eligibility collection, and full reset between unrelated shots. Do not carry a converged shot's memory into the next shot.

Approximate equality is appropriate for decimal hand-derived values; expected hard decisions, convergence, iteration counts and observable predictions are exact. For archived kernel conformance, retain the strongest bitwise or ULP comparisons achievable under the pinned arithmetic policy and never use a broad tolerance to hide a changed trajectory.

## Complete tiny decoding examples

### One parity check

Use `H=[[1,1]]`, `O=[[0,1]]`, priors `(0.1,0.2)`, syndrome `[1]`, default warmup, and no offset activation within the test. The prior LLRs are `(log(9),log(4))`. On the first update, C2V is `(-log(4),-log(9))`; the marginal is `(log(9/4),-log(9/4))`. The expected candidate is `(0,1)`, predicted observable `[1]`, `iterations=1`, `converged=True`, and `get_detail=True` returns these two marginals. With syndrome `[0]`, the initial candidate is valid, `iterations=0`, and the returned marginal is the original prior LLR vector.

### Two-check chain

Use `H=[[1,1,0],[0,1,1]]`, `O=[[1,0,0]]`, priors `(0.1,0.2,0.3)` and syndrome `(1,0)`. Let `a=log(9)`, `b=log(4)`, `c=log(7/3)`. In the first iteration, the marginals are `(a-b,b-a+c,c+b)`, all strictly positive, so the syndrome is not yet satisfied. In the second iteration the marginals are `(a-b-c,b-a+c,c+b-a)`. Their signs yield candidate `(1,0,0)`, predicted observable `[1]`, `iterations=2`, `converged=True`. Both iterations lie within the ordinary min-sum warmup, providing a closed-form end-to-end check without stochastic dependence.

### Tie and failure semantics

For `H=[[1,1]]`, equal positive prior LLRs and syndrome `[1]`, the first marginal is exactly `(0,0)`; `R<=0` gives candidate `(1,1)`, whose parity is 0. With `max_iterations=1`, expect `converged=False` and `iterations=1`. For `H=[[1,1],[1,1]]` and syndrome `(0,1)`, no candidate satisfies both checks; a bounded decode must return `converged=False`, must not claim logical correctness, and must respect the configured cap. Include the actual prior and seed in fixtures.

### Activated memory and offset cases

The above complete decodes verify the actual H/syndrome/prior interface but do not exercise active memory or the late offset. Add a small graph fixture that survives beyond iteration 2 and store hand-verified or independently generated values at the first memory update. Add another fixture through the first offset boundary and both later phase boundaries, using explicit shot IDs and a small number of variables. An isolated module test alone does not prove chronological integration.

Keep quick unit tests and longer archived-shot regressions in separate test labels. The normal edit-test loop should run the tiny and module tests. A phase-completion gate runs the relevant selected-model archived fixtures, including at least one offset-active, one late-phase, one wrong-but-syndrome-valid and one capped nonconvergent endpoint. Record their actual execution costs; do not silently truncate a fixture's iteration budget and call it equivalent to its archived final endpoint. No full historical benchmark sweep is required for every edit.

## Python and integration checks

- Scalar versus batch equality for every result field, with and without final marginals.
- Empty batch shapes, noncontiguous slices, invalid dimensions, dtype conversion policy and ownership after a subsequent decode.
- Packed/unpacked round trips including M and K not divisible by eight.
- Constructor configuration equality to the frozen default file; each exposed parameter changes only its documented operand or schedule.
- GIL release test on separate instances; same-instance overlapping calls fail safely and leave the instance reusable.
- Spawn-process test with one decoder constructed in each worker; no hidden thread growth.
- Selected golden regression shots include both converged and cap-reached cases; saved candidate syndromes and observable outputs are checked independently.
- Build/install the wheel in a clean environment and run its public API examples, rather than testing only an editable checkout.
- Validate the exact pinned `qec-decoder-sim` contract using its public imports, task creation and result processing; avoid a mock that replaces the intended integration.

## Phase evidence

Use the authoritative phase sequence in `implementation_plan.md`. Each phase prompt specifies required files, independent reviews, actual commands, and completion gates. Store results under `docs/phase_results/`. The native simulator has an external module:factory interface; no Sinter wrapper or second sampler is required.

## Additional native and result-contract tests

- Check original-prior correction weights against an independent ascending-column sum of L times the final candidate, including unconverged shots.
- Validate the native factory requirements attribute, raw DEM selection, full observable preservation, exact metadata names/dtypes and the distinction between view-local and full detector indices.
- Compare batch partitions, input permutations, and separate worker instances using the same content-derived ID policy; set batch_invariant=True only after those pass.
- Test that generic mismatch aggregation includes all shots, while MERO-specific convergence counts are read from its own namespace. A selected fixture is unconverged with a correct observable prediction.
- Validate code-family-specific per-round transforms and Clopper–Pearson intervals against the inspected native example analysis, including zero errors and the surface inversion domain.
- Verify max_iterations fits uint32, seed and shot IDs fit uint64 without implicit wrapping, and large dimensions are checked before index narrowing.
- The independent expected values for any new test must follow the math/contract, not call the production kernels or overwrite existing goldens.
