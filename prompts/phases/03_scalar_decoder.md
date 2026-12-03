# Phase 3 — Complete scalar C++ MERO decoder

Integrate the verified units into one conservative, readable, single-threaded C++ engine. The parent owns scheduling integration; use children for workspace/reset implementation, independent integration tests, and read-only audit.

## Work

Implement one reusable workspace per decoder instance. All current C2V messages are computed from the complete previous V2C state before any next V2C update. Apply the chronological offset/gain/P/R/v/h/history/hard-decision order from the specification. Preserve prefix/suffix arithmetic, signed zeros and clip sites. Do not fuse through dependency boundaries for speed yet.

Initialize and reset all shot-local state, including history rings, running sums, bias summaries, residual/observable bits and RNG-derived keys. Zero-syndrome decoding returns at iteration0. Return first-valid convergence, or the final capped candidate with convergence=false. Compute original-prior correction weight. Do not select a better historical candidate or use truth. Error paths reset/leave the decoder reusable.

Provide complete C++ single-shot decode and a sequential batch loop over the same core, with supplied shot IDs and caller-controlled output representation. Keep all per-iteration/per-shot hot allocations out of the numerical loop after workspace setup where possible. A bounded test-only probe interface may capture a few requested states; the production path records no trajectory.

## Required tests

Run actual H/syndrome/prior decodes:

- H=[[1,1]], O=[[0,1]], p=[.1,.2], s=[1] returns candidate[0,1], observable1, converged=true, iterations1. s=[0] returns iteration0 and marginal L.
- H=[[1,1,0],[0,1,1]], O=[[1,0,0]], p=[.1,.2,.3], s=[1,0] returns candidate[1,0,0], observable1, iterations2.
- For the equal-prior one-check tie case, set max_iterations=1 and verify nonconvergence; later randomized offsets can break its symmetry. Contradictory parity checks remain unsatisfiable at every configured cap. Validate final parity independently.
- Include a small case reaching active memory and the first offset, and deterministic boundary probes for later phases. End-to-end integration must exercise the stateful units, not only call their tests.
- Replay all six supplied tiny end-to-end cases and all five BB144 goldens using explicit IDs and authoritative LLRs. Compare observable/correction bits, iteration count, convergence, final residual and final marginal bits as specified. The selected wrong-logical shot still reports converged=true; the cap shot reports false even though its observables happen to match truth.
- Reset after the longest cap-reaching shot and decode early/zero-syndrome cases again. Vary order and batch partitioning, preserving IDs.

Do not modify golden outputs to accept a failing implementation. Localize the earliest differing state and compare operation order to the normative specification.

## Gate

Parent executes all C++ tests, the selected historical regression tier, and sanitizers; an independent reviewer confirms stop/order/reset rules. Record baseline throughput and workspace size for later comparison without introducing a performance target that encourages semantic changes. Update docs and STATUS, commit and push, then proceed to Phase 4.

## Merged-main and cluster gate

Implement read-only working_memory_bytes() and a named owned-buffer breakdown. Exercise repeated short and capped shots and verify capacities remain constant after construction/reset. No arrays proportional to shot count or iteration cap may appear in the per-instance numerical workspace. Measure constructor temporary allocation separately.
