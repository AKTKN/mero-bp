# Phase 3 — Scalar engine and exact conformance

- `cmake --preset release && cmake --build --preset release --parallel 2 && ctest --preset release` passed 5/5 after adding engine, tiny, and historical tests. The historical test took 10.66 s. Debug ASan/UBSan passed all fast CTests, including the six tiny complete cases. The longer sanitizer replay runs separately from the release gate.
- All six supplied tiny cases and five BB144 records matched final binary64 marginal bits, hard correction bits, observables, residual and first-stop iteration. The historic runs completed at 7, 860, 6140, 34, and 18060 iterations. The 34-iteration syndrome-valid wrong-logical case converged, and the 18060-pass case hit the cap. Repeat, reset and shuffled packed/split tests preserved exact outputs.
- BB144 graph/workspace used 2,249,340 owned bytes. The independent scalar execution measured approximately 0.0025, 0.3279, 2.4099, 0.0133 and 6.9193 seconds per fixture in the timed single-shot pass. The allocation measurement excludes fixture I/O and Python process memory.
- An independent audit confirmed the temporal dependencies and found unsupported handling of overflow in offset sums and cutoffs for extreme finite overrides. The engine now raises on overflow, with independent block, rolling and threshold tests. The constructor accounts for vector capacity at each reservation.

Phase 2 commit: `3f4138d`. Local phase commit preserved. Push is blocked by the absence of a MERO-BP remote.
