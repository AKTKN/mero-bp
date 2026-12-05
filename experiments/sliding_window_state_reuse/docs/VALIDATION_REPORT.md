# Validation report

## Pinned sources and reference fixture

The Gong BB72 method-0 experiment uses p=0.004, six repetitions, the selected Z sector, W3/F1, no shortening and LDPC min-sum BP200 with OSD-CS10. The published source conversion accumulates duplicate-signature probabilities additively for this fixture. The primary Gong BB144 study uses the simulator's exact joint-support aggregation. See the [reference report](VALIDATION_REFERENCE.md) for per-window evidence and statistical intervals.

The 1,024-shot reference gate had 39 observable mismatches and zero invalid commits. The separate 4,096-shot run had 169 mismatches and zero invalid commits. All comparisons aligned by physical shot ID and agreed before and after every commit. The native candidate oracle reproduced the same window state through the 26,048 replayed windows of the four checks, including wider and nontrivial-stride terminal plans.

## Native kernel and state conformance

The pinned source traces include 43 exact comparisons under replayed draws. They cover PriorTilt absolute phase boundaries, relay resets, first-stop endpoints, and relay's whole-block saved failure candidate. The streaming wrapper intentionally uses the last live candidate and force-advances at an invalid retiring prefix. The keyed streaming RNG has fixed known-answer tests and a separate documented identity. [Algorithms and evidence](ALGORITHMS.md)

The window tests exercise causal access, matching graph identities, pending intervention after transport, signed-zero handling, snapshot and restart behavior, full/active semantic parity, counter identities and observable-only scoring. The storage test verifies exact operations across microbatch changes, serial and parallel execution, out-of-order checkpoint continuation and damaged-shard rejection.

## Production isolation

The existing Conda MERO wheel failed one malformed-offset rejection test in the initial baseline. A wheel built from the unmodified host revision 4db2a4a and installed in an experiment-local staging directory passed the same filtered suite with 31 passing tests and 13 passing subtests. Its wheel SHA-256 was `6e7cb7da98e606d5e2a6aa19982fb1ec202a92647e709d0ebc752041a104e93f`. The production Conda installation and source tree were preserved. The investigation selects a clean revision-matched baseline for the post-integration smoke.

The historical production contract requires its own simulator pin, ab548e7. The initial run against the newer experiment environment was rejected by the pinned production identity check. With the matching simulator wheel staged beside the baseline MERO wheel, the loader and the surface/BB72 smoke paths passed all three selected integration tests. The experiment continues to use simulator 2cd4c67.

The optimized study kernel passed the same pinned Rust traces and all 26,048 native reference-window checks. A second whole-window state audit compared exact binary64 V2C/C2V, marginals, histories and hard/residual state for cold and exact-active variants on real BB144 streams.

The optimized local gate also passed both CTest executables and 49 Python tests. Its native extension SHA-256 is recorded beside the independent fixture and validation receipts. [Production smoke log](../provenance/production_regression.log)
