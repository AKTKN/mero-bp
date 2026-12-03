# Test instructions

Expected results must be independent of production helpers. Preserve supplied fixture values and hashes. Do not weaken numerical/shape/stop assertions to pass a failing implementation. Report a source discrepancy with evidence if one is found.

Fast tests cover tiny exact cases and unit arithmetic. Regression tests include all five selected BB144 shots with explicit IDs/LLRs, and are required at the complete-engine and optimization gates. Truth in fixture data is evaluation-only and never passed to the decoder.

Input/output equality includes iteration count and convergence, not just a final observable word. Treat a syndrome-valid wrong-logical result as converged, and an invalid-syndrome result as unconverged even if its observables match truth. Test native namespaced metadata and original-prior cost separately.

Keep production trajectories disabled. A bounded debug hook or small test-only dense oracle is acceptable. The parent runs actual test commands and records evidence; do not report proposed tests as executed.
