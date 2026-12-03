# Test tiers and reference assets

Phase 1 creates C++ numerical unit tests under cpp/tests and registers them with CTest. Phase 3 adds complete-engine conformance; Phase 4 adds Python ownership/API tests; Phase 5 adds real native integration. Tests marked regression include the longer selected reference shots. No unimplemented decoder test is presented as passing in this setup.

The `fixtures/` directory contains data-only expectations. `tiny_golden_cases.json` contains unit values and six tiny complete decodes. `bb144_graph.npz` and `bb144_shots.npz` contain only five selected shots with authoritative prior LLRs and final states. `provenance.json` identifies source hashes and actual original-kernel verification. `interface_golden_cases.json` adds independently computed original-prior correction weights and default content-ID known answers.

Use original explicit IDs for historical conformance. Use the specified content-ID default for ordinary/native batch invariance. Never give the decoder the saved observable truth. Independently verify H times candidate, O times candidate and original-prior cost; final marginals allow the hard candidate to be reconstructed without a permanent production correction output.

Keep toy expected outputs literal or independently derived. Do not write a test oracle by calling production helper functions or replace expected files to make a mismatch disappear. Tiny signed-zero tests compare sign bits. The full default LLR fixture path compares selected final marginal bits in addition to exact outputs and iteration counts.
