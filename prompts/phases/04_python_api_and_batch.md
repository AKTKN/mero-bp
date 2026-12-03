# Phase 4 — Python API, batch execution and distribution

Expose the verified core through pybind11 and the public interface in `docs/python_api.md`. Assign bindings, Python configuration/results, and independent interface tests to separate children. Parent integrates and audits lifetimes/GIL boundaries.

## Work

Implement `MeroBPDecoder(check_matrix, observable_flip_matrix, prior, *, parameters=None, get_detail=False, prior_format="probability")`, plus the specified `decode` and `decode_batch` methods. Expose every selected tunable and exact omitted defaults. Partial mappings merge recursively, misspelled keys fail, and normalized parameters are immutable and serializable.

Return estimated_observables, correction_weight, iterations, converged and optional marginals with the specified dtypes/shapes. Do not return dense correction vectors in every batch just to compute weight. Add explicit packed input/output flags and robust empty-batch behavior. Convert sparse inputs once at construction and retain owned data.

Implement optional explicit uint64 shot IDs and the exact omitted-ID BLAKE2b scheme. The native batch adapter has no physical-shot-ID parameter, so this default behavior must be stable across batching/processes. Use known-answer hash vectors computed independently from the specified byte serialization.

Allocate and retain Python input/output owners, release the GIL only around pure C++ work, and return owning result arrays. Enforce a nonblocking per-instance busy guard with RAII cleanup. Separate instances may execute concurrently; overlapping calls on one instance fail safely. Default runtime thread count is one. The C++ batch path must not call Python per shot.

Complete scikit-build-core/CMake packaging and install a built wheel in a clean environment. The package's top-level import must work without qec-decoder-sim, Stim or plotting dependencies. Keep test fixtures outside runtime package data unless specifically needed by an explicit test command.

## Required tests

- Public toy H/s/p examples with actual expected numerical results; both prior representations; every output field and get_detail on/off equality.
- Single/batch/split/shuffled explicit-ID equality and content-ID equality across independently constructed instances and spawned processes.
- Packed/unpacked equivalence with non-byte-aligned M/K, invalid padding policy, zero observables and empty batches.
- Noncontiguous arrays, invalid shapes/types, prior/parameter bounds, unknown keys, uint64 range, and copy/ownership behavior after another decode.
- Reuse after numerical/input errors; no cross-shot memory; GIL release on independent instances and same-instance guard behavior.
- The full five-shot selected historical regression through the installed public wrapper with explicit LLR/IDs.
- Package import without optional integration stack; clean wheel install and the documented example outside the checkout.

## Gate

Run CTest and Python tests; verify a real wheel rather than editable-only success. Document API/ownership/copy costs and batch-detail memory. Parent reviews, records Phase4 evidence, commits and pushes, then proceeds to native integration.

## Merged-main and cluster gate

Implement the non-scientific IOPolicy and iter_decode_batches specified in docs/python_api.md. Checked output/conversion byte caps apply before allocation; noncontiguous or packed data must not trigger full huge-input unpack/copy. The native-facing default produces no hidden B-by-N correction/marginal matrix. Verify GIL lifetime, immutable owned results, partial-chunk/explicit-ID equivalence and large-request early rejection. Run the setup helper tests as well as the actual core/wrapper tests.

Expose optional max_workspace_bytes independently of numerical parameters. Reject an oversized complete allocation plan before allocation, and enforce actual native capacity reservations against the same scope as working_memory_bytes(). Do not silently shrink the model. Phase 5 transports the validated cluster cap through the driver-owned MERO_MAX_WORKSPACE_BYTES environment as specified in cluster_execution.md; the decoder package has no import-time environment mutation.
