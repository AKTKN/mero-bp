# C++ and Python architecture

This is an implementation design for MERO-BP only. The normative algorithm, chronological update order, and exact defaults belong in `docs/algorithm.md`; implementation modules must not introduce alternative decoder families.

## Module boundaries

| Module | Responsibility | Independent checks |
|---|---|---|
| `cpp/include/mero/graph.hpp`, `cpp/src/graph.cpp` | Own validated sparse binary check and observable matrices; build immutable adjacency and preserve variable identity | Shapes, binary entries, duplicate coordinates, isolated variables, canonical edge ordering, dimensions and integer overflow |
| `parameters.hpp/.cpp` | Validated numeric configuration and phase schedule with one source of defaults | Default snapshot, invalid values, phase coverage and boundary validation |
| `check_update.hpp/.cpp` | Syndrome-conditioned min-sum C2V kernel | Signs, ties, signed zero, excluded edge, degree-one policy and empty checks |
| `variable_update.hpp/.cpp` | Accumulate C2V in prescribed order; form the marginal and V2C independently; clip at specified points | Common-memory contribution appears in V2C only; destination-history subtraction; raw versus clipped arithmetic |
| `memory.hpp/.cpp` | Fixed-size history statistics, strength calculation, C2V history update | Warmup, initialized history, rolling-window replacement, recomputation and use of old history |
| `prior_offset.hpp/.cpp` | Six-iteration node summaries, eligibility, fixed absolute-round phase lookup, stateless randomized offset | Exact boundaries, replacement, hold duration, sign/magnitude, RNG keys |
| `rng.hpp` | Portable fixed-width integer keyed generator used by the selected decoder | Published known-answer inputs and outputs; uint64 wraparound |
| `hard_decision.hpp/.cpp` | Hard bits, GF(2) parity, observable prediction, stop condition | Tie convention, arbitrary number of observables, first-valid termination |
| `workspace.hpp/.cpp` | Allocate and reset reusable shot-local buffers | Reset isolation, allocation sizes, no shot-to-shot leakage |
| `decoder.hpp/.cpp` | Execute exactly the specified schedule; decode one shot or a sequence | Golden trajectories, first-valid stop, cap and details |
| `bindings.cpp` | Validate Python buffers, hold their lifetime, release the GIL for C++ work, build results | Input shape/dtype, ownership, exceptions and concurrency |
| `python/mero_bp/decoder.py` | Public Python constructor, dataclasses/configuration and friendly array handling | API compatibility, one-shot/batch equivalence, explicit/default shot identity |
| `python/mero_bp/integrations/qec_decoder_sim.py` | Native external-factory adapter | Exact pinned integration contract; no Python loop per shot in the hot path |

Keep the numerical core independent of Python, NumPy, SciPy, Stim, Sinter and `qec-decoder-sim`. Use C++17, plain structs and contiguous arrays. Small pure functions or small stateless kernel objects give unit-test boundaries; avoid virtual dispatch and per-edge callbacks. A minimal C++17 array-view type is sufficient; `std::span` would require C++20.

## Sparse graph and storage

Let the check matrix be `H: (M,N)`, the observable matrix be `O: (K,N)`, and the number of nonzero entries in H be E. Preserve input column numbers as original variable IDs. Use a check-major edge array, check CSR offsets of length M+1, variable CSR offsets of length N+1, and an E-element permutation into the same edge arrays. Store one copy of the topology. Keep O sparse separately; its nonzeros add to the graph memory. Convert sparse Python input once at construction, never once per shot. Do not densify sparse H or O.

Validate binary values before casting. Specify duplicate sparse-coordinate handling explicitly; rejecting duplicates after inspecting raw coordinates is preferable to silently summing and narrowing to uint8. Record the canonical edge and summation order, since reordering an equivalent binary matrix can change finite-precision trajectories. Check all sizes before converting to an index type. Use uint32 variable/edge IDs when dimensions and nonzero counts fit, with checked rejection or an intentional 64-bit implementation above that range. Use uint64 CSR offsets in the initial planned ledger. Every size and byte product is checked before allocation; docs/memory_budget.md defines capacity accounting.

Use one mutable workspace per decoder instance. Typical numerical storage is one float64 array each for V2C, C2V, and accumulated C2V history (3E values), plus node fields and bounded histories. Compute all new C2V from the old V2C before overwriting V2C. Reuse temporary prefix/suffix arrays sized to the maximum degree, or per-node preallocated storage justified by profiling. The exact numerical summation order takes precedence over reducing scratch further.

The prior-offset rule needs recent maxima over outgoing messages, not every outgoing message from every recent iteration. At the end of each iteration, aggregate the positive and negative V2C extrema per variable, together with the marginal extrema, and retain only those node-level extrema in the offset window. At an offset boundary, maxima of these summaries recover the required window extrema exactly. Store the required recent marginal values for the eligibility sum; preserve its specified addition order. Validate this reduction against a test-only full edge-history oracle. This changes history storage from O(W_b E) to O(W_b N) without altering the offset calculation.

The target working-memory complexity is O(E + (W_m + W_b)N + M + K + nnz(O)), independent of the iteration cap and number of input shots. All parameters describing history lengths must be validated before allocation. Never retain full decoding trajectories in the production path. `get_detail=True` adds the final marginal only.

## Python interface and output ownership

The constructor accepts `check_matrix`, `observable_flip_matrix`, `prior`, decoder parameters and `get_detail=False`. Define whether `prior` means probabilities or LLRs in a keyword/typed configuration; never infer this from numeric magnitude. Preserve the exact valid prior domain of the fixed algorithm and make out-of-domain handling explicit rather than silently clipping inputs into a different algorithm.

Use typed results with observable predictions, original-prior correction weights, iteration counts and convergence flags. A final candidate correction may be returned only if required by the integration contract or an explicit low-level API. For `get_detail=True`, attach final marginals. The native adapter maps estimated_observables to estimated_obs_value, returns original-prior correction_weight, and declares mero_bp.iterations and mero_bp.converged metadata. It does not save final marginals for every simulation row.

`decode(syndrome, *, shot_id=None)` accepts one syndrome. `decode_batch(syndromes, *, shot_ids=None, ...)` decodes the input shots sequentially inside a single C++ call. An optional packed public batch method should consume uint8 detector bytes and emit uint8 observable bytes directly, avoiding full-batch unpacking. The native simulator adapter consumes the unpacked bool arrays required by its actual protocol. If the public API also accepts unpacked bool/uint8 arrays, choose the path explicitly; never guess packedness from shape when shapes can be ambiguous. Handle little-endian bit order and padding bits with dedicated tests.

Provide optional explicit `uint64` shot IDs. With omitted IDs, derive a stable ID from a portable BLAKE2b digest: digest size 8 bytes, personalization `b'MERO-SHOT-v1'`, input `num_checks` encoded as unsigned uint64 little endian followed by the canonical packed syndrome bytes, and interpret the digest as uint64 little endian. Mask unused bits in the final byte before hashing. Identical syndrome content intentionally receives identical default randomized decisions. Explicit physical-shot IDs reproduce the historical keyed stream. Batch chunking, call order and process scheduling must not change results for a fixed syndrome and ID.

The wrapper may calculate content-derived IDs once per input shot; hashing is outside the iteration loop. The C++ loop uses the exact fixed-width keyed RNG specified in the algorithm document.

Allocate output arrays while holding the GIL, retain strong references to input and output owners, and release the GIL only around pure C++ work. Do not touch Python objects while it is released. Return owning arrays; do not return views of reusable mutable workspace that a later decode overwrites. For input conversions, check the IOPolicy budget first. Convert bounded chunks; never make an unrestricted whole-batch contiguous copy of a huge strided or packed input. Keep the direct uint8/bool contiguous path allocation-light.

A reused workspace is not reentrant. Add a per-instance nonblocking busy guard and return a clear exception for overlapping calls on the same instance. Clear it through RAII on all exits. This avoids both data races and a mutex/GIL deadlock. Separate decoder instances may run concurrently. The primary supported workload is one decoder per external worker process.

Batch output itself has an unavoidable size: O(S K) observable bits, O(S) diagnostics and, when requested, O(S N) float64 marginal data. Therefore implement iter_decode_batches and a checked output/conversion budget for large get_detail=True batches, as specified in docs/python_api.md. The iterator releases its internal ownership when yielding and does not collect prior chunks. The caller may stream chunks to a memory map explicitly. Do not claim O(E+N) total memory when materializing all S final marginals. The default production simulation uses `get_detail=False`.

## Single-threaded runtime and process boundary

Do not create OpenMP, TBB, BLAS or C++ thread-pool work in the decoder. Build parallelism is separate from runtime parallelism. The native simulator constructs each decoder within its outer worker; retain and reuse its immutable graph and workspace. Reuse the simulator runtime and its bounded task transport rather than adding a second multiprocessing collector. Do not pickle the decoder or duplicate H for every batch. Keep worker input payloads and result payloads bounded; return the compact per-shot predictions/metadata required by native storage, then aggregate incrementally during analysis. Native main has no summary-only persistence mode.

Use `if __name__ == '__main__':` in smoke entry points so the simulator's spawn-based runtime is safe. The worker count and batch size are explicit, recorded configuration parameters. If imported numerical libraries create threads, set their thread limits in the driver before importing them; do not mutate the caller's environment at package import time. Measure sampling, graph conversion, decode and aggregation time separately.

## Build and optimization policy

Use CMake with C++17 and scikit-build-core/pybind11 for a conventional Python wheel. Keep a standalone core target and CTest executable so C++ unit tests run without Python. The official scikit-build-core guide documents the `scikit_build_core.build` backend, `find_package(pybind11 CONFIG REQUIRED)` and installing the extension within the Python package. Pin tested development versions in a reproducibility lock after verifying the local environment; package metadata may declare a compatible supported range.

Debug builds enable bounds assertions and AddressSanitizer/UndefinedBehaviorSanitizer on supported compilers. Release builds preserve IEEE sign and zero behavior and disable contraction/reassociation that changes the specified operations: no `-ffast-math`, no `-Ofast`, and no implicit fused multiply-add. Use `-ffp-contract=off` for GCC/Clang and a corresponding strict floating-point policy on MSVC. Make architecture-specific flags opt-in; distributable wheels must not silently require the developer's AVX-512 CPU.

First establish the scalar modular reference path. Then optimize one measured bottleneck at a time: graph construction outside loops, reused buffers, two-minimum check kernels, node-summary history reduction, bit-packed input/output, fused traversal only when exact dependencies and arithmetic order remain unchanged, and batch crossing amortization. Explicit SIMD or multi-shot SIMD is a later optional optimization only after all selected-reference parity and boundary tests pass. It is not necessary for the first usable repository.

Each optimization commit records baseline versus new elapsed times, decoded shot count, iteration distribution, peak RSS, number of runtime threads and graph/batch sizes. Compare identical inputs and shot IDs after warmup. Report both end-to-end simulation throughput and decoder-only throughput. Retain an optimization only if its numerical parity tests pass and measurements demonstrate improvement or a measurable memory reduction. Exact timing thresholds must not make ordinary CI flaky.

## Primary implementation references

- scikit-build-core getting started: https://scikit-build-core.readthedocs.io/en/stable/guide/getting_started.html
- pybind11 CMake build systems: https://pybind11.readthedocs.io/en/stable/compiling.html
- pybind11 GIL and thread-safety rules: https://pybind11.readthedocs.io/en/stable/advanced/misc.html
- pybind11 NumPy/buffer ownership: https://pybind11.readthedocs.io/en/stable/advanced/pycpp/numpy.html

The module and storage choices above are implementation decisions for this repository. The cited documents establish the supported packaging and binding mechanisms.

## Cluster integration modules

Add thin Python benchmark runner, resource-profile admission and streaming count analysis modules only after the native interface is implemented. They import the pinned main sampler/runtime/store; they do not replace it. One production configuration has one physical point/view/case, one native writer and bounded independent replicas. Required contracts are in cluster_execution.md and memory_budget.md. Exact `working_memory_bytes()`/breakdown expose C++ owned capacities; full process and construction peaks are measured separately.
