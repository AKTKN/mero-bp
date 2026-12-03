# Python interface contract

The import package is `mero_bp`; the distribution name is `mero-bp`. Keep NumPy and the compiled extension in the core import path. SciPy is used for sparse input support. Stim, qec-decoder-sim, plotting and testing dependencies belong to optional extras or the development environment.

## Constructor and parameters

Proposed public signature, to implement without semantic changes:

```python
MeroBPDecoder(
    check_matrix,
    observable_flip_matrix,
    prior,
    *,
    parameters=None,
    get_detail=False,
    prior_format="probability",
    io_policy=None,
    max_workspace_bytes=None,
)
```

H has shape (M,N), O has shape (K,N), and prior has shape (N,). Accept binary NumPy arrays and SciPy sparse CSR/CSC inputs. Convert topology once and never densify sparse matrices. Accept an explicit zero-row O for K=0. Prior probabilities must be finite in (0,1/2), or explicit LLRs must be finite and positive. Reject accidental transposes, nonbinary entries, duplicate sparse coordinates, NaNs, invalid probabilities and inconsistent shapes before entering the core.

`parameters` accepts an immutable `MeroBPParameters` object or a partial mapping with the schema of `configs/mero_default.json`. The public parameter classes should be convenient to construct (`MemoryParameters`, `OffsetParameters`, `OffsetPhase`) and serialize. Defaults and validation are shared with C++, not independently hard-coded with different values. Unknown mapping keys raise an error. Record the normalized configuration and its hash.

`get_detail` is a constructor option. Default false. When true, return final marginals for each shot. This setting never changes decoding. Runtime thread count is one; the decoder does not infer or allocate internal parallelism from the host CPU count.

## Single and batch calls

```python
decode(syndrome, *, shot_id=None) -> DecodeResult
decode_batch(
    syndromes,
    *,
    shot_ids=None,
    bit_packed=False,
    output_bit_packed=False,
) -> DecodeBatchResult
```

Single input is an unpacked binary vector of shape (M,). Batch unpacked input is (S,M); packed input is uint8 with shape (S,ceil(M/8)) and little-endian bit order. Never infer packedness only from shape. Reject nonzero padding bits at the public packed boundary, or explicitly canonicalize them under one tested documented policy; use rejection for the default public constructor/call contract. The internal hash always masks padding to define a canonical representation. Noncontiguous input conversion must fit IOPolicy; use bounded chunks when a complete copy would exceed the limit. Only the contiguous compatible path avoids that conversion.

Batch processing crosses Python/C++ once and loops over shots in C++ with one reusable workspace. It must not call Python `decode` for each row. Support S=0 with correctly shaped empty outputs. `decode_batch` returns in input order.

| Field | Single | Batch | Meaning |
|---|---|---|---|
| `estimated_observables` | bool[K] | bool[S,K] | O times the final candidate over GF(2) |
| `correction_weight` | float | float64[S] | Sum of original prior log odds on final candidate support |
| `iterations` | int | uint32[S] | Completed iterations; zero for the valid initial candidate |
| `converged` | bool | bool[S] | H times final candidate equals the requested syndrome |
| `marginals` | None or float64[N] | None or float64[S,N] | Final R, present only for get_detail=True |

With `output_bit_packed=True`, only the observable prediction representation changes to uint8[S,ceil(K/8)]. The native simulator adapter uses unpacked predictions unless its actual protocol changes. Always zero unused output bits. Return a final prediction and weight when unconverged; do not use negative sentinel predictions or discard that shot.

Use named frozen result dataclasses or a similarly stable typed interface. Avoid variable-length tuples or a `get_detail` flag that changes unrelated field names. Expose a low-level C++ hard-candidate accessor for tests; avoid returning an extra S by N correction array in every Python batch solely for validation.

## Shot identity and reproducibility

Explicit IDs are uint64, one per shot. Preserve the supplied ID through batch partitioning and internal layouts. Repeated IDs are allowed deliberately and reproduce the same keyed choices for the same input; they are not automatically an input error.

When omitted, derive a deterministic content ID:

```python
payload = M.to_bytes(8, "little", signed=False) + canonical_packed_syndrome
digest = hashlib.blake2b(
    payload, digest_size=8, person=b"MERO-SHOT-v1"
).digest()
shot_id = int.from_bytes(digest, "little", signed=False)
```

Packed syndrome uses NumPy's little-endian bit convention with zero padding. This conversion is once per shot outside the iteration loop. Identical syndromes intentionally get the same default ID. This makes the native simulator's syndrome-only batch protocol independent of worker ordering and batch partitioning. Explicit physical IDs in archived fixtures retain the original experimental RNG stream. Do not claim these two ID policies are identical.

For a high-throughput syndrome-only native adapter, moving this exact hashing to a C++ bulk boundary is permitted after known-answer tests and profiling; do not introduce an unverified substitute hash. Seed remains an independent configurable part of the inner generator.

## Ownership and parallel calls

The instance owns an immutable graph and one mutable workspace. No caller input is mutated. Allocate result owners before releasing the GIL, retain all input/output owners until C++ finishes, and do not touch Python objects without the GIL. Returned arrays must survive and retain their values after another decode call; never expose mutable workspace views as results.

Use a nonblocking per-instance busy guard with exception-safe RAII. Overlapping calls on the same instance raise a clear error; distinct instances may execute concurrently with the GIL released. The normal simulation design constructs one decoder per outer worker and reuses it. No hidden global mutable state or cross-shot memory is permitted.

For detailed batches, output memory is 8*S*N bytes plus other outputs. Implement the bounded iterator and request-byte policy below, with a documented chunked usage example. Do not unpack/store a whole giant packed input. Requested final marginals are materialized only within the permitted output budget. The native simulator factory sets get_detail=False.

## Example after Phase 4

```python
import numpy as np
from mero_bp import MeroBPDecoder

H = np.array([[1, 1]], dtype=np.uint8)
O = np.array([[0, 1]], dtype=np.uint8)
decoder = MeroBPDecoder(H, O, np.array([0.1, 0.2]), get_detail=True)
result = decoder.decode(np.array([1], dtype=np.uint8), shot_id=7)
assert result.iterations == 1 and result.converged
assert result.estimated_observables.tolist() == [True]
assert result.marginals.shape == (2,)

batch = decoder.decode_batch(np.array([[1], [0]], dtype=np.uint8),
                             shot_ids=np.array([7, 8], dtype=np.uint64))
assert batch.iterations.tolist() == [1, 0]
```

This is the target API; the setup kit does not claim it is implemented already.

## Bounded large-input API (implementation requirement)

Add optional constructor `io_policy=None`, separate from scientific decoder parameters. Its normalized default is `IOPolicy(max_output_bytes=268435456, max_conversion_bytes=16777216, default_chunk_shots=256)`. All three are positive checked integers; explicit overrides are allowed. This policy does not enter the numerical update, stopping rule or scientific model identity. It must be recorded in resource reports.

Before `decode_batch` allocates, compute the complete owned result payload (including 8*B*N for requested final marginals) and any input/ID/layout conversion temporary. Reject a request exceeding the respective caps with required/allowed bytes and the chunked alternative. Borrow compatible buffers while retaining owners. Packed input is consumed by row/chunk, not unpacked into a whole B-by-M temporary. Empty-batch behavior and zero-observable core support remain unchanged.

Implement `iter_decode_batches(syndromes, *, batch_size=None, shot_ids=None, bit_packed=False, output_bit_packed=False)`. It yields owning DecodeBatchResult chunks. Default batch size is the minimum of default_chunk_shots and the sizes fitting the output/conversion policies. A requested positive batch_size is bounded by those policies. If even one row cannot fit, reject before decoding. Slice explicit IDs with the same row interval; omitted-ID content hashing gives exactly the same results as direct decode. Do not concatenate or retain yielded results; explain that the caller's input and any retained results remain caller-owned memory. Support bounded conversion of strided input and memory-mapped arrays without a full input copy.

Expose `working_memory_bytes()` as an exact integer sum of native-owned graph/workspace capacities and `memory_breakdown()` as a fresh read-only/copy description by buffer category. Both exclude caller input, returned arrays, Python/Stim objects and allocator metadata. Their accounting must match an instrumented allocation test. These methods are not an RSS estimate.

The optional constructor `max_workspace_bytes` is a positive checked integer or None and is separate from scientific parameters. Before allocating native graph/history/workspace arrays, compute a complete allocation plan and reject a plan exceeding this cap. Enforce the cap on actual native capacity reservations as well, not only after construction. None preserves unrestricted standalone use within representable sizes; the cluster factory must receive an explicit per-instance cap derived from its resource profile. Constructor conversion/transient buffers remain separately bounded/measured. Never shrink windows, precision or arrays to make the model fit.
