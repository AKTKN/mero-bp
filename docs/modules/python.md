# Python bindings and bounded I/O

`MeroBPDecoder` converts binary dense arrays and SciPy CSR/CSC to owned canonical native topology. It rejects duplicate sparse coordinates even when either entry is an explicit zero. The public parameter objects are frozen and normalize over the C++ default snapshot. `parameters_sha256` identifies the normalized scientific configuration.

Compatible contiguous and aligned bool/uint8 input and uint64 IDs can be borrowed for a call. Other supported input layouts and integer ID sequences are converted within the explicit I/O budget. Each packed syndrome is unpacked into one native row. Content IDs use the specified BLAKE2b payload before entering C++. The native functions retain Python input/output owners and release the GIL only during pure C++ decoding. An instance guard rejects a concurrent decoding region on the same object.

Outputs are read-only owning arrays. With `get_detail=False`, the results contain only predictions and scalar diagnostics, using B × (K + 13) bytes for unpacked predictions. Details add B × N × 8 bytes. Neither path builds a batch of corrections.

`iter_decode_batches` bounds the per-chunk output and staging conversions. This example calls the iterator with a memory-mapped syndrome array and writes only the requested marginals, one chunk at a time.

```python
next_row = 0
for batch in decoder.iter_decode_batches(syndrome_memmap, batch_size=64):
    end = next_row + len(batch.iterations)
    marginal_memmap[next_row:end] = batch.marginals
    next_row = end
```

The caller owns the input and decides which results to retain. The iterator holds no previous chunks. [API](../python_api.md) [Phase 4 evidence](../phase_results/phase_04.md)
