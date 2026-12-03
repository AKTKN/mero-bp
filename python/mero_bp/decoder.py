"""Sparse MERO-BP decoder and bounded owning batch API."""

from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass

import numpy as np

from . import _core
from .parameters import MeroBPParameters, _boolean, _integer

_ID_MAX = (1 << 64) - 1
_DIM_MAX = (1 << 32) - 1
_U64 = np.dtype(np.uint64)
_U8 = np.dtype(np.uint8)
_BOOL = np.dtype(np.bool_)


@dataclass(frozen=True)
class IOPolicy:
    max_output_bytes: int = 268435456
    max_conversion_bytes: int = 16777216
    default_chunk_shots: int = 256

    def __post_init__(self):
        for name in ("max_output_bytes", "max_conversion_bytes", "default_chunk_shots"):
            value = _integer(getattr(self, name), name, minimum=1, maximum=sys.maxsize)
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class DecodeResult:
    estimated_observables: np.ndarray
    correction_weight: float
    iterations: int
    converged: bool
    marginals: np.ndarray | None


@dataclass(frozen=True)
class DecodeBatchResult:
    estimated_observables: np.ndarray
    correction_weight: np.ndarray
    iterations: np.ndarray
    converged: np.ndarray
    marginals: np.ndarray | None


def _binary(values, name):
    if values.dtype.kind not in "buif" or not np.all((values == 0) | (values == 1)):
        raise ValueError(f"{name} must contain only real binary entries")


def _check_shape(shape, name):
    if len(shape) != 2:
        raise ValueError(f"{name} must have two dimensions")
    if any(dimension > _DIM_MAX for dimension in shape):
        raise ValueError(f"{name} dimensions must fit in uint32")


def _check_edge_count(count, name):
    if name == "check_matrix" and count > _DIM_MAX:
        raise ValueError("check_matrix edge count must fit in uint32")


def _csr_matrix(matrix, name):
    if isinstance(matrix, np.ndarray):
        matrix = np.asarray(matrix)
        _check_shape(matrix.shape, name)
        _binary(matrix, name)
        rows, columns = np.nonzero(matrix)
        _check_edge_count(columns.size, name)
        offsets = np.empty(matrix.shape[0] + 1, dtype=np.uint64)
        offsets[0] = 0
        np.cumsum(np.bincount(rows, minlength=matrix.shape[0]), dtype=np.uint64, out=offsets[1:])
        return offsets, columns.astype(np.uint32, copy=False), matrix.shape

    from scipy import sparse

    if not sparse.issparse(matrix) or matrix.format not in {"csr", "csc"}:
        raise TypeError(f"{name} must be a NumPy array or SciPy CSR/CSC sparse matrix")
    _check_shape(matrix.shape, name)

    pointers, indices, data = matrix.indptr, matrix.indices, matrix.data
    major = matrix.shape[0] if matrix.format == "csr" else matrix.shape[1]
    minor = matrix.shape[1] if matrix.format == "csr" else matrix.shape[0]
    if pointers.dtype.kind != "i" or indices.dtype.kind != "i":
        raise TypeError(f"{name} sparse indices and offsets must be signed integer arrays")
    if pointers.shape != (major + 1,) or indices.ndim != 1 or data.shape != indices.shape:
        raise ValueError(f"{name} has inconsistent CSR/CSC buffer shapes")
    entries = int(pointers[-1])
    if pointers[0] != 0 or not 0 <= entries <= indices.size or np.any(pointers[1:] < pointers[:-1]):
        raise ValueError(f"{name} has invalid CSR/CSC offsets")
    live_indices = indices[:entries]
    if np.any(live_indices < 0) or np.any(live_indices >= minor):
        raise ValueError(f"{name} has out-of-range CSR/CSC indices")
    _binary(data[:entries], name)
    working = matrix.copy()
    working.check_format(full_check=True)
    working.has_sorted_indices = False
    working.sort_indices()
    for start, stop in zip(working.indptr[:-1], working.indptr[1:]):
        indices = working.indices[start:stop]
        if len(indices) > 1 and np.any(indices[1:] == indices[:-1]):
            raise ValueError(f"{name} contains duplicate sparse coordinates")
    working.eliminate_zeros()
    _check_edge_count(working.nnz, name)
    working = working.tocsr(copy=False)
    return (
        np.require(working.indptr, dtype=np.uint64, requirements=("C", "A")),
        np.require(working.indices, dtype=np.uint32, requirements=("C", "A")),
        working.shape,
    )


def _compatible(array, dtype=None):
    return array.flags.c_contiguous and array.flags.aligned and (dtype is None or array.dtype == dtype)


def _id_source(ids, rows):
    if ids is None:
        return None
    if isinstance(ids, np.ndarray):
        ids = np.asarray(ids)
        if ids.shape != (rows,) or ids.dtype.kind not in "iu":
            raise ValueError("shot_ids must be a one-dimensional integer array of length B")
        return ids
    if isinstance(ids, (str, bytes, bytearray)) or not (
        hasattr(ids, "__len__") and hasattr(ids, "__getitem__")
    ):
        raise TypeError("shot_ids must be an integer array or sequence")
    if len(ids) != rows:
        raise ValueError("shot_ids must have length B")
    return ids


def _derive_ids(rows, checks, packed):
    packed_rows = rows if packed else np.packbits(rows, axis=1, bitorder="little")
    base = hashlib.blake2b(checks.to_bytes(8, "little"), digest_size=8, person=b"MERO-SHOT-v1")

    mask = (1 << (checks % 8)) - 1 if packed and checks % 8 else None

    def digest(row):
        hasher = base.copy()
        if mask is None:
            hasher.update(row)
        else:
            hasher.update(row[:-1])
            hasher.update(bytes((int(row[-1]) & mask,)))
        return int.from_bytes(hasher.digest(), "little")

    return np.fromiter((digest(row) for row in packed_rows), dtype=np.uint64, count=len(rows))


def _shot_ids(ids, start, stop, rows, checks, packed):
    if ids is None:
        return _derive_ids(rows, checks, packed)
    if isinstance(ids, np.ndarray) and ids.dtype == _U64:
        return np.require(ids[start:stop], requirements=("C", "A"))
    return np.fromiter(
        (_integer(ids[index], "shot_id", maximum=_ID_MAX) for index in range(start, stop)),
        dtype=np.uint64,
        count=stop - start,
    )


class MeroBPDecoder:
    """One sparse decoder with a reused, nonreentrant C++ workspace."""

    def __init__(
        self,
        check_matrix,
        observable_flip_matrix,
        prior,
        *,
        parameters=None,
        get_detail=False,
        prior_format="probability",
        io_policy=None,
        max_workspace_bytes=None,
    ):
        if not isinstance(prior_format, str) or prior_format not in ("probability", "llr"):
            raise ValueError("prior_format must be 'probability' or 'llr'")
        if parameters is None:
            parameters = MeroBPParameters()
        if not isinstance(parameters, MeroBPParameters):
            parameters = MeroBPParameters.from_mapping(parameters)
        self._parameters = parameters
        self._get_detail = _boolean(get_detail, "get_detail")
        self._io_policy = IOPolicy() if io_policy is None else io_policy
        if not isinstance(self._io_policy, IOPolicy):
            raise TypeError("io_policy must be an IOPolicy")
        if max_workspace_bytes is not None:
            max_workspace_bytes = _integer(
                max_workspace_bytes, "max_workspace_bytes", minimum=1, maximum=sys.maxsize,
            )
        self._max_workspace_bytes = max_workspace_bytes
        check_offsets, check_columns, (self._checks, self._variables) = _csr_matrix(
            check_matrix, "check_matrix",
        )
        observable_offsets, observable_columns, (self._observables, columns) = _csr_matrix(
            observable_flip_matrix, "observable_flip_matrix",
        )
        prior = np.asarray(prior)
        if columns != self._variables or prior.shape != (self._variables,):
            raise ValueError("H and O must have N columns and prior must have shape (N,)")
        if prior.dtype.kind not in "iuf":
            raise TypeError("prior must contain real probabilities or LLRs")
        prior = np.require(prior, dtype=np.float64, requirements=("C", "A"))
        self._core = _core.Decoder(
            check_offsets, check_columns, observable_offsets, observable_columns,
            prior, self._parameters.to_dict(), prior_format, max_workspace_bytes,
        )

    @property
    def parameters(self) -> MeroBPParameters:
        return self._parameters

    @property
    def parameters_sha256(self) -> str:
        return self._parameters.sha256

    @property
    def io_policy(self) -> IOPolicy:
        return self._io_policy

    @property
    def get_detail(self) -> bool:
        return self._get_detail

    @property
    def max_workspace_bytes(self) -> int | None:
        return self._max_workspace_bytes

    @property
    def num_checks(self) -> int:
        return self._checks

    @property
    def num_variables(self) -> int:
        return self._variables

    @property
    def num_observables(self) -> int:
        return self._observables

    def working_memory_bytes(self) -> int:
        return self._core.working_memory_bytes()

    def memory_breakdown(self) -> dict[str, int]:
        return self._core.memory_breakdown()

    def _batch_input(self, rows, packed):
        if not isinstance(rows, np.ndarray):
            raise TypeError("syndromes must be a NumPy array")
        rows = np.asarray(rows)
        width = (self._checks + 7) // 8 if packed else self._checks
        if rows.ndim != 2 or rows.shape[1] != width:
            raise ValueError(f"syndromes must have shape (B, {width})")
        if rows.dtype != _U8 and (packed or rows.dtype != _BOOL):
            raise TypeError("packed syndromes require uint8; unpacked syndromes require bool or uint8")
        return rows

    def _row_bytes(self, rows, ids, packed, packed_output):
        width = (self._observables + 7) // 8 if packed_output else self._observables
        output = width + 13 + (8 * self._variables if self._get_detail else 0)
        conversion = 0 if _compatible(rows) else rows.shape[1]
        if ids is None:
            conversion += 8 + (0 if packed else (self._checks + 7) // 8)
        elif not isinstance(ids, np.ndarray) or not _compatible(ids, _U64):
            conversion += 8
        return output, conversion

    def _check_request(self, shots, output_per_row, conversion_per_row):
        for label, required, limit in (
            ("output", shots * output_per_row, self._io_policy.max_output_bytes),
            ("conversion", shots * conversion_per_row, self._io_policy.max_conversion_bytes),
        ):
            if required > limit:
                raise ValueError(
                    f"batch {label} requires {required} bytes, limit is {limit}; "
                    "use iter_decode_batches or increase the explicit IOPolicy limit"
                )

    def _execute(self, rows, ids, start, stop, packed, packed_output):
        rows = np.require(rows[start:stop], requirements=("C", "A"))
        ids = _shot_ids(ids, start, stop, rows, self._checks, packed)
        return DecodeBatchResult(*self._core.decode_batch(
            rows, ids, packed, packed_output, self._get_detail,
        ))

    def decode(self, syndrome, *, shot_id=None) -> DecodeResult:
        if not isinstance(syndrome, np.ndarray) or syndrome.ndim != 1:
            raise ValueError("syndrome must be a one-dimensional NumPy array")
        rows = self._batch_input(syndrome[np.newaxis, :], packed=False)
        ids = None if shot_id is None else (shot_id,)
        self._check_request(1, *self._row_bytes(rows, ids, False, False))
        rows = np.require(rows, requirements=("C", "A"))
        identity = (
            int(_derive_ids(rows, self._checks, False)[0]) if shot_id is None
            else _integer(shot_id, "shot_id", maximum=_ID_MAX)
        )
        return DecodeResult(*self._core.decode(rows[0], identity, self._get_detail))

    def decode_batch(self, syndromes, *, shot_ids=None, bit_packed=False,
                     output_bit_packed=False) -> DecodeBatchResult:
        packed = _boolean(bit_packed, "bit_packed")
        packed_output = _boolean(output_bit_packed, "output_bit_packed")
        rows = self._batch_input(syndromes, packed)
        ids = _id_source(shot_ids, len(rows))
        self._check_request(len(rows), *self._row_bytes(rows, ids, packed, packed_output))
        return self._execute(rows, ids, 0, len(rows), packed, packed_output)

    def iter_decode_batches(self, syndromes, *, batch_size=None, shot_ids=None,
                            bit_packed=False, output_bit_packed=False):
        """Yield independent owning result arrays from bounded slices of caller-owned input."""
        packed = _boolean(bit_packed, "bit_packed")
        packed_output = _boolean(output_bit_packed, "output_bit_packed")
        rows = self._batch_input(syndromes, packed)
        ids = _id_source(shot_ids, len(rows))
        chunk = self._io_policy.default_chunk_shots if batch_size is None else _integer(
            batch_size, "batch_size", minimum=1, maximum=sys.maxsize,
        )
        if not len(rows):
            return
        output, conversion = self._row_bytes(rows, ids, packed, packed_output)
        self._check_request(1, output, conversion)
        chunk = min(chunk, self._io_policy.max_output_bytes // output)
        if conversion:
            chunk = min(chunk, self._io_policy.max_conversion_bytes // conversion)
        for start in range(0, len(rows), chunk):
            yield self._execute(rows, ids, start, min(start + chunk, len(rows)), packed, packed_output)
