"""Independent sparse window planner and GF(2) reference commit oracle."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from scipy.sparse import csr_matrix


def _binary_csr(matrix):
    matrix = csr_matrix(matrix, copy=True)
    matrix.sum_duplicates()
    if not np.all((matrix.data == 0) | (matrix.data == 1)):
        raise ValueError("Expected a binary parity matrix")
    matrix.eliminate_zeros()
    matrix.sort_indices()
    matrix = matrix.astype(np.uint8, copy=False)
    for array in (matrix.data, matrix.indices, matrix.indptr):
        array.setflags(write=False)
    return matrix


def _immutable(array, dtype):
    array = np.ascontiguousarray(array, dtype=dtype)
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _int_vector(vector, name, length):
    raw = np.asarray(vector)
    if (raw.shape != (length,) or raw.dtype.kind not in "iu"
            or np.any(raw < 0) or np.any(raw > np.iinfo(np.int32).max)):
        raise ValueError(f"{name} must be a nonnegative int32-compatible vector of length {length}")
    return _immutable(raw, "<i4")


@dataclass(frozen=True, slots=True, eq=False)
class TemporalModel:
    H: csr_matrix
    O: csr_matrix
    priors: np.ndarray
    blocks: np.ndarray
    detector_map: np.ndarray
    owners: np.ndarray
    ends: np.ndarray
    empty_columns: np.ndarray
    block_count: int
    max_span: int

    @classmethod
    def build(cls, H, O, priors, blocks, detector_map=None):
        H, O = _binary_csr(H), _binary_csr(O)
        rows, columns = H.shape
        if rows == 0 or O.shape[1] != columns:
            raise ValueError("Expected nonempty detector rows and aligned H/O columns")
        priors = _immutable(priors, "<f8")
        if priors.shape != (columns,) or not np.all((priors > 0) & (priors < 1)):
            raise ValueError("Priors must be a finite shape-(N,) probability vector in (0, 1)")
        blocks = _int_vector(blocks, "blocks", rows)
        unique = np.unique(blocks)
        count = int(unique.size)
        if not np.array_equal(unique, np.arange(count)):
            raise ValueError("Block indices must be contiguous and start at zero")
        detector_map = _int_vector(
            np.arange(rows) if detector_map is None else detector_map, "detector_map", rows,
        )
        if len(np.unique(detector_map)) != rows:
            raise ValueError("Full detector IDs must be unique")
        owner = np.full(columns, count, dtype=np.int32)
        end = np.full(columns, -1, dtype=np.int32)
        # CSR edge occurrence order gives the global column and matching semantic row block.
        edge_blocks = np.repeat(blocks, np.diff(H.indptr))
        np.minimum.at(owner, H.indices, edge_blocks)
        np.maximum.at(end, H.indices, edge_blocks)
        empty = end == -1
        owner[empty] = -1
        span = int(np.max((end - owner + 1)[~empty], initial=0))
        return cls(
            H, O, priors, blocks, detector_map, _immutable(owner, "<i4"), _immutable(end, "<i4"),
            _immutable(np.flatnonzero(empty), "<i4"), count, span,
        )

    def manifest(self):
        hashes = {
            name + "_sha256": sha256(value.tobytes()).hexdigest()
            for name, value in (
                ("detector_map", self.detector_map), ("blocks", self.blocks),
                ("owners", self.owners), ("ends", self.ends),
            )
        }
        return {
            "version": 1, "block_count": self.block_count, "max_span": self.max_span,
            "empty_columns": len(self.empty_columns), **hashes,
        }


@dataclass(frozen=True, slots=True, eq=False)
class WindowPlan:
    index: int
    start: int
    stop: int
    commit_stop: int
    check_ids: np.ndarray
    variable_ids: np.ndarray
    retiring_check_ids: np.ndarray
    commit_variable_ids: np.ndarray
    terminal: bool

    @property
    def committed_blocks(self):
        return self.commit_stop - self.start

    def restrict(self, model):
        """Construct this one window's canonical sparse matrix and aligned priors."""
        return model.H[self.check_ids][:, self.variable_ids], model.priors[self.variable_ids]

    def edge_ids(self, model):
        """Return stable global (full detector ID, variable ID) pairs in local CSR order."""
        H, _ = self.restrict(model)
        return np.column_stack((
            np.repeat(model.detector_map[self.check_ids], np.diff(H.indptr)),
            self.variable_ids[H.indices],
        ))

    def manifest(self):
        return {
            "index": self.index, "start": self.start, "stop_exclusive": self.stop,
            "commit_stop_exclusive": self.commit_stop, "committed_blocks": self.committed_blocks,
            "terminal": self.terminal,
            **{
                name: {"count": len(value), "sha256": sha256(value.tobytes()).hexdigest()}
                for name, value in (
                    ("checks", self.check_ids), ("variables", self.variable_ids),
                    ("retiring_checks", self.retiring_check_ids),
                    ("committed_variables", self.commit_variable_ids),
                )
            },
        }


def plan_windows(model: TemporalModel, W: int, F: int) -> tuple[WindowPlan, ...]:
    """Plan minimal causal windows, including one terminal flush when the frontier hits T."""
    if type(W) is not int or type(F) is not int or not 1 <= F <= W:
        raise ValueError("Require integer 1 <= F <= W")
    if W < model.block_count and W < F + model.max_span - 1:
        raise ValueError("Window lacks the future-observation buffer for the commit stride")
    windows = []
    for left in range(0, model.block_count, F):
        right = min(left + W, model.block_count)
        terminal = right == model.block_count
        commit_stop = right if terminal else left + F
        checks = _immutable(np.flatnonzero((model.blocks >= left) & (model.blocks < right)), "<i4")
        variables = _immutable(np.flatnonzero((model.owners >= left) & (model.owners < right)), "<i4")
        retiring = _immutable(checks[model.blocks[checks] < commit_stop], "<i4")
        committing = _immutable(variables[model.owners[variables] < commit_stop], "<i4")
        if np.any(model.ends[committing] >= right):
            raise ValueError("A commitment would precede an incident check's observation")
        neighbors = model.H[retiring].indices
        if np.any(model.owners[neighbors] >= commit_stop):
            raise ValueError("Retiring check has a neighbor outside the commit prefix")
        windows.append(WindowPlan(len(windows), left, right, commit_stop, checks, variables,
                                  retiring, committing, terminal))
        if terminal:
            break
    nonempty = np.flatnonzero(model.owners >= 0)
    if not np.array_equal(np.sort(np.concatenate([w.commit_variable_ids for w in windows])), nonempty):
        raise RuntimeError("Window plan does not commit every real variable exactly once")
    if not np.array_equal(
        np.sort(np.concatenate([w.retiring_check_ids for w in windows])),
        np.arange(model.H.shape[0]),
    ):
        raise RuntimeError("Window plan does not retire every check exactly once")
    return tuple(windows)


def _bits(array, length):
    source = np.asarray(array)
    if source.shape != (length,) or not np.all((source == 0) | (source == 1)):
        raise ValueError(f"Expected a binary vector of length {length}")
    return source.astype(np.uint8, copy=False)


def gf2_mv(matrix, vector):
    """Sparse integer parity, with enough intermediate width for arbitrarily long rows."""
    return np.asarray((matrix @ np.asarray(vector, dtype=np.int64)) & 1, dtype=np.uint8)


class CommitOracle:
    """Slow audit model. It updates pending parity separately from observed detector bits."""

    def __init__(self, model: TemporalModel, windows: tuple[WindowPlan, ...]):
        self.model, self.windows = model, windows
        self.correction = np.zeros(model.H.shape[1], dtype=np.uint8)
        self.correction[model.empty_columns] = model.priors[model.empty_columns] > 0.5
        self.observables = gf2_mv(model.O, self.correction)
        self.pending = np.zeros(model.H.shape[0], dtype=np.uint8)
        self.seen = np.full(model.H.shape[0], -1, dtype=np.int8)
        self.committed = np.zeros(model.H.shape[1], dtype=bool)
        self.committed[model.empty_columns] = True
        self.position = 0
        self.invalid_commit_count = 0
        self.invalid_check_count = 0
        self._observed = False

    def observe(self, detector_bits):
        """Admit only the current window's detector values and return its residual."""
        window = self.windows[self.position]
        values = _bits(detector_bits, len(window.check_ids))
        previous = self.seen[window.check_ids]
        if self._observed or np.any((previous >= 0) & (previous != values)):
            raise ValueError("A window was admitted twice or its previously observed bits changed")
        self.seen[window.check_ids] = values
        self._observed = True
        return self.pending[window.check_ids] ^ values

    def commit(self, candidate):
        if not self._observed:
            raise RuntimeError("Commit requires a current observation")
        window = self.windows[self.position]
        candidate = _bits(candidate, len(window.variable_ids))
        columns = window.commit_variable_ids
        if np.any(self.committed[columns]):
            raise RuntimeError("A variable was committed twice")
        self.correction[columns] = candidate[np.searchsorted(window.variable_ids, columns)]
        self.committed[columns] = True
        chosen = columns[self.correction[columns] == 1]
        actual = self.correction[chosen]
        self.pending ^= gf2_mv(self.model.H[:, chosen], actual)
        self.observables ^= gf2_mv(self.model.O[:, chosen], actual)
        checks = window.retiring_check_ids
        residual = self.pending[checks] ^ self.seen[checks].astype(np.uint8)
        bad = int(np.count_nonzero(residual))
        self.invalid_commit_count += bad > 0
        self.invalid_check_count += bad
        self.position += 1
        self._observed = False
        return residual

    def finish(self):
        if self.position != len(self.windows) or not np.all(self.committed):
            raise RuntimeError("The terminal commit was not completed")
        H, O = self.model.H, self.model.O
        residual = gf2_mv(H, self.correction) ^ self.seen.astype(np.uint8)
        if (
            not np.array_equal(self.pending, gf2_mv(H, self.correction))
            or not np.array_equal(self.observables, gf2_mv(O, self.correction))
            or self.invalid_check_count != int(np.count_nonzero(residual))
        ):
            raise RuntimeError("Incremental parity disagrees with independent global scoring")
        return self.correction.copy(), self.observables.copy(), bool(self.invalid_commit_count)
