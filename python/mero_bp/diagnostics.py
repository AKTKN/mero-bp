"""Evaluation-only failure mechanisms and paired statistics for the schedule study."""

from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
from itertools import combinations
from math import prod

import numpy as np
from scipy.stats import binomtest, rankdata

from .schedules import _matrix


def _bits(values, length, name):
    a = np.asarray(values)
    if a.shape != (length,) or a.dtype.kind not in "buif" or not np.all((a == 0) | (a == 1)):
        raise ValueError(f"{name} must be a binary vector of length {length}")
    return a.astype(bool, copy=False)


def _columns(matrix):
    # One bit per check. The matrix remains sparse, no dense array of H or O.
    c = matrix.tocsc()
    return [
        sum(1 << int(row) for row in c.indices[i:j]) for i, j in zip(c.indptr[:-1], c.indptr[1:])
    ]


def _packed(x):
    return int.from_bytes(np.packbits(x, bitorder="little").tobytes(), "little")


def _extend(pivots, columns, rhs):
    """Extend a column-echelon basis in place, returning the remaining syndrome."""
    if not rhs:
        return 0
    for x in columns:
        while x:
            k = x.bit_length()
            old = pivots.get(k)
            if old is None:
                pivots[k] = x
                break
            x ^= old
        while rhs and (pivot := pivots.get(rhs.bit_length())) is not None:
            rhs ^= pivot
        if not rhs:
            break
    return rhs


def _consistent(rows, mask, rhs):
    # Reserve bit zero for the right hand side.
    pivots = {}
    for row, value in zip(rows, rhs):
        x = ((row & mask) << 1) | int(value)
        while x > 1:
            k = x.bit_length()
            old = pivots.get(k)
            if old is None:
                pivots[k] = x
                break
            x ^= old
        if x == 1:
            return False
    return True


def solvable(H, rhs) -> bool:
    """Whether H delta = rhs has a solution over GF(2), including empty supports."""
    h = _matrix(H)
    return not _extend({}, _columns(h), _packed(_bits(rhs, h.shape[0], "rhs")))


class ModelDiagnostics:
    """Reuse sparse incidence and binary column indices across one DEM's shots.

    All truth-dependent operations are offline, never inputs to a decoder.
    """

    def __init__(self, H, O, priors):
        self.h = _matrix(H)
        self.o = _matrix(O, "O")
        self.m, self.n = self.h.shape
        if self.o.shape[1] != self.n:
            raise ValueError("H and O must have the same number of columns")
        p = np.asarray(priors, dtype=np.float64)
        if p.shape != (self.n,) or not np.all((p > 0) & (p < 0.5)):
            raise ValueError("expected a probability in (0, 0.5) per column")
        self.p = p.copy()
        self.columns = _columns(self.h)
        self._index = None
        # Broad supports are much faster to solve with bit-packed rows. Keep the
        # auxiliary cache bounded for large DEMs, falling back to column pivots.
        self._rows = _columns(self.h.T) if self.m * self.n <= 32 * 1024**2 * 8 else None

    def _possible(self, support, d):
        selected = np.flatnonzero(support)
        if self._rows is not None and len(selected) >= self.m:
            return _consistent(self._rows, _packed(support), d)
        return not _extend({}, (self.columns[i] for i in selected), _packed(d))

    def nc(self, syndrome, hard, true, active):
        """Resolve the end-of-window active set, then its one-check boundary."""
        s = _bits(syndrome, self.m, "syndrome")
        x = _bits(hard, self.n, "hard")
        errors = _bits(true, self.n, "true") ^ x
        active = _bits(active, self.n, "active")
        d = s ^ ((self.h @ x) & 1).astype(bool)
        # Use incidence (OR), not parity, in the neighborhood of the active set.
        boundary = ((self.h.T @ ((self.h @ active) > 0)) > 0) & ~active
        possible = self._possible(active, d)
        return {
            "solvable": possible,
            "expanded_solvable": possible or self._possible(active | boundary, d),
            "active_size": int(active.sum()),
            "boundary_size": int(boundary.sum()),
            "residual_weight": int(d.sum()),
            "residual_errors": int(errors.sum()),
            "inside_errors": int((errors & active).sum()),
            "outside_errors": int((errors & ~active).sum()),
            "boundary_errors": int((errors & boundary).sum()),
        }

    def _prepare_cost(self):
        if self._index is not None:
            return
        self._signature = [h | (o << self.m) for h, o in zip(self.columns, _columns(self.o))]
        index = defaultdict(list)
        for i, sig in enumerate(self._signature):
            index[sig].append(i)
        # Exact exp(E) for the supplied binary64 priors, without logarithms or
        # rounding 1-p before the division. Deduplicate equal probabilities.
        table = {v: 1 / Fraction.from_float(float(v)) - 1 for v in np.unique(self.p)}
        self._odds = [table[v] for v in self.p]
        self._index = dict(index)

    def _contract(self, support):
        # Only pairs on the support are candidates for a 2->1 or 3->0 move.
        # Lookup by the joint XOR ensures that both Hx and Ox are invariant.
        support = support.copy()
        steps = 0
        while True:
            best = None
            for i, j in combinations(sorted(support), 2):
                for k in self._index.get(self._signature[i] ^ self._signature[j], ()):
                    if k in (i, j) or (k in support and k < j):
                        continue
                    saving = self._odds[i] * self._odds[j]
                    saving = saving * self._odds[k] if k in support else saving / self._odds[k]
                    triple = tuple(sorted((i, j, k)))
                    if saving > 1 and (
                        best is None or saving > best[0] or (saving == best[0] and triple < best[1])
                    ):
                        best = saving, triple
            if best is None:
                return support, steps
            support.symmetric_difference_update(best[1])
            steps += 1

    def _compare(self, a, b):
        left = prod(self._odds[i] for i in a - b)
        right = prod(self._odds[j] for j in b - a)
        return int(left > right) - int(left < right)

    def mc(self, hard, true):
        """Compare reduced costs exactly. A local reduction is not a global optimum."""
        x = set(np.flatnonzero(_bits(hard, self.n, "hard")).tolist())
        t = set(np.flatnonzero(_bits(true, self.n, "true")).tolist())
        self._prepare_cost()
        raw = self._compare(x, t)
        a, steps_x = self._contract(x)
        b, steps_t = self._contract(t)
        sign = self._compare(a, b)
        return {
            "raw_cost_order": raw,
            "cost_order": sign,
            "cost_le_true": sign <= 0,
            "candidate_contractions": steps_x,
            "truth_contractions": steps_t,
        }


def _samples(labels, risk_scores):
    scores = np.asarray(risk_scores, dtype=np.float64)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("risk_scores must be a finite vector")
    return _bits(labels, scores.size, "labels"), scores


def auroc(labels, risk_scores) -> float:
    """MC=1, greater score means more risk. Ties receive half credit."""
    errors, scores = _samples(labels, risk_scores)
    n = int(errors.sum())
    m = len(errors) - n
    if not n or not m:
        return float("nan")
    return float((rankdata(scores)[errors].sum() - n * (n + 1) / 2) / (n * m))


def risk_coverage(labels, risk_scores):
    """Return thresholds, coverage, conditional risk for score <= threshold.

    One point per distinct score, with no arbitrary split of tied observations.
    """
    errors, scores = _samples(labels, risk_scores)
    order = np.argsort(scores)
    distinct, counts = np.unique(scores, return_counts=True)
    accepted = np.cumsum(counts)
    return distinct, accepted / len(scores), np.cumsum(errors[order])[accepted - 1] / accepted


def mcnemar(fail_a, fail_b):
    """Exact two-sided McNemar test. Positive rescue count favors decoder B."""
    a = np.asarray(fail_a)
    a = _bits(a, a.size, "fail_a")
    b = _bits(fail_b, len(a), "fail_b")
    rescued, worsened = int((a & ~b).sum()), int((b & ~a).sum())
    n = rescued + worsened
    return rescued, worsened, float(binomtest(rescued, n).pvalue) if n else 1.0


def holm(pvalues):
    """Holm step-down family-wise adjusted p-values in original test order."""
    p = np.asarray(pvalues, dtype=np.float64)
    if p.ndim != 1 or not np.all((p >= 0) & (p <= 1)):
        raise ValueError("pvalues must be a vector of probabilities")
    order = np.argsort(p)
    result = np.empty_like(p)
    result[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return result
