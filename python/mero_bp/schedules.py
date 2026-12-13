"""Deterministic conflict-free detector schedules for the serial/layered study."""

from __future__ import annotations

from collections import Counter

import numpy as np
from scipy import sparse

from .decoder import _csr_matrix

Layers = list[list[int]]


def _matrix(matrix, name="H"):
    offsets, indices, shape = _csr_matrix(matrix, name)
    return sparse.csr_matrix((np.ones(len(indices), dtype=np.int32), indices, offsets), shape)


def _conflicts(H, times):
    h = _matrix(H)
    time = np.asarray(times)
    if time.shape != (h.shape[0],) or time.dtype.kind not in "iu":
        raise ValueError("times must contain one integer time per check")
    # A pair of rows conflicts even if it intersects in an even number of columns.
    adj = h @ h.T
    adj.setdiag(0)
    adj.eliminate_zeros()
    adj.data.fill(1)
    return [
        set(adj.indices[i:j].tolist()) for i, j in zip(adj.indptr[:-1], adj.indptr[1:])
    ], time.tolist()


def _color(neighbors, rows, width=None):
    """First fit in input row order with optional per-layer capacity."""
    colors = []
    forbidden = {}
    full = 0
    for row in rows:
        blocked = forbidden.get(row, 0) | full
        first_free = (blocked + 1) & ~blocked
        level = first_free.bit_length() - 1
        if level == len(colors):
            colors.append([])
        colors[level].append(row)
        if len(colors[level]) == width:
            full |= first_free
        for other in neighbors[row]:
            forbidden[other] = forbidden.get(other, 0) | first_free
    return colors


def _time_groups(time):
    groups = {}
    for row, t in enumerate(time):
        groups.setdefault(t, []).append(row)
    return [groups[t] for t in sorted(groups)]


def _wavefront(neighbors, groups):
    """Color a staggered time frontier, with at most two adjacent rounds per layer."""
    layers = []
    latest = [-1] * len(groups)
    forbidden = [0] * len(neighbors)
    for t in range(len(groups) + 1):
        earlier = groups[t - 1][len(groups[t - 1]) // 2 :] if t else []
        later = groups[t][: len(groups[t]) // 2] if t < len(groups) else []
        for j in range(max(len(earlier), len(later))):
            for g, rows in ((t - 1, earlier), (t, later)):
                if j >= len(rows):
                    continue
                i = rows[j]
                floor = max(latest[: g - 1]) + 1 if g >= 2 else 0
                mask = ((1 << floor) - 1) | forbidden[i]
                color = (mask + 1) & ~mask
                level = color.bit_length() - 1
                if level == len(layers):
                    layers.append([])
                layers[level].append(i)
                latest[g] = max(latest[g], level)
                for u in neighbors[i]:
                    forbidden[u] |= color
    return layers


def _sparse2(neighbors, base):
    # Coordinate descent among legal colors. No extra colors allowed.
    layers = [set(layer) for layer in base]
    distance = [
        set().union(*(neighbors[j] for j in group)) - group - {i}
        for i, group in enumerate(neighbors)
    ]
    colors = {i: k for k, layer in enumerate(layers) for i in layer}
    for _ in range(8):
        moved = False
        for i, group in enumerate(neighbors):
            k = colors[i]
            if len(layers[k]) <= 1:
                continue
            old = len(distance[i] & layers[k])
            other = min(
                (len(distance[i] & layer), abs(k - j), j)
                for j, layer in enumerate(layers)
                if group.isdisjoint(layer)
            )
            if other[0] < old:
                moved = True
                layers[k].remove(i)
                layers[other[2]].add(i)
                colors[i] = other[2]
        if not moved:
            break
    return [sorted(layer) for layer in layers]


def build_schedules(H, times) -> dict[str, Layers]:
    """Return the five study templates. Reversal and shuffling are engine policies."""
    neighbors, time = _conflicts(H, times)
    groups = _time_groups(time)
    serial = [[i] for i in range(len(time))]
    greedy = _color(neighbors, range(len(time)))
    pure = [layer for rows in groups for layer in _color(neighbors, rows)]
    return {
        "serial": serial,
        "greedy": greedy,
        "timeblock": pure,
        "wavefront": _wavefront(neighbors, groups),
        "sparse2": _sparse2(neighbors, greedy),
    }


def _width_control(neighbors, group, base, target):
    """Change spatial parallelism at fixed temporal order and exact layer count."""
    if target == len(base):
        return base
    candidate = _color(neighbors, group, width=(len(group) + target - 1) // target)
    # A width cap can require extra colors on irregular graphs.
    layers = list(base) if len(candidate) > target else candidate
    while len(layers) < target:
        pos = max(range(len(layers)), key=lambda i: len(layers[i]))
        row = layers[pos]
        half = len(row) // 2
        layers[pos : pos + 1] = [row[:half], row[half:]]
    return layers


def _mix_pairs(neighbors, time, layers):
    """Plan disjoint two-layer swaps in a reproducible, time-stratified order."""
    # Match the early half with the late half first to avoid adjacent-round conflicts.
    eligible = [i for i, layer in enumerate(layers) if len(layer) >= 2]
    half = len(eligible) // 2
    free = set(eligible)
    # Interleave the earlier rounds so partial treatments are not a prefix in time.
    order = sorted(range(len(eligible)), key=lambda j: (j * 0x9E3779B9) & 0xFFFFFFFF)
    swaps = []
    for j in order:
        i = eligible[j]
        if i not in free:
            continue
        free.remove(i)
        a = layers[i]
        for d in range(len(eligible)):
            k = eligible[(j + half + d) % len(eligible)]
            if k not in free:
                continue
            b = layers[k]
            if time[a[0]] == time[b[0]]:
                continue
            pair = next(
                (
                    (x, y)
                    for x in a
                    for y in b
                    if neighbors[x].intersection(b) <= {y} and neighbors[y].intersection(a) <= {x}
                ),
                None,
            )
            if pair is not None:
                free.remove(k)
                swaps.append((i, k, a.index(pair[0]), b.index(pair[1])))
                break
    return swaps


def factorial(H, times) -> dict[str, Layers]:
    """Cross three layer budgets with nested 0/25/50/100% mixed-layer targets.

    Target is a fraction of layers, not a fraction of detectors. Singleton layers
    cannot be mixed. Always use structure() to recover the realized treatment.
    """
    neighbors, time = _conflicts(H, times)
    groups = _time_groups(time)
    bases = [_color(neighbors, g) for g in groups]
    plans = {}
    # Beyond 60% of the check count most layers would be singletons on
    # short/dense rounds, making a mixing intervention ineffective.
    limits = [max(len(b), min(3 * len(b), 3 * len(g) // 5)) for b, g in zip(bases, groups)]
    for step in (0, 1, 2):
        layers = [
            layer
            for group, base, limit in zip(groups, bases, limits)
            for layer in _width_control(
                neighbors, group, base, len(base) + step * (limit - len(base)) // 2
            )
        ]
        k = len(layers)
        if f"k{k}_mix0" in plans:
            continue
        swaps = _mix_pairs(neighbors, time, layers)
        for pct in (0, 25, 50, 100):
            mixed = [layer.copy() for layer in layers]
            for i, j, x, y in swaps[: (k * pct + 100) // 200]:
                mixed[i][x], mixed[j][y] = mixed[j][y], mixed[i][x]
            plans[f"k{k}_mix{pct}"] = mixed
    return plans


def structure(H, times, layers: Layers):
    """Validate a schedule and compute structural controls for its forward pass."""
    neighbors, time = _conflicts(H, times)
    if any(len(layer) == 0 for layer in layers):
        raise ValueError("empty layer")
    if sorted(i for layer in layers for i in layer) != list(range(len(time))):
        raise ValueError("each check must occur exactly once")
    depths = [0] * len(time)
    mixed = dominant = cross_time = inversions = distance2 = 0
    for layer in layers:
        counts = Counter(time[i] for i in layer)
        dominant += max(counts.values())
        mixed += len(counts) > 1
        previous = set()
        for i in layer:
            if not neighbors[i].isdisjoint(previous):
                raise ValueError("checks in one layer share a variable")
            # Count unordered pairs at graph distance exactly two, once per pair.
            if previous:
                two_hop = set().union(*(neighbors[j] for j in neighbors[i]))
                distance2 += len(two_hop.intersection(previous))
            previous.add(i)
            depths[i] = 1 + max((depths[j] for j in neighbors[i]), default=0)
            for j in neighbors[i]:
                if depths[j] and time[i] != time[j]:
                    cross_time += 1
                    inversions += time[i] < time[j]
    return {
        "layers": len(layers),
        "purity": dominant / len(time) if time else 1.0,
        "mixed_fraction": mixed / len(layers) if layers else 0.0,
        "dependency_depth": max(depths, default=0),
        "time_inversions": inversions,
        "cross_time_pairs": cross_time,
        "distance2_pairs": distance2,
    }
