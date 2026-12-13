"""Controls for barrier count and round order, holding the checks in each layer fixed."""

from collections import defaultdict


def temporal_controls(greedy, timeblock, times):
    # Subdivide without changing the relative order of *any* conflicting pair.
    split = [layer.copy() for layer in greedy]
    while len(split) < len(timeblock):
        k = max(range(len(split)), key=lambda j: len(split[j]))
        mid = len(split[k]) // 2
        if not mid:
            raise ValueError("more layers requested than checks")
        split[k : k + 1] = [split[k][:mid], split[k][mid:]]
    if len(split) != len(timeblock):
        raise ValueError("greedy coloring deeper than time blocks")
    # Keep exactly the same layers. Move even-numbered time blocks before odd ones.
    rounds = defaultdict(list)
    for layer in timeblock:
        (label,) = {int(times[i]) for i in layer}
        rounds[label].append(layer)
    even_first = [layer for t in sorted(rounds, key=lambda t: (t % 2, t)) for layer in rounds[t]]
    return {"split_greedy": split, "even_first": even_first}
