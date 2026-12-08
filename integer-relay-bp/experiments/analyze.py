"""Stream a matched-shot checkpoint store into block-level statistical reports."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import tempfile
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import beta, binomtest


OUTCOMES = ("CORRECT_CONVERGENCE", "WRONG_CONVERGENCE", "NON_CONVERGENCE")
METRICS = {
    "failure": (1, 2),
    "wrong": (1,),
    "nonconvergence": (2,),
}
BUDGETS = (20, 40, 60, 80, 100, 150, 200, 300, 400, 600, 1000, 2000, 3000, 6000, 10000, 18080)
REFERENCES = ("FP-EXISTING", "FP-IBM", "FP-G8", "INT4-IBM")
QUANTILES = {"median": .5, "p90": .9, "p99": .99, "p999": .999}
CHUNK_FIELDS = ("shot_id", "iterations", "leg", "unsatisfied", "outcome", "logical_xor")


@dataclass(frozen=True)
class Point:
    """A group of immutable, disjoint shot intervals for one configuration and p."""

    stages: tuple[tuple[Path, dict], ...]

    @property
    def metadata(self):
        return self.stages[0][1]

    @property
    def label(self):
        return self.metadata["configuration"]

    @property
    def p(self):
        return float(self.metadata["physical_error_rate"])

    @property
    def previous(self):
        return int(self.metadata.get("start", 0))

    @property
    def max_iterations(self):
        return int(self.metadata.get("maximum_total_iterations", BUDGETS[-1]))

    @property
    def shots(self):
        return sum(int(info["shots"]) for _, info in self.stages)

    @property
    def families(self):
        family = self.metadata.get("families") or [self.metadata["family"]]
        return (family,) if isinstance(family, str) else tuple(family)

    @property
    def row(self):
        return {
            "physical_error_rate": self.p,
            "configuration": self.label,
            "family": ",".join(self.families),
        }

    @property
    def dataset_identity(self):
        dataset = self.metadata["dataset"]
        if isinstance(dataset, str):
            return dataset
        for field in ("sample_set_id", "sampling_identity", "recipe_sha256"):
            if dataset.get(field):
                return dataset[field]
        return json.dumps(dataset, sort_keys=True) if dataset else None

    def chunks(self, fields=CHUNK_FIELDS):
        """Yield complete committed chunks in global shot order."""

        required = tuple(dict.fromkeys(("shot_id", *fields)))
        for directory, info in self.stages:
            start = int(info.get("start", 0))
            stop = start + int(info["shots"])
            end = start
            paths = sorted(directory.glob("chunk-*.npz"), key=chunk_start)
            for path in paths:
                with np.load(path, allow_pickle=False) as data:
                    arrays = {field: data[field] for field in required}
                ids = arrays["shot_id"]
                if ids.ndim != 1 or ids.dtype.kind != "u" or not ids.size:
                    raise ValueError(f"Invalid shot IDs in {path}")
                first = int(ids[0])
                last = first + len(ids)
                if first != chunk_start(path) or first < end or last > stop:
                    raise ValueError(f"Duplicate or out-of-range shots in {path}")
                if not np.array_equal(ids, np.arange(first, last, dtype=np.uint64)):
                    raise ValueError(f"Nonconsecutive shot IDs in {path}")
                for field, values in arrays.items():
                    if values.shape != ids.shape or values.dtype.kind not in "ui":
                        raise ValueError(f"Invalid shape or type for {field} in {path}")
                end = last
                yield arrays


def chunk_start(path):
    return int(path.stem.removeprefix("chunk-"))


def discover(roots):
    grouped = defaultdict(list)
    for root in roots:
        for path in sorted((root / "points").glob("*/*/manifest.json")):
            info = json.loads(path.read_text())
            key = float(info["physical_error_rate"]), info["configuration"]
            grouped[key].append((path.parent, info))
    if not grouped:
        raise ValueError("No point manifests under the supplied run directories")
    points = []
    for stages in grouped.values():
        stages.sort(key=lambda row: int(row[1].get("start", 0)))
        point = Point(tuple(stages))
        end = point.previous
        stable_fields = ("format", "graph", "n_observables", "maximum_total_iterations")
        for directory, info in point.stages:
            if int(info.get("start", 0)) != end or int(info["shots"]) <= 0:
                raise ValueError(f"Nonadjacent or invalid stage coverage at {directory}")
            if any(info.get(field) != point.metadata.get(field) for field in stable_fields):
                raise ValueError(f"Model or format changes between stages at {directory}")
            if Point(((directory, info),)).dataset_identity != point.dataset_identity:
                raise ValueError(f"Dataset identity changes between stages at {directory}")
            end += int(info["shots"])
        points.append(point)
    return sorted(points, key=lambda point: (point.p, point.label))


def proportion(events, trials):
    return events / trials if trials else None


def exact_interval(events, trials, alpha=.05):
    """Clopper-Pearson limits with one-sided bounds at the endpoints."""

    if not trials:
        return None, None
    if not events:
        return 0., -math.expm1(math.log(alpha) / trials)
    if events == trials:
        return math.exp(math.log(alpha) / trials), 1.
    return (
        float(beta.ppf(alpha / 2, events, trials - events + 1)),
        float(beta.ppf(1 - alpha / 2, events + 1, trials - events)),
    )


def rate_fields(row, label, events, trials):
    lo, hi = exact_interval(events, trials)
    row.update({
        f"{label}_count": events,
        f"{label}_rate": proportion(events, trials),
        f"{label}_low95": lo,
        f"{label}_high95": hi,
    })


def histogram_stats(values, prefix):
    total = int(values.sum())
    if not total:
        return {}
    cumulative = np.cumsum(values)
    return {
        f"{prefix}_mean": int(np.dot(values, np.arange(len(values)))) / total,
        **{
            f"{prefix}_{label}": int(np.searchsorted(cumulative, math.ceil(p * total)))
            for label, p in QUANTILES.items()
        },
        f"{prefix}_max": int(np.nonzero(values)[0][-1]),
    }


def summarize(point):
    iterations = np.zeros((3, point.max_iterations + 1), dtype=np.int64)
    convergence_legs = np.zeros_like(iterations)
    executed_legs = np.zeros_like(iterations)
    relay = point.metadata.get("relay", {})
    initial = int(relay.get("initial_leg_iterations", 80))
    subsequent = int(relay.get("subsequent_leg_iterations", 60))
    observables = int(point.metadata["n_observables"])
    if not 0 <= observables <= 64:
        raise ValueError(f"Invalid observable count: {point.row}")
    logical_counts = np.zeros(observables, dtype=np.int64)
    for data in point.chunks():
        code = data["outcome"]
        elapsed = data["iterations"]
        leg = data["leg"].astype(np.int64)
        count = np.where(elapsed == 0, 0, 1 + np.maximum(elapsed.astype(np.int64) - initial + subsequent - 1, 0) // subsequent)
        xor = data["logical_xor"].astype(np.uint64, copy=False)
        if (
            np.any((code < 0) | (code > 2))
            or np.any((elapsed < 0) | (elapsed > point.max_iterations))
            or np.any((leg < 0) | (leg > point.max_iterations))
            or np.any((data["unsatisfied"] == 0) != (code != 2))
            or np.any((code == 0) & (xor != 0))
            or np.any((code == 1) & (xor == 0))
        ):
            raise ValueError(f"Invalid outcome, iteration, leg, or parity record: {point.row}")
        if observables < 64 and np.any(xor >> observables):
            raise ValueError(f"Invalid observable mask: {point.row}")
        step = point.max_iterations + 1
        code = code.astype(np.int64)
        iterations += np.bincount(code * step + elapsed, minlength=3 * step).reshape(3, step)
        convergence_legs += np.bincount(code * step + leg, minlength=3 * step).reshape(3, step)
        executed_legs += np.bincount(code * step + count, minlength=3 * step).reshape(3, step)
        for obs in range(observables):
            logical_counts[obs] += np.count_nonzero((code != 2) & ((xor >> obs) & 1 != 0))
    correct, wrong, nonconvergence = (int(n) for n in iterations.sum(axis=1))
    n = correct + wrong + nonconvergence
    row = {
        **point.row, "shots": n, "expected_shots": point.shots,
        "run_complete": n == point.shots, "converged_count": correct + wrong,
    }
    for name, count, denominator in (
        ("correct", correct, n), ("wrong", wrong, n), ("nonconvergence", nonconvergence, n),
        ("failure", wrong + nonconvergence, n), ("conditional_logical_error", wrong, correct + wrong),
        ("block_logical_error", wrong, n),
    ):
        rate_fields(row, name, count, denominator)
    row.update(histogram_stats(iterations.sum(axis=0), "iterations"))
    row.update(histogram_stats(convergence_legs[:2].sum(axis=0), "convergence_leg"))
    row.update(histogram_stats(executed_legs.sum(axis=0), "relay_legs_executed"))
    cumul = np.cumsum(iterations, axis=1)
    finite = []
    for budget in BUDGETS:
        if budget > point.max_iterations:
            continue
        correct_t, wrong_t = (int(x) for x in cumul[:2, budget])
        values = {**point.row, "budget": budget, "shots": n, "run_complete": n == point.shots}
        for metric, count in (
            ("correct", correct_t), ("wrong", wrong_t), ("nonconvergence", n - correct_t - wrong_t),
            ("failure", n - correct_t),
        ):
            rate_fields(values, metric, count, n)
        finite.append(values)
    logical = []
    for obs, count in enumerate(logical_counts):
        values = {**point.row, "observable": obs, "shots": n, "converged_count": correct + wrong}
        rate_fields(values, "wrong", int(count), n)
        rate_fields(values, "conditional_wrong", int(count), correct + wrong)
        logical.append(values)
    distributions = [
        {**point.row, "kind": name, "outcome": OUTCOMES[category], "value": int(index),
         "count": int(values[category, index])}
        for name, values in (("iterations", iterations), ("convergence_leg", convergence_legs),
                             ("relay_legs_executed", executed_legs))
        for category in range(3)
        for index in np.flatnonzero(values[category])
    ]
    return row, finite, logical, distributions


def mapped_streams(points):
    """Merge contiguous segments with different boundaries using one chunk per arm."""

    streams = {point.label: iter(point.chunks(("outcome",))) for point in points}
    current = {}

    def advance(label):
        chunk = next(streams[label], None)
        if chunk is None:
            current.pop(label, None)
            return
        first = int(chunk["shot_id"][0])
        current[label] = (first, first + len(chunk["outcome"]), first, chunk["outcome"])

    for label in streams:
        advance(label)
    while current:
        start = min(begin for begin, _, _, _ in current.values())
        stop = min(end if begin == start else begin for begin, end, _, _ in current.values())
        matching = {label: (end, base, array) for label, (begin, end, base, array) in current.items()
                    if begin == start}
        yield start, {label: array[start - base:stop - base]
                      for label, (_, base, array) in matching.items()}
        for label, (end, base, array) in matching.items():
            if stop == end:
                advance(label)
            else:
                current[label] = (stop, end, base, array)


def paired_interval(both, reference_only, candidate_only, neither, rng):
    """Pairs bootstrap from the 2×2 empirical distribution, with sparse-cell limits."""

    means = np.asarray((both, reference_only, candidate_only, neither))
    n = int(means.sum())
    ref, candidate = both + reference_only, both + candidate_only
    if ref and candidate and min(ref, candidate) >= 10:
        b, r, c, _ = rng.multinomial(n, means / n, size=4096).T
        ratios = np.divide(b + c, b + r, out=np.full(len(b), np.inf), where=(b + r) != 0)
        ratio_ci = tuple(float(x) for x in np.quantile(ratios, (.025, .975), method="inverted_cdf"))
        ratio_method = "paired_multinomial_bootstrap"
    else:
        # Simultaneous 97.5% intervals yield a conservative 95% ratio interval,
        # including zero-event arms where the empirical bootstrap would degenerate.
        r0, r1 = exact_interval(ref, n, .025)
        c0, c1 = exact_interval(candidate, n, .025)
        ratio_ci = c0 / r1, c1 / r0 if r0 else math.inf
        ratio_method = "simultaneous_exact_marginal_bounds"
    if reference_only + candidate_only >= 10:
        _, r, c, _ = rng.multinomial(n, means / n, size=4096).T
        difference_ci = tuple(float(x) for x in np.quantile((c - r) / n, (.025, .975)))
        difference_method = "paired_multinomial_bootstrap"
    else:
        r0, r1 = exact_interval(reference_only, n, .025)
        c0, c1 = exact_interval(candidate_only, n, .025)
        difference_ci = c0 - r1, c1 - r0
        difference_method = "simultaneous_exact_discordance_bounds"
    return ratio_ci, ratio_method, difference_ci, difference_method


def holm(rows):
    """Adjust by phase, family, reference, and endpoint over p and candidates."""

    families = defaultdict(list)
    for row in rows:
        families[(row["family"], row["reference"], row["metric"])].append(row)
    for group in families.values():
        previous = 0.
        for index, row in enumerate(sorted(group, key=lambda row: row["mcnemar_exact_p"])):
            previous = max(previous, min(1., row["mcnemar_exact_p"] * (len(group) - index)))
            row["mcnemar_holm_p"] = previous
            row["holm_tests"] = len(group)


def rank_diagnostic_shots(shot_ids, seed):
    """SplitMix64 permutation, with an independent diagnostic seed."""

    words = shot_ids.astype(np.uint64, copy=True)
    words += np.uint64((seed + 0x9E3779B97F4A7C15) & ((1 << 64) - 1))
    words = (words ^ (words >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    words = (words ^ (words >> 27)) * np.uint64(0x94D049BB133111EB)
    return words ^ (words >> 31)


def pairs(points, summaries, diagnostic_seed, diagnostic_limit):
    matrices = {}
    cohorts = {}
    grouped = defaultdict(list)
    for point in points:
        if point.dataset_identity:
            grouped[(point.p, point.dataset_identity)].append(point)
    for (p, _), group in sorted(grouped.items()):
        configurations = {point.label: point for point in group}
        reference_arms = set(REFERENCES) & configurations.keys()
        if len(group) < 2 or not reference_arms:
            continue
        label_pairs = [(ref, cand) for ref in REFERENCES if ref in reference_arms
                       for cand in configurations if cand != ref]
        for first, batch in mapped_streams(group):
            for ref, cand in label_pairs:
                if ref not in batch or cand not in batch:
                    continue
                left, right = batch[ref], batch[cand]
                joint = left.astype(np.int64) * 3 + right
                key = p, ref, cand
                counts = np.bincount(joint, minlength=9).reshape(3, 3)
                if key in matrices:
                    matrices[key] += counts
                else:
                    matrices[key] = counts
                if ref == "FP-IBM" and cand.startswith("INT") and diagnostic_limit:
                    for code in (np.flatnonzero(counts.reshape(-1)[1:]) + 1):
                        ids = (np.flatnonzero(joint == code) + first).astype(np.uint64)
                        ranks = rank_diagnostic_shots(ids, diagnostic_seed)
                        best = np.argsort(ranks, kind="stable")[:diagnostic_limit]
                        slot = cohorts.setdefault((*key, int(code)), [])
                        slot[:] = sorted(slot + [(int(ranks[i]), int(ids[i])) for i in best])[
                            :diagnostic_limit
                        ]
    rows, transitions, selections = [], [], []
    rng = np.random.default_rng(0x52454C41594250)
    lookup = {(p.p, p.label): p for p in points}
    for (p, ref, cand), matrix in sorted(matrices.items()):
        a, b = lookup[p, ref], lookup[p, cand]
        end = min(a.previous + a.shots, b.previous + b.shots)
        expected = max(0, end - max(a.previous, b.previous))
        n = int(matrix.sum())
        base = {
            "physical_error_rate": p, "reference": ref, "configuration": cand,
            "matched_shots": n, "expected_matched_shots": expected,
            "comparison_complete": n == expected,
            "reference_complete": summaries[p, ref]["run_complete"],
            "candidate_complete": summaries[p, cand]["run_complete"],
        }
        transitions.extend(
            {**base, "reference_outcome": left, "candidate_outcome": right, "count": int(matrix[i, j])}
            for i, left in enumerate(OUTCOMES) for j, right in enumerate(OUTCOMES)
        )
        for metric, events in METRICS.items():
            is_event = np.isin(np.arange(3), events)
            both = int(matrix[np.ix_(is_event, is_event)].sum())
            reference_only = int(matrix[np.ix_(is_event, ~is_event)].sum())
            candidate_only = int(matrix[np.ix_(~is_event, is_event)].sum())
            neither = n - both - reference_only - candidate_only
            rc, cc = both + reference_only, both + candidate_only
            mcnemar = (binomtest(candidate_only, reference_only + candidate_only).pvalue
                       if reference_only + candidate_only else 1.)
            ratio, ratio_method, diff, diff_method = paired_interval(
                both, reference_only, candidate_only, neither, rng
            )
            values = {
                **base, "metric": metric, "both_event": both, "reference_event_only": reference_only,
                "candidate_event_only": candidate_only, "neither_event": neither,
                "reference_events": rc, "candidate_events": cc, "mcnemar_exact_p": mcnemar,
                "rate_ratio": cc / rc if rc else (math.inf if cc else None),
                "ratio_low95": ratio[0], "ratio_high95": ratio[1], "ratio_interval_method": ratio_method,
                "rate_difference": (cc - rc) / n, "difference_low95": diff[0], "difference_high95": diff[1],
                "difference_interval_method": diff_method,
            }
            rows.extend({**values, "family": family} for family in b.families)
    for (p, ref, cand, code), members in sorted(cohorts.items()):
        left, right = divmod(code, 3)
        category = ("reference_succeeds" if left == 0 else "candidate_succeeds" if right == 0
                    else "both_fail")
        selections.extend(
            {"physical_error_rate": p, "p": p, "reference": ref, "configuration": cand, "candidate": cand,
             "category": category, "shot_id": shot_id, "reference_outcome": OUTCOMES[left],
             "candidate_outcome": OUTCOMES[right], "reference_code": left, "candidate_code": right}
            for _, shot_id in members
        )
    holm(rows)
    return rows, transitions, selections


def scaling(summaries):
    series = defaultdict(list)
    for row in summaries:
        series[row["configuration"]].append(row)
    rows = []
    for configuration, points in sorted(series.items()):
        points.sort(key=lambda row: row["physical_error_rate"])
        for left, right in zip(points, points[1:]):
            p1, p2 = (row["physical_error_rate"] for row in (left, right))
            log_spacing = math.log(p2 / p1)
            for label in METRICS:
                n1, n2 = left["shots"], right["shots"]
                k1, k2 = left[f"{label}_count"], right[f"{label}_count"]
                eta = math.log((k2 / n2) / (k1 / n1)) / log_spacing if k1 and k2 else None
                lo = hi = None
                if n1 and n2:
                    low1, high1 = exact_interval(k1, n1, .025)
                    low2, high2 = exact_interval(k2, n2, .025)
                    lo = math.log(low2 / high1) / log_spacing if low2 else -math.inf
                    hi = math.log(high2 / low1) / log_spacing if low1 else math.inf
                rows.append({
                    "configuration": configuration, "family": left["family"], "metric": label,
                    "p_low": p1, "p_high": p2, "low_events": k1, "high_events": k2,
                    "low_shots": n1, "high_shots": n2, "exponent": eta, "exponent_low95": lo,
                    "exponent_high95": hi,
                    "comparison_complete": left["run_complete"] and right["run_complete"],
                    "interval_method": "simultaneous_exact_marginal_bounds",
                })
    return rows


def nominal_modes(options):
    scale = int(options["memory_scale"])
    values = tuple(int(x) for x in options["beta_alphabet"])
    if options["memory_sampling"] != "rounded_continuous":
        return [(scale, mode, 1 / len(values)) for mode in values]
    # Rounded beta cell widths in the original continuous gamma distribution.
    lo, hi = options.get("memory_strength_interval", (-.24, .66))
    lower_beta, upper_beta = scale * (1 - hi), scale * (1 - lo)
    return [
        (scale, k, max(0, min(upper_beta, k + .5) - max(lower_beta, k - .5))
         / (upper_beta - lower_beta))
        for k in values
    ]


def memory_product(x, coefficient, scale, product):
    magnitude = abs(x)
    if product == "exact":
        value = (2 * coefficient * magnitude + scale) // (2 * scale)
    else:
        value = sum((coefficient << bit) // scale for bit in range(magnitude.bit_length())
                    if magnitude & (1 << bit))
    return -value if x < 0 else value


def hardware_and_response(point):
    fmt = point.metadata["format"]
    if fmt.get("arithmetic") != "integer":
        return {
            **point.row, "arithmetic": fmt.get("arithmetic"),
            "hardware_model": "logical_integer_formats_only",
        }, []
    bits = int(fmt["magnitude_bits"])
    qmax = (1 << bits) - 1
    graph = point.metadata["graph"]
    degree = int(graph["max_variable_degree"])
    check_degree = int(graph["max_check_degree"])
    edges = int(graph["n_edges"])
    variables = int(graph["n_variables"])
    checks = int(graph["n_checks"])
    scale = int(fmt["memory_scale"])
    modes = nominal_modes(fmt)
    initial = (8, 7)
    legs = [("initial", *initial, 1.)]
    legs.extend(("subsequent", scale, coefficient, prob) for scale, coefficient, prob in modes)
    max_coefficient = max(k for _, _, k, _ in legs)
    max_product = max(memory_product(qmax, k, denominator, fmt["memory_product"])
                      for _, denominator, k, _ in legs)
    before_truncation = max_coefficient << (bits - 1)
    max_partial = max((k << (bits - 1)) // denominator for _, denominator, k, _ in legs)
    max_exact_numerator = max(k * qmax + denominator // 2 for _, denominator, k, _ in legs)
    accumulator = (degree + 1) * qmax
    selected_bits = (len(modes) - 1).bit_length()
    signed_message = bits + 1
    arithmetic_structure = {
        "cnu_nonexclusive_min_compare_max_per_iteration": 2 * edges,
        "cnu_min_compare_width_bits": bits,
        "cnu_sign_xor_upper_bound_per_iteration": 2 * edges + checks,
        "cnu_max_degree": check_degree,
        "cnu_normalization_shift_subtract_max_per_check": 2,
        "vnu_sum_additions_per_iteration": edges,
        "vnu_extrinsic_subtractions_per_iteration": edges,
        "vnu_memory_additions_and_subtractions_per_variable": 2,
        "vnu_memory_products_per_variable": 2,
        "partial_terms_per_product_max": bits if fmt["memory_product"] != "exact" else 0,
        "saturation_operations_per_iteration_max": 2 * variables + edges,
        "saturation_bound_comparisons_per_operation_max": 2,
        "memory_mode_mux_input_count": len(modes),
        "uniform_random_bits_per_variable_per_subsequent_leg": (
            selected_bits if fmt["memory_sampling"] == "discrete" else None
        ),
    }
    storage = {
        **point.row, "arithmetic": "integer", "magnitude_bits": bits, "llr_scale": fmt["llr_scale"],
        "memory_product": fmt["memory_product"], "memory_sampling": fmt["memory_sampling"],
        "llr_endpoint": qmax / float(fmt["llr_scale"]), "qmax": qmax, "edge_message_bits": signed_message,
        "prior_bits": bits, "stored_marginal_bits": signed_message, "effective_prior_bits": signed_message,
        "accumulator_bits": 1 + accumulator.bit_length(),
        "extrinsic_subtraction_bits": 1 + (accumulator + qmax).bit_length(),
        "extrinsic_after_cancellation_bits": 1 + (degree * qmax).bit_length(),
        "effective_prior_before_saturation_bits": 1 + (qmax + 2 * max_product).bit_length(),
        "memory_mode_count": len(modes), "memory_mode_index_bits": selected_bits,
        "memory_coefficient_bits": max_coefficient.bit_length(),
        "memory_subsequent_coefficient_bits": max(k for _, k, _ in modes).bit_length(),
        "memory_fractional_bits": max(scale, initial[0]).bit_length() - 1,
        "memory_subsequent_fractional_bits": scale.bit_length() - 1,
        "memory_initial_fractional_bits": 3, "memory_initial_beta": 7,
        "memory_partial_product_bits": max_partial.bit_length(),
        "memory_unshifted_partial_product_bits": before_truncation.bit_length(),
        "memory_exact_rounding_numerator_bits": max_exact_numerator.bit_length(),
        "memory_accumulator_bits": 1 + max_product.bit_length(),
        "n_edges": edges, "n_variables": variables, "n_checks": checks,
        "v2c_logical_payload_bits": edges * signed_message,
        "c2v_logical_payload_bits": edges * signed_message,
        "prior_logical_storage_bits": variables * bits,
        "marginal_logical_storage_bits": variables * signed_message,
        "memory_mode_index_logical_storage_bits": variables * selected_bits,
        "memory_coefficient_direct_logical_storage_bits": variables * max_coefficient.bit_length(),
        "conceptual_total_payload_and_storage_bits": 2 * edges * signed_message
            + variables * (bits + signed_message + selected_bits),
        "hardware_model": "conceptual logical datapath; CNU tuple interface shares minima",
        **arithmetic_structure,
    }
    nominal_mean = sum((1 - k / denominator) * prob for denominator, k, prob in modes)
    nominal_var = sum(((1 - k / denominator) - nominal_mean) ** 2 * prob
                      for denominator, k, prob in modes)
    response = []
    for phase, denominator, k, prob in legs:
        for operand in range(-qmax, qmax + 1):
            value = memory_product(operand, k, denominator, fmt["memory_product"])
            exact = memory_product(operand, k, denominator, "exact")
            response.append({
                **point.row, "kind": "state_transition", "relay_phase": phase, "memory_scale": denominator,
                "beta": k, "nominal_gamma": 1 - k / denominator, "nominal_probability": prob,
                "nominal_gamma_mean": nominal_mean, "nominal_gamma_variance": nominal_var,
                "operand": operand, "memory_product": value, "exact_product": exact,
                "product_difference": value - exact, "effective_gamma": (operand - value) / operand
                    if operand else None,
            })
    return storage, response


def diagnostic_rows(point):
    totals = defaultdict(Counter)
    occupancy = defaultdict(Counter)
    coefficient_counts = defaultdict(Counter)
    traces = []
    seen = set()
    for directory, _ in point.stages:
        paths = sorted(directory.glob("diagnostic-*.jsonl"))
        for probe_file in (directory / "probes.jsonl", directory / "diagnostics.jsonl"):
            if probe_file.is_file():
                paths.append(probe_file)
        for path in paths:
            with path.open() as stream:
                for line in stream:
                    item = json.loads(line)
                    shot_id, outcome = int(item["shot_id"]), item["outcome"]
                    if isinstance(outcome, int):
                        outcome = OUTCOMES[outcome]
                    if item.get("trajectory"):
                        traces.append({
                            **point.row, "shot_id": shot_id, "outcome": outcome,
                            **{name: item[name] for name in (
                                "trajectory", "unsatisfied_check_support", "variable_support",
                                "reference", "category",
                            ) if name in item},
                        })
                    # Sampled diagnostics and matched cohort replays may overlap.
                    if (shot_id, outcome) in seen:
                        continue
                    seen.add((shot_id, outcome))
                    counts = totals[outcome]
                    counts["diagnostic_shots"] += 1
                    stats = item.get("diagnostics", item)
                    for name, value in stats.items():
                        if name in {"shot_id", "outcome", "iterations", "leg", "unsatisfied", "qmax"}:
                            continue
                        if isinstance(value, (int, float)):
                            if name.startswith("max_"):
                                counts[name] = max(counts[name], value)
                            else:
                                counts[name] += value
                    for direction in ("v2c", "c2v"):
                        levels = stats.get(f"{direction}_occupancy")
                        if not levels:
                            continue
                        qmax = int(stats["qmax"])
                        if len(levels) != 2 * qmax + 1 or any(n < 0 for n in levels):
                            raise ValueError(f"Invalid level occupancy in {path}")
                        occupancy[outcome, direction].update(dict(zip(range(-qmax, qmax + 1), levels)))
                    if "beta_counts_initial" in stats and "beta_counts_subsequent" in stats:
                        for phase in ("initial", "subsequent"):
                            coefficient_counts[outcome, phase].update(stats[f"beta_counts_{phase}"])
                    else:
                        coefficient_counts[outcome, "all"].update(stats.get("beta_counts", {}))
    quantization, memory = [], []
    priors = point.metadata.get("prior_quantization")
    if priors is not None:
        row = {**point.row, "kind": "priors", **priors}
        if "prior_clipped_count" in priors:
            row["prior_saturation_fraction"] = proportion(priors["prior_clipped_count"], priors["variables"])
            row["prior_at_limit_fraction"] = proportion(priors["prior_at_qmax_count"], priors["variables"])
        quantization.append(row)
    for outcome, counts in sorted(totals.items()):
        base = {**point.row, "outcome": outcome}
        variables = counts["variable_updates"]
        quantization.append({
            **base, "kind": "summary", **counts,
            "stored_marginal_saturation_rate": proportion(counts["marginal_saturated"], variables),
            "effective_prior_saturation_rate": proportion(counts["effective_prior_saturated"], variables),
            "effective_prior_clipping_rate": proportion(counts["effective_prior_clipped"], variables)
                if "effective_prior_clipped" in counts else None,
            "full_marginal_zero_rate": proportion(counts["marginal_zero"], variables),
        })
        for direction in ("v2c", "c2v"):
            levels = occupancy.get((outcome, direction))
            if not levels:
                continue
            total = sum(levels.values())
            limit = max(levels)
            quantization.append({
                **base, "kind": "message_summary", "direction": direction, "updates": total,
                "zero_rate": proportion(levels[0], total),
                "at_limit_rate": proportion(levels[-limit] + levels[limit], total),
                "distinct_levels": sum(count > 0 for count in levels.values()),
                "available_levels": len(levels),
            })
            quantization.extend(
                {**base, "kind": "occupancy", "direction": direction, "level": level,
                 "count": count, "fraction": proportion(count, total)}
                for level, count in sorted(levels.items())
            )
        memory.append({
            **base, "kind": "summary", **counts,
            "cancellation_rate": proportion(counts["memory_cancellations"], variables),
            "effective_prior_abs_mean": proportion(counts["effective_prior_abs_sum"], variables),
            "memory_saturation_rate": proportion(counts["effective_prior_saturated"], variables),
            "memory_clipping_rate": proportion(counts["effective_prior_clipped"], variables)
                if "effective_prior_clipped" in counts else None,
            "product_truncation_rate": proportion(counts["memory_product_truncations"], 2 * variables),
            "mean_product_abs_error": proportion(counts["memory_product_abs_error_sum"], 2 * variables),
        })
        for phase in ("initial", "subsequent", "all"):
            coefficients = coefficient_counts[outcome, phase]
            total = sum(coefficients.values())
            for entry, count in sorted(coefficients.items()):
                scale, coefficient = (int(x) for x in entry.split(":"))
                memory.append({
                    **base, "kind": "empirical_beta", "relay_phase": phase,
                    "memory_scale": scale, "beta": coefficient,
                    "nominal_gamma": 1 - coefficient / scale, "count": count,
                    "fraction": proportion(count, total),
                })
    return quantization, memory, traces


def runtime_rows(point):
    rows = []
    for directory, info in point.stages:
        timing = directory / "timing.npz"
        if not timing.is_file():
            continue
        with np.load(timing, allow_pickle=False) as data:
            seconds = data["seconds"]
            steps = data["iterations"]
            shots = data["shot_id"]
            measured = "executed_iterations" in data.files
            executed = data["executed_iterations"] if measured else steps
            environment = (json.loads(data["timing_environment"].item())
                           if "timing_environment" in data.files else info.get("timing_environment", {}))
        if (seconds.ndim != 1 or steps.shape != seconds.shape or shots.shape != seconds.shape
                or executed.shape != seconds.shape or np.any((executed < 0) | (executed > steps))
                or np.any(~np.isfinite(seconds)) or np.any(seconds < 0) or not len(seconds)):
            raise ValueError(f"Invalid timing sample in {timing}")
        q = np.quantile(seconds, tuple(QUANTILES.values()))
        elapsed = float(seconds.sum())
        rows.append({
            **point.row, "stage_start": int(info.get("start", 0)), "timed_shots": len(seconds),
            "mean_seconds": float(seconds.mean()),
            **{f"{label}_seconds": float(val) for label, val in zip(QUANTILES, q)},
            "max_seconds": float(seconds.max()), "total_seconds": elapsed,
            "algorithmic_iterations": int(steps.sum()),
            "executed_iterations": int(executed.sum()) if measured else None,
            "seconds_per_algorithmic_iteration": proportion(elapsed, int(steps.sum())),
            "seconds_per_executed_iteration": proportion(elapsed, int(executed.sum())),
            "iteration_time_denominator": "executed_sweeps" if measured else "recorded_iterations",
            "shots_per_second": proportion(len(seconds), elapsed),
            "timing_environment": json.dumps(environment, sort_keys=True),
        })
    return rows


@contextmanager
def atomic_text(path):
    with tempfile.NamedTemporaryFile(
        dir=path.parent, mode="w", newline="", encoding="utf-8", delete=False,
    ) as stream:
        temporary = Path(stream.name)
        try:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_csv(path, rows, initial=()):
    fields = dict.fromkeys(initial)
    for row in rows:
        fields.update(dict.fromkeys(row))
    with atomic_text(path) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def analyze(roots, output, diagnostic_seed, diagnostic_limit):
    points = discover(roots)
    summaries, finite, logical, quantization, memory, formats, runtime = ([] for _ in range(7))
    output.mkdir(parents=True, exist_ok=True)
    format_cache = set()
    distribution_fields = ("physical_error_rate", "configuration", "family", "kind",
                           "outcome", "value", "count")
    with atomic_text(output / "iteration_leg_distributions.csv") as histogram_stream, atomic_text(
        output / "diagnostic_trajectories.jsonl"
    ) as trace_stream:
        histogram_writer = csv.DictWriter(histogram_stream, fieldnames=distribution_fields)
        histogram_writer.writeheader()
        for point in points:
            row, budget, observable, distribution = summarize(point)
            summaries.append(row)
            finite.extend(budget)
            logical.extend(observable)
            histogram_writer.writerows(distribution)
            hw, mr = hardware_and_response(point)
            formats.append(hw)
            memory_format = point.label, json.dumps(point.metadata["format"], sort_keys=True)
            if mr and memory_format not in format_cache:
                format_cache.add(memory_format)
                memory.extend(dict(item, physical_error_rate=None) for item in mr)
            quant, coeff, traces = diagnostic_rows(point)
            quantization.extend(quant)
            memory.extend(coeff)
            for item in traces:
                trace_stream.write(json.dumps(item) + "\n")
            runtime.extend(runtime_rows(point))
    paired, transitions, selected = pairs(
        points, {(row["physical_error_rate"], row["configuration"]): row for row in summaries},
        diagnostic_seed, diagnostic_limit,
    )
    files = {
        "summary": (summaries, ()),
        "finite_budget_summary": (finite, ("budget",)),
        "observable_summary": (logical, ("observable",)),
        "paired_comparisons": (paired, ("reference", "metric", "matched_shots")),
        "outcome_transitions": (transitions, ("reference", "reference_outcome", "candidate_outcome", "count")),
        "diagnostic_cohorts": (selected, ("reference", "category", "shot_id", "reference_outcome", "candidate_outcome")),
        "scaling_summary": (scaling(summaries), ("metric", "p_low", "p_high")),
        "quantization_diagnostics": (quantization, ("kind",)),
        "memory_diagnostics": (memory, ("kind",)),
        "hardware_formats": (formats, ("arithmetic",)),
        "runtime_summary": (runtime, ("timed_shots", "mean_seconds")),
    }
    for name, (rows, fields) in files.items():
        write_csv(output / f"{name}.csv", rows, ("physical_error_rate", "configuration", *fields))
    metadata = {
        "schema": "integer_relay_bp_report_v1",
        "run_complete": all(row["run_complete"] for row in summaries),
        "numeric_environment": {"numpy": np.__version__, "scipy": scipy.__version__},
        "point_manifests": [info for point in points for _, info in point.stages],
        "outcome_codes": dict(enumerate(OUTCOMES)),
        "probability_unit": "one evaluated BB144 memory shot; no per-round or per-qubit normalization",
        "block_logical_error": "wrong convergence divided by all shots; nonconverged logical outcomes excluded",
        "failure": "wrong convergence or nonconvergence divided by all shots",
        "convergence_leg": "initial leg is 1; a nonconverged shot has no convergence leg (encoded as 0)",
        "relay_legs_executed": "derived from completed iterations and the initial and subsequent leg budgets",
        "rate_uncertainty": "exact Clopper-Pearson; one-sided 95% bounds for zero/all events",
        "scaling_uncertainty": "simultaneous 97.5% exact rate intervals; infinite slopes indicate unidentifiable bounds",
        "paired_uncertainty": "exact McNemar; paired multinomial bootstrap or exact simultaneous bounds for rare cells",
        "holm_families": "one report stage and experiment family, reference, endpoint over p and candidate configurations",
        "diagnostic_sampling": {"seed": diagnostic_seed, "max_per_ordered_outcome_pair": diagnostic_limit},
        "cpu_timing": "matched single-thread timing subset; counts logical iterations and physical sweeps when instrumented",
        "integer_memory_transition": "Lambda = clamp(P_beta(L) + R_prev - P_beta(R_prev), -Qmax, Qmax)",
        "limits": "finite-p data and finite iteration budgets cannot identify an asymptotic error floor",
    }
    with atomic_text(output / "experiment_metadata.json") as stream:
        json.dump(metadata, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--additional-root", action="append", default=[], type=Path,
                        help="Append an adjacent, nonoverlapping extended-statistics stage")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--diagnostic-seed", default=20261210, type=int)
    parser.add_argument("--diagnostic-limit", default=4, type=int,
                        help="Maximum matched diagnostic shot IDs per p, candidate and ordered outcome pair")
    args = parser.parse_args()
    if not 0 <= args.diagnostic_seed < 2**64 or args.diagnostic_limit < 0:
        parser.error("invalid diagnostic seed or limit")
    rows = analyze([args.root, *args.additional_root], args.output,
                   args.diagnostic_seed, args.diagnostic_limit)
    print(json.dumps({
        "points": len(rows), "complete_points": sum(row["run_complete"] for row in rows),
        "decoded_records": sum(row["shots"] for row in rows), "output": str(args.output),
    }))


if __name__ == "__main__":
    main()
