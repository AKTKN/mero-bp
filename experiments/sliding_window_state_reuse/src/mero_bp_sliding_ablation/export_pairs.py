"""Matched endpoint and work exports on audited physical-shot prefixes."""

from __future__ import annotations

import csv
import math
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from .analysis_reader import ArmData, StageData
from .analysis_stats import BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, exact_interval, stable_rng

DIAGNOSTIC_SHOTS = 10_000
BATCH_ROWS = 65_536
INT64_MAX = np.iinfo(np.int64).max
PRIMARY = (
    ("message_reuse", "cold", "messages"),
    ("clock_continuation", "messages", "messages_global_clock"),
    ("history_transport", "messages_global_clock", "full_state"),
    ("full_policy_vs_cold", "cold", "full_state"),
)
STANDARD_ALIASES = {"messages_global_clock", "full_state", "full_state_boundary_reset"}
STRATA = (
    "both_operational_success",
    "only_baseline_operational_success",
    "only_alternative_operational_success",
    "both_operational_failure",
)
METRICS = (
    ("total_iterations", "sweeps"),
    ("max_window_iterations", "max_window_sweeps"),
    ("edge_outputs", None),
    ("invalid_commits", "invalid_commits"),
)
ACTIVE_FIELDS = (
    "outcome",
    "prediction",
    "sweeps",
    "max_window_sweeps",
    "invalid_commits",
    "invalid_checks",
    "pulses",
    "relay_resets",
    "real_history_samples",
    "padded_history_samples",
)
SIDE_FIELDS = (
    "arm_id", "stage", "configuration", "transfer_mode", "clock_policy", "window", "stride", "cap",
)
IDENTITY_FIELDS = (
    "pair_id", "stage", "contrast", "sample_set_id", "decoder_family", "repetitions",
    *(f"{side}_{field}" for side in ("baseline", "alternative") for field in SIDE_FIELDS),
    "N", "first_shot_id", "exclusive_last_shot_id", "active_semantic_mismatch_shots",
)
COMPARISON_FIELDS = (
    *IDENTITY_FIELDS, "metric", "both_success", "baseline_fails_alternative_succeeds",
    "baseline_succeeds_alternative_fails", "both_fail", "baseline_rate", "alternative_rate",
    "difference_alternative_minus_baseline", "bootstrap_ci95_low", "bootstrap_ci95_high",
    "conservative_ci95_low", "conservative_ci95_high", "mcnemar_exact_p",
)
WORK_FIELDS = (
    *IDENTITY_FIELDS, "metric", "outcome_group", "group_N", "baseline_sum", "alternative_sum",
    "baseline_mean", "alternative_mean", "difference_sum", "mean_difference", "difference_std",
    "min_difference", "median_difference", "p90_difference", "p95_difference",
    "p99_difference", "p999_difference", "max_difference", "improved_count",
    "unchanged_count", "degraded_count", "improved_fraction", "unchanged_fraction",
    "degraded_fraction",
)
HISTOGRAM_FIELDS = (
    "pair_id", "metric", "outcome_group", "group_N", "difference_lower_inclusive",
    "difference_upper_inclusive", "frequency",
)

# Singletons for magnitudes below 64, then four integer bins per octave.
MAGNITUDE_STARTS = np.asarray(
    [*range(1, 64), *(2**k + j * 2**(k - 2) for k in range(6, 63) for j in range(4))],
    dtype=np.int64,
)


@dataclass(frozen=True)
class Pair:
    stage: str
    contrast: str
    baseline: ArmData
    alternative: ArmData
    limit: int | None = None

    @property
    def n(self):
        value = min(self.baseline.prefix, self.alternative.prefix)
        return value if self.limit is None else min(value, self.limit)


def _by_configuration(stage):
    result = {}
    if stage is not None:
        for arm, data in stage.arms.items():
            if arm.decoder_family == "standard" and arm.transfer_mode in STANDARD_ALIASES:
                continue
            result.setdefault(arm.configuration, {}).setdefault(
                arm.decoder_family, {}
            )[arm.transfer_mode] = data
    return result


def _primary_pairs(label, configurations, prefix="", limit=None):
    for families in configurations.values():
        for modes in families.values():
            for kind, baseline, alternative in PRIMARY:
                if baseline in modes and alternative in modes:
                    yield Pair(label, prefix + kind, modes[baseline], modes[alternative], limit)


def _diagnostic_pairs(label, measured, controls, limit=None):
    for config, families in measured.items():
        for family, modes in families.items():
            parent = controls.get(config, {}).get(family, {})
            dense = "messages" if family == "standard" else "full_state"
            for kind, baseline, alternative in (
                ("marginal_seed_vs_cold", "cold", "marginal_seed"),
                ("marginal_seed_vs_messages", "messages", "marginal_seed"),
                ("boundary_history_reset", "full_state", "full_state_boundary_reset"),
                ("active_skipping", dense, "full_state_active"),
            ):
                if baseline in parent and alternative in modes:
                    yield Pair(label, kind, parent[baseline], modes[alternative], limit)


def _plan(stages):
    main = _by_configuration(stages.get("main"))
    for label in ("main", "pilot", "smoke"):
        configurations = _by_configuration(stages.get(label))
        yield from _primary_pairs(label, configurations)
        if label == "smoke":
            yield from _diagnostic_pairs(label, configurations, configurations)

    diagnostics = stages.get("diagnostics")
    if diagnostics is None:
        return
    measured = _by_configuration(diagnostics)
    limit = min(DIAGNOSTIC_SHOTS, diagnostics.prefix)
    yield from _diagnostic_pairs("diagnostics", measured, main, limit)
    sensitivity = {**main, **measured}
    for config in main.keys() & measured.keys():
        # The central diagnostic configuration can contain only diagnostic
        # arms. Merge its roster so the main arms supply the matched controls.
        sensitivity[config] = {
            family: {**main[config].get(family, {}), **measured[config].get(family, {})}
            for family in dict.fromkeys((*main[config], *measured[config]))
        }
    yield from _primary_pairs("diagnostics", sensitivity, "sensitivity_", limit)
    for config, families in measured.items():
        for baseline_config, baselines in main.items():
            if baseline_config == config:
                continue
            for family, modes in families.items():
                for mode, alternative in modes.items():
                    baseline = baselines.get(family, {}).get(mode)
                    if baseline is not None:
                        yield Pair("diagnostics", "window_cap_sensitivity", baseline, alternative, limit)


def _blocks(n):
    for first in range(0, n, BATCH_ROWS):
        yield slice(first, min(first + BATCH_ROWS, n))


def _validate_and_count(pair):
    a, b = pair.baseline, pair.alternative
    if (
        a.manifest.sample_set_id != b.manifest.sample_set_id
        or a.manifest.repetitions != b.manifest.repetitions
        or a.arm.decoder_family != b.arm.decoder_family
        or not 0 < pair.n <= min(len(a.shots), len(b.shots))
    ):
        raise ValueError(f"Paired comparison has incompatible identities: {pair.contrast}")
    contingency = {metric: np.zeros(4, dtype=np.int64) for metric in ("E", "U", "F")}
    strata = np.empty(pair.n, dtype=np.uint8)
    mismatch_count = 0 if pair.contrast == "active_skipping" else None
    for block in _blocks(pair.n):
        left, right = a.shots[block], b.shots[block]
        # StageData has placed each audited row at its exact global shot ID;
        # this slice is the common contiguous ID range, independent of row order.
        if not np.array_equal(left["truth"], right["truth"]):
            raise ValueError(
                f"Observable truth disagrees for sample set {a.manifest.sample_set_id}, "
                f"global IDs [{block.start}, {block.stop})"
            )
        for metric, select in (("E", 1), ("U", 2), ("F", 3)):
            groups = 2 * ((left["outcome"] & select) != 0).astype(np.uint8)
            groups += (right["outcome"] & select) != 0
            contingency[metric] += np.bincount(groups, minlength=4)
            if metric == "F":
                strata[block] = groups
        if mismatch_count is not None:
            mismatches = np.zeros(len(left), dtype=bool)
            for field in ACTIVE_FIELDS:
                mismatches |= left[field] != right[field]
            mismatch_count += int(np.count_nonzero(mismatches))
    if any(int(counts.sum()) != pair.n for counts in contingency.values()):
        raise ValueError("A paired contingency does not cover its common physical IDs")
    return contingency, strata, mismatch_count


def _identity(pair, pair_id, mismatch_count):
    a, b = pair.baseline, pair.alternative
    row = {
        "pair_id": pair_id,
        "stage": pair.stage,
        "contrast": pair.contrast,
        "sample_set_id": a.manifest.sample_set_id,
        "decoder_family": a.arm.decoder_family,
        "repetitions": a.manifest.repetitions,
    }
    for side, data in (("baseline", a), ("alternative", b)):
        record = data.identity
        arm_id = "/".join(
            str(record[field]) for field in ("stage", "configuration", "decoder_family", "transfer_mode")
        )
        row[f"{side}_arm_id"] = arm_id
        row.update({f"{side}_{field}": record[field] for field in SIDE_FIELDS if field != "arm_id"})
    return {
        **row,
        "N": pair.n, "first_shot_id": 0, "exclusive_last_shot_id": pair.n,
        "active_semantic_mismatch_shots": mismatch_count,
    }


def _comparison(identity, metric, counts):
    n = identity["N"]
    neither, right_only, left_only, both = map(int, counts)
    key = (
        identity["stage"], identity["contrast"], identity["sample_set_id"],
        identity["baseline_arm_id"], identity["alternative_arm_id"], n, metric,
    )
    draws = stable_rng(key).multinomial(n, counts / n, size=BOOTSTRAP_REPLICATES)
    low, high = np.quantile((draws[:, 1] - draws[:, 2]) / n, [0.025, 0.975])
    a_low, a_high = exact_interval(left_only, n, 0.975)
    b_low, b_high = exact_interval(right_only, n, 0.975)
    discordant = left_only + right_only
    return {
        **identity,
        "metric": metric,
        "both_success": neither,
        "baseline_fails_alternative_succeeds": left_only,
        "baseline_succeeds_alternative_fails": right_only,
        "both_fail": both,
        "baseline_rate": (left_only + both) / n,
        "alternative_rate": (right_only + both) / n,
        "difference_alternative_minus_baseline": (right_only - left_only) / n,
        "bootstrap_ci95_low": float(low),
        "bootstrap_ci95_high": float(high),
        "conservative_ci95_low": b_low - a_high,
        "conservative_ci95_high": b_high - a_low,
        "mcnemar_exact_p": float(binomtest(right_only, discordant).pvalue) if discordant else 1.0,
    }


def _work(shots, field):
    if field is not None:
        return shots[field].astype(np.int64)
    c2v, v2c = shots["c2v"], shots["v2c"]
    limit = np.uint64(INT64_MAX)
    if np.any(c2v > limit) or np.any(v2c > limit - c2v):
        raise ValueError("Per-shot actual edge work exceeds signed difference storage")
    return (c2v + v2c).astype(np.int64)


def _exact_sum(values):
    if len(values) == 0:
        return 0
    if int(values.max()) <= INT64_MAX // len(values):
        return int(values.sum(dtype=np.int64))
    return sum(map(int, values))


def _work_difference(pair, field, groups):
    differences = np.empty(pair.n, dtype=np.int64)
    baseline = [0] * 4
    alternative = [0] * 4
    for block in _blocks(pair.n):
        a = _work(pair.baseline.shots[block], field)
        b = _work(pair.alternative.shots[block], field)
        differences[block] = b - a
        group = groups[block]
        for i in range(4):
            mask = group == i
            baseline[i] += _exact_sum(a[mask])
            alternative[i] += _exact_sum(b[mask])
    return differences, baseline, alternative


def _histogram(values):
    center = len(MAGNITUDE_STARTS)
    histogram = np.zeros(2 * center + 1, dtype=np.int64)
    for block in _blocks(len(values)):
        subset = values[block]
        indices = np.searchsorted(MAGNITUDE_STARTS, np.abs(subset), side="right")
        bins = np.where(subset < 0, center - indices, center + indices)
        histogram += np.bincount(bins, minlength=len(histogram))
    if int(histogram.sum()) != len(values):
        raise ValueError("Paired work histogram lost physical shots")
    return histogram


def _bin_bounds(index, center):
    if index == center:
        return 0, 0
    magnitude = abs(index - center) - 1
    low = int(MAGNITUDE_STARTS[magnitude])
    high = int(MAGNITUDE_STARTS[magnitude + 1]) - 1 if magnitude + 1 < center else INT64_MAX
    return (-high, -low) if index < center else (low, high)


def _work_summary(identity, metric, group, values, total_a, total_b, hist_writer):
    n = len(values)
    total_diff = total_b - total_a
    mean = total_diff / n if n else None
    histogram = _histogram(values)
    center = len(MAGNITUDE_STARTS)
    improved = int(histogram[:center].sum())
    unchanged = int(histogram[center])
    degraded = int(histogram[center + 1:].sum())
    for index in np.flatnonzero(histogram):
        first, last = _bin_bounds(int(index), center)
        hist_writer.writerow({
            "pair_id": identity["pair_id"], "metric": metric, "outcome_group": group,
            "group_N": n, "difference_lower_inclusive": first,
            "difference_upper_inclusive": last, "frequency": int(histogram[index]),
        })
    quantiles = [None] * 7
    std = None
    if n:
        if n > 1:
            def sum_squares(block):
                centered = values[block] - mean
                np.square(centered, out=centered)
                return float(centered.sum())

            std = math.sqrt(math.fsum(sum_squares(block) for block in _blocks(n)) / (n - 1))
        # Integer arithmetic avoids floating rounding at exact rank boundaries.
        ordinals = [0, *((numerator * n + 999) // 1000 - 1
                         for numerator in (500, 900, 950, 990, 999, 1000))]
        values.partition(ordinals)
        quantiles = [int(values[i]) for i in ordinals]
    return {
        **identity,
        "metric": metric, "outcome_group": group, "group_N": n,
        "baseline_sum": total_a, "alternative_sum": total_b,
        "baseline_mean": total_a / n if n else None,
        "alternative_mean": total_b / n if n else None,
        "difference_sum": total_diff, "mean_difference": mean, "difference_std": std,
        **dict(zip(
            ("min_difference", "median_difference", "p90_difference", "p95_difference",
             "p99_difference", "p999_difference", "max_difference"),
            quantiles, strict=True,
        )),
        "improved_count": improved, "unchanged_count": unchanged, "degraded_count": degraded,
        "improved_fraction": improved / n if n else None,
        "unchanged_fraction": unchanged / n if n else None,
        "degraded_fraction": degraded / n if n else None,
    }


def write_pairs(stages: Mapping[str, StageData], output: str | Path):
    """Write comparisons and one signed-work distribution per pair/metric/stratum."""
    output = Path(output)
    files = (
        ("paired_comparisons.csv", COMPARISON_FIELDS),
        ("paired_work_differences.csv", WORK_FIELDS),
        ("paired_work_difference_histograms.csv", HISTOGRAM_FIELDS),
    )
    pairs = 0
    flagged_active_pairs = 0
    with ExitStack() as stack:
        writers = []
        for name, fields in files:
            writer = csv.DictWriter(
                stack.enter_context((output / (name + ".tmp")).open("w", newline="", encoding="utf-8")),
                fieldnames=fields,
                lineterminator="\n",
            )
            writer.writeheader()
            writers.append(writer)
        outcomes, work, histogram = writers
        for pair in _plan(stages):
            if pair.n == 0:
                continue
            pairs += 1
            counts, groups, mismatch_count = _validate_and_count(pair)
            flagged_active_pairs += bool(mismatch_count)
            identity = _identity(pair, f"P{pairs:04d}", mismatch_count)
            outcomes.writerows(_comparison(identity, metric, value) for metric, value in counts.items())
            for metric, field in METRICS:
                delta, total_a, total_b = _work_difference(pair, field, groups)
                for i, label in enumerate(STRATA):
                    work.writerow(_work_summary(
                        identity, metric, label, delta[groups == i], total_a[i], total_b[i], histogram
                    ))
                work.writerow(_work_summary(
                    identity, metric, "all", delta, sum(total_a), sum(total_b), histogram
                ))
    for name, _ in files:
        (output / (name + ".tmp")).replace(output / name)
    return {"pairs": pairs, "active_pairs_with_semantic_discrepancies": flagged_active_pairs}


def data_dictionary():
    return f"""## Matched decoder comparisons

The pair ID `pair_id` identifies a comparison within this export. The
`stage` is the comparison cohort, `contrast` specifies the intervention or
geometry change, and `sample_set_id`, `decoder_family` and `repetitions`
identify the paired physical population and decoder family, with repetitions
measured in physical extraction rounds. Fields prefixed with `baseline_` or `alternative_` carry that arm's ID, source stage,
configuration, transfer mode, clock policy, window width and commit stride in
detector blocks, and cap in sweeps per window. `N` counts paired physical shots. `first_shot_id` and
`exclusive_last_shot_id` define the common half-open global-ID range.
Endpoints are indexed by validated global IDs, and exact truth equality is
checked across the common range. Diagnostics and sensitivity comparisons
use at most the first {DIAGNOSTIC_SHOTS:,} common main and diagnostic IDs.
The smoke, pilot and main comparisons retain distinct comparison cohorts.
Redundant standard min-sum aliases are omitted.
`active_semantic_mismatch_shots` counts shots with any disagreement in
prediction, outcomes, sweeps, maximum window sweeps, invalid-commit/check
counts, intervention counters or history exposure for active versus dense
comparisons. It is blank for other contrasts.

### paired_comparisons.csv

`metric` gives the failure indicator per physical shot. E is a logical
observable mismatch, U is any invalid commit, and F is E OR U.
`both_success`, `baseline_fails_alternative_succeeds`,
`baseline_succeeds_alternative_fails`, and `both_fail` partition `N` for
that metric. The two arm rates and
`difference_alternative_minus_baseline` are block probabilities.
`bootstrap_ci95_low/high` are nominal percentile intervals with
{BOOTSTRAP_REPLICATES:,} draws of whole paired shots via their four-category
multinomial count law. The seed is derived from {BOOTSTRAP_SEED} and the
comparison identities. `conservative_ci95_low/high` combine 97.5%
Clopper–Pearson bounds on the two discordant proportions with a Bonferroni
guarantee. `mcnemar_exact_p` is the two-sided exact binomial p-value on
discordances and equals one in their absence. Intervals and p-values are
unadjusted across contrasts.

### paired_work_differences.csv

`metric` is total completed sweeps, maximum window sweeps within a shot,
actual edge outputs (C2V + V2C scalar computations), or invalid commit
events. `outcome_group` is all shots or one of four mutually exclusive
strata defined by **operational** success (F = 0) of each arm. `group_N`
counts shots in the stratum, and is the denominator for means and fractions.
`baseline_sum`, `alternative_sum` and `difference_sum` are integer totals.
The corresponding means and `mean_difference` are per physical shot.
Differences are alternative minus baseline. `difference_std` uses the sample
standard deviation. Reported minima, maxima, and median/p90/p95/p99/p99.9
values use exact unbinned differences and the nearest-rank convention.
Improved, unchanged and degraded counts and fractions mean differences
below, equal to or above zero respectively. Empty strata have zero totals
and counts and blank moments/quantiles/fractions. Standard deviation is
also blank when `group_N` is one. Work summaries are empirical point
estimates with complete physical shots as the statistical unit.

### paired_work_difference_histograms.csv

Each row records `frequency` in the closed integer interval
[`difference_lower_inclusive`, `difference_upper_inclusive`] for a
`pair_id`, `metric`, and `outcome_group`, with denominator `group_N`.
Only occupied bins are emitted. Zero and differences with magnitude below
64 have singleton bins, and each later power-of-two magnitude range has
four bins, reflected across zero for negative differences. Summary
quantiles and moments come from the raw differences before binning.
"""
