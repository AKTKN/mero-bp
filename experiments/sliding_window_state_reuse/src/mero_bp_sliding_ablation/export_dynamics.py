"""Intervention, commit and workload exports from audited observations."""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CHUNK = 65_536
TAIL_PERCENTAGES = (1, 5, 10)
OUTCOMES = ("E0_U0", "E1_U0", "E0_U1", "E1_U1")
COMMON = (
    "stage", "sample_set_id", "configuration", "decoder_family", "transfer_mode", "clock_policy",
    "window", "stride", "cap", "repetitions", "physical_shots", "first_shot_id",
    "exclusive_last_shot_id",
)
EXPOSURE = (
    "clock_grain", "scope", "measure", "phase", "intervention_ordinal", "first_schedule_sweep",
    "last_schedule_sweep", "termination_schedule_sweep", "elapsed_sweeps_since_intervention",
    "numerator", "denominator", "denominator_unit", "value", "source",
)
ALIGNED = (
    "scope", "window_class", "phase", "intervention_ordinal", "schedule_sweep",
    "elapsed_sweeps_since_intervention", "windows_in_group", "at_risk_windows",
    "windows_exposed_at_interval_start", "full_convergence_events", "capped_unsuccessful",
    "cap_hits", "terminations", "valid_commit_terminations", "invalid_commit_terminations",
    "full_convergence_hazard",
)
COMMIT = (
    "measure", "scope", "window_index", "window_class", "count_value", "numerator", "denominator",
    "denominator_unit", "value",
)
WORK = (
    "measure", "grain", "metric", "group", "top_percent", "threshold", "observations",
    "numerator", "denominator", "value", "source",
)
BACKLOG = (
    "work_unit", "service_budget", "ordered_windows", "physical_streams", "mean_backlog",
    "max_backlog", "p95_backlog", "p99_backlog", "recovery_episode_count",
    "mean_recovery_windows", "p95_recovery_windows", "max_recovery_windows",
)
AVAILABILITY = ("product", "quantity", "status", "source_fields", "missing_source_fields", "reason")


def _chunks(shots):
    for start in range(0, len(shots), CHUNK):
        yield shots[start:start + CHUNK]


def _counts(shots, field):
    tally = Counter()
    for rows in _chunks(shots):
        bins = np.bincount(rows[field].astype(np.intp))
        tally.update({int(i): int(bins[i]) for i in np.flatnonzero(bins)})
    return tally


def _identity(arm):
    return {
        **arm.identity, "physical_shots": arm.prefix, "first_shot_id": 0,
        "exclusive_last_shot_id": arm.prefix,
    }


def _ratio(num, denom):
    return num / denom if denom else None


def _total(counts):
    return sum(i * n for i, n in counts.items())


@dataclass(frozen=True)
class Schedule:
    initial: int
    length: int

    def ordinal(self, sweeps):
        # A sweep at the boundary belongs to the phase that completed it. The
        # next intervention runs before the next sweep, not when the old sweep stops.
        return max(0, (sweeps - self.initial + self.length - 1) // self.length)

    def interval(self, ordinal):
        if not ordinal:
            return 1, self.initial
        first = self.initial + (ordinal - 1) * self.length + 1
        return first, first + self.length - 1


SCHEDULES = {"prior_tilt": Schedule(60, 6), "relay": Schedule(80, 60)}


def _phase(family, ordinal):
    if not ordinal:
        return "initial"
    if family == "relay":
        return "relay_leg"
    if ordinal <= 120:
        return "phase_1"
    if ordinal <= 1000:
        return "phase_2"
    return "phase_3"


def _sweeps_in(counts, first, last=None):
    return sum(
        max(0, (n if last is None else min(n, last)) - first + 1) * count
        for n, count in counts.items()
    )


def _exposure_row(identity, measure, numerator, denominator, denominator_unit, *, grain, scope,
                  source, **metadata):
    return {
        **identity, "clock_grain": grain, "scope": scope, "measure": measure,
        **metadata, "numerator": numerator, "denominator": denominator,
        "denominator_unit": denominator_unit, "value": _ratio(numerator, denominator),
        "source": source,
    }


def _intervention(arm):
    identity = _identity(arm)
    def availability(quantity, status, fields, missing, reason):
        return {
            **identity, "product": "intervention", "quantity": quantity, "status": status,
            "source_fields": fields, "missing_source_fields": missing, "reason": reason,
        }

    family, clock = arm.arm.decoder_family, arm.arm.clock_policy
    if family not in SCHEDULES:
        return [], [], [availability(
            "bias pulses, history and relay resets", "not_applicable", "",
            "", "Standard min-sum has no PriorTilt or Relay intervention schedule.",
        )]
    schedule = SCHEDULES[family]
    metric = "pulses" if family == "prior_tilt" else "relay_resets"
    native_name = "prior_bias_pulses_applied" if family == "prior_tilt" else "genuine_leg_resets"
    exp = [_exposure_row(
        identity, native_name, arm.rollup[metric], arm.prefix, "physical_shots", grain=clock,
        scope="all_physical_streams", source=f"measured shot endpoint {metric}",
    )]
    if family == "prior_tilt":
        for field in ("real_history_samples", "padded_history_samples"):
            exp.append(_exposure_row(
                identity, field, arm.rollup[field], arm.prefix, "physical_shots", grain=clock,
                scope="all_physical_streams", source=f"measured shot endpoint {field}",
            ))
    if clock not in ("persistent", "window_local"):
        return exp, [], [availability(
            "schedule-derived exposure and convergence", "unavailable", metric, "audited_clock_policy",
            "The saved clock policy is outside the supported deterministic schedule contracts.",
        )]

    persistent = clock == "persistent"
    scope = "all_stream_endpoints" if persistent else "all_window_endpoints"
    grain = "persistent_stream_clock" if persistent else "window_local_clock"
    subset = "initial_window_only" if persistent else "all_windows"
    count_field = "total_iterations" if persistent else "window iteration histogram"
    by_class = defaultdict(Counter)
    per_window = Counter()
    for (index, it, success, capped, valid), count in arm.hist.items():
        per_window[it] += count
        if not persistent or index == 0:
            by_class[arm.win_identity[index][0]][it, success, capped, valid] += count
    endpoints = _counts(arm.shots, "sweeps") if persistent else per_window
    max_exposure = endpoints if persistent else _counts(arm.shots, "max_window_sweeps")
    units = sum(endpoints.values())
    unit_name = "physical_shots" if persistent else "window_terminations"
    schedule_events = sum(schedule.ordinal(t) * c for t, c in endpoints.items())
    if schedule_events != arm.rollup[metric] or (
        persistent and any(
            np.any(rows[metric] != np.maximum(
                0, (rows["sweeps"].astype(np.int64) - schedule.initial + schedule.length - 1)
                // schedule.length,
            )) for rows in _chunks(arm.shots)
        )
    ):
        return exp, [], [availability(
            "schedule-derived exposure and convergence", "unavailable", f"{count_field};{metric}",
            "irreconcilable_schedule_counters",
            "Stored event counters disagree with the audited sweep schedule. Measured counts are retained.",
        )]
    if _total(endpoints) != arm.rollup["total_iterations"] or sum(max_exposure.values()) != arm.prefix:
        raise ValueError(f"Intervention exposure cardinality differs from audited totals: {identity}")
    clock_source = f"exact from {count_field} and audited {family} schedule"
    exp.append(_exposure_row(
        identity, "initial_sweeps", _sweeps_in(endpoints, 1, schedule.initial),
        units, unit_name, grain=grain, scope=scope, source=clock_source, phase="initial",
        first_schedule_sweep=1, last_schedule_sweep=schedule.initial,
    ))
    if family == "prior_tilt":
        counters = (
            ("modified_rounds_entered", schedule_events),
            ("modified_rounds_completed", sum(
                max(0, (t - schedule.initial) // schedule.length) * c
                for t, c in endpoints.items()
            )),
        )
    else:
        counters = (
            ("post_initial_legs_entered", schedule_events),
            ("legs_entered_including_initial", units + schedule_events),
        )
    for name, value in counters:
        exp.append(_exposure_row(
            identity, name, value, units, unit_name, grain=grain, scope=scope, source=clock_source,
        ))

    # Count each interval's sweeps from a suffix histogram instead of scanning an
    # entire endpoint distribution once per leg.
    maximum = max(endpoints, default=0)
    at_end = np.zeros(maximum + 2, dtype=np.int64)
    for t, count in endpoints.items():
        at_end[t] = count
    exposed = at_end[::-1].cumsum()[::-1]
    cumulative = exposed.cumsum()
    assigned = _sweeps_in(endpoints, 1, schedule.initial)
    if family == "prior_tilt":
        ranges = (
            ("phase_1", 0, 61, 780),
            ("phase_2", 0, 781, 6060),
            ("phase_3", 0, 6061, None),
        )
    else:
        ranges = (
            ("relay_leg", leg, *schedule.interval(leg))
            for leg in range(1, schedule.ordinal(maximum) + 1)
        )
    max_exposure_bins = np.zeros(max(max_exposure, default=0) + 2, dtype=np.int64)
    for t, count in max_exposure.items():
        max_exposure_bins[t] = count
    shot_risk = max_exposure_bins[::-1].cumsum()[::-1]
    for phase, ordinal, first, last in ranges:
        through = min(maximum, last) if last is not None else maximum
        sweeps = int(cumulative[through] - cumulative[first - 1]) if through >= first else 0
        assigned += sweeps
        interval = {
            "phase": phase, "first_schedule_sweep": first, "last_schedule_sweep": last,
            "intervention_ordinal": ordinal or None,
        }
        exp.append(_exposure_row(
            identity, "phase_or_leg_sweeps", sweeps, units, unit_name,
            grain=grain, scope=scope, source=clock_source, **interval,
        ))
        reached = int(shot_risk[first]) if first < len(shot_risk) else 0
        exp.append(_exposure_row(
            identity, "shots_reaching_phase_or_leg", reached, arm.prefix, "physical_shots",
            grain=grain, scope="any_window_or_stream", source=(
                "exact from total_iterations" if persistent else "exact from max_window_iterations"
            ), **interval,
        ))
    if assigned != arm.rollup["total_iterations"]:
        raise ValueError(f"Schedule phase/leg work does not reconcile: {identity}")
    for t, count in sorted(endpoints.items()):
        ordinal = schedule.ordinal(t)
        first, last = schedule.interval(ordinal)
        exp.append(_exposure_row(
            identity, "termination_count", count, units, unit_name, grain=grain,
            scope=scope, source=clock_source, phase=_phase(family, ordinal),
            intervention_ordinal=ordinal, first_schedule_sweep=first,
            last_schedule_sweep=last, termination_schedule_sweep=t,
            elapsed_sweeps_since_intervention=t - first + 1 if ordinal else None,
        ))
    allowed = Counter()
    for counts in by_class.values():
        for (t, _, _, _), count in counts.items():
            allowed[t] += count
    before = sum(c for t, c in allowed.items() if t <= schedule.initial)
    exp.append(_exposure_row(
        identity, "windows_terminating_before_first_intervention", before,
        sum(allowed.values()), "window_terminations", grain=grain, scope=subset,
        source="exact window iteration histogram with known start clock zero",
    ))
    if persistent:
        exp.append(_exposure_row(
            identity, "streams_terminating_before_first_intervention",
            sum(c for t, c in endpoints.items() if t <= schedule.initial),
            arm.prefix, "physical_shots", grain=grain, scope=scope, source=clock_source,
        ))
    availability_rows = [
        availability(
            "phase and leg aggregate sweeps and terminal clock",
            "reconstructed_exact", f"{count_field};{metric};max_window_iterations",
            "", "Deterministic schedule boundaries; entered and completed intervals are separated.",
        ),
        availability(
            "convergence, commit validity and exposure-weighted clock hazard",
            "partial" if persistent else "reconstructed_exact",
            "window histogram (iteration, success, cap, commit validity)",
            "window start cumulative clock by shot" if persistent else "",
            ("Only the first physical window starts at a known zero persistent clock. "
             "Later-window termination phase, time since intervention and risk sets require each "
             "window's opening clock." if persistent else
             "Every window starts at zero. At-risk bins are exact; caps without convergence are censored."),
        ),
        availability(
            "history samples and intervention counter",
            "stored", f"{metric};real_history_samples;padded_history_samples"
            if family == "prior_tilt" else metric, "",
            "Stored stream-wide totals. An entered relay leg after the initial leg is a genuine reset.",
        ),
    ]
    return exp, _aligned(identity, family, schedule, subset, by_class), availability_rows


def _aligned(identity, family, schedule, scope, by_class):
    for group, bins in sorted(by_class.items()):
        events = defaultdict(Counter)
        for (t, success, capped, valid), frequency in bins.items():
            row = events[t]
            row["terminations"] += frequency
            row["full_convergence_events"] += frequency * success
            row["capped_unsuccessful"] += frequency * (capped and not success)
            row["cap_hits"] += frequency * capped
            row["valid_commit_terminations"] += frequency * valid
            row["invalid_commit_terminations"] += frequency * (not valid)
        total = sum(r["terminations"] for r in events.values())
        at_risk = total
        for t in range(1, max(events, default=0) + 1):
            ordinal = schedule.ordinal(t)
            first, _ = schedule.interval(ordinal)
            if t == first:
                exposed = at_risk
            row = events[t]
            yield {
                **identity, "scope": scope, "window_class": group,
                "phase": _phase(family, ordinal), "intervention_ordinal": ordinal,
                "schedule_sweep": t, "elapsed_sweeps_since_intervention": t - first + 1 if ordinal else None,
                "windows_in_group": total, "at_risk_windows": at_risk,
                "windows_exposed_at_interval_start": exposed,
                **{key: row[key] for key in (
                    "full_convergence_events", "capped_unsuccessful", "cap_hits", "terminations",
                    "valid_commit_terminations", "invalid_commit_terminations",
                )},
                "full_convergence_hazard": _ratio(row["full_convergence_events"], at_risk),
            }
            at_risk -= row["terminations"]
        if at_risk:
            raise ValueError("Aligned termination and risk totals do not reconcile")


def _commit_rows(arm, outcomes):
    identity = _identity(arm)

    def row(name, numerator, denom, scope, unit, **extra):
        return {
            **identity, "measure": name, "scope": scope, "numerator": numerator,
            "denominator": denom, "denominator_unit": unit, "value": _ratio(numerator, denom),
            **extra,
        }

    commits = _counts(arm.shots, "invalid_commits")
    weights = _counts(arm.shots, "invalid_checks")
    if (
        _total(commits) != arm.rollup["invalid_commits"]
        or _total(weights) != arm.rollup["invalid_checks"]
        or sum(n for k, n in commits.items() if k) != sum(outcomes[2:])
    ):
        raise ValueError(f"Commit histogram and audited endpoints disagree: {identity}")
    for metric, bins in (("invalid_commits_per_shot", commits), ("inconsistent_check_bits_per_shot", weights)):
        for count, frequency in sorted(bins.items()):
            yield row(metric, frequency, arm.prefix, "whole_shot", "physical_shots", count_value=count)
    u = int(sum(outcomes[2:]))
    ambiguous_first = u - arm.windows[0, "invalid_commits"]
    if ambiguous_first < 0:
        raise ValueError(f"First-window U exceeds whole-shot U: {identity}")
    yield row("first_invalid_commit", u - ambiguous_first, arm.prefix,
              "first_window", "physical_shots", window_index=0)
    yield row("first_invalid_commit", ambiguous_first, arm.prefix,
              "some_later_window_index_unavailable", "physical_shots")
    yield row("first_invalid_commit", arm.prefix - u, arm.prefix, "no_invalid_commit", "physical_shots")
    yield row("another_invalid_commit_given_any_invalid_commit",
              sum(n for k, n in commits.items() if k >= 2), u, "whole_shot", "shots_with_U")
    yield row("logical_mismatch_given_commit_status", int(outcomes[3]), u, "U", "shots_with_U")
    yield row("logical_mismatch_given_commit_status", int(outcomes[1]), arm.prefix - u,
              "not_U", "shots_without_U")
    for index, (group, _, retiring_checks) in sorted(arm.win_identity.items()):
        metadata = {"window_index": index, "window_class": group}
        N = arm.windows[index, "windows"]
        invalid = arm.windows[index, "invalid_commits"]
        bits = arm.windows[index, "invalid_checks"]
        yield row("invalid_commit_event", invalid, N, "physical_window_position",
                  "evaluated_windows", **metadata)
        yield row("zero_inconsistent_check_weight", N - invalid, N, "physical_window_position",
                  "evaluated_windows", count_value=0, **metadata)
        yield row("inconsistent_check_bits", bits, N * retiring_checks, "physical_window_position",
                  "retiring_check_bits", **metadata)
        yield row("mean_check_weight_given_invalid_commit", bits, invalid, "physical_window_position",
                  "invalid_commit_windows", **metadata)


def _dense_window_work(arm):
    windows = arm.config.get("windows")
    if arm.arm.transfer_mode == "full_state_active" or not windows or any(
        "edges" not in w for w in windows
    ):
        return None
    dense = Counter()
    for (index, it, _, _, _), count in arm.hist.items():
        dense[2 * windows[index]["edges"] * it] += count
    if _total(dense) != arm.rollup["c2v_outputs"] + arm.rollup["v2c_outputs"]:
        raise ValueError(f"Dense window work does not reconcile with measured outputs: {arm.identity}")
    return dense


def _ceil_top(n, percentage):
    return (n * percentage + 99) // 100


def _tail_from_histogram(bins, k):
    selected = total = 0
    for x, count in sorted(bins.items(), reverse=True):
        take = min(count, k - selected)
        selected += take
        total += x * take
        if selected == k:
            return x, total
    raise ValueError("Tail request exceeds histogram population")


class _TopTail:
    """Keep only the largest requested fraction, with one bounded input batch in flight."""

    def __init__(self, count):
        self.capacity = _ceil_top(count, max(TAIL_PERCENTAGES))
        self.values = np.empty(0, dtype=np.uint64)

    def append(self, values):
        values = np.concatenate((self.values, values.astype(np.uint64, copy=False)))
        cut = len(values) - self.capacity
        if cut > 0:
            values.partition(cut)
            values = values[cut:].copy()
        self.values = values

    def result(self, fractions, population):
        self.values.sort()
        for pct in fractions:
            k = _ceil_top(population, pct)
            yield pct, k, int(self.values[-k]), int(self.values[-k:].sum(dtype=np.uint64))


def _work_values(rows, metric):
    if metric == "actual_edge_outputs":
        return rows["c2v"] + rows["v2c"]
    field = "sweeps" if metric == "total_sweeps" else "max_window_sweeps"
    return rows[field]


def _work_rows(arm, outcomes):
    identity = _identity(arm)

    def row(measure, grain, metric, numerator, denom, source, **extra):
        return {
            **identity, "measure": measure, "grain": grain, "metric": metric,
            "numerator": numerator, "denominator": denom, "value": _ratio(numerator, denom),
            "source": source, **extra,
        }

    counts = Counter()
    for (_, sweeps, _, _, _), n in arm.hist.items():
        counts[sweeps] += n
    windows = [("completed_sweeps", counts, "stored window histogram")]
    dense = _dense_window_work(arm)
    if dense is not None:
        windows.append(("actual_edge_outputs", dense, "dense complete sweeps × declared edges × two directions"))
    for metric, hist, source in windows:
        n = sum(hist.values())
        if n != arm.rollup["total_windows"]:
            raise ValueError(f"Window workload histogram does not match audited population: {identity}")
        total = _total(hist)
        for pct in TAIL_PERCENTAGES:
            k = _ceil_top(n, pct)
            threshold, selected = _tail_from_histogram(hist, k)
            yield row("most_expensive_work_share", "window", metric, selected, total, source,
                      group="all_windows", top_percent=pct, threshold=threshold, observations=k)

    virtual = arm.rollup.get("virtual_dense_edge_outputs")
    actual = arm.rollup["c2v_outputs"] + arm.rollup["v2c_outputs"]
    if arm.arm.transfer_mode == "full_state_active" and virtual is not None:
        if not 0 <= actual <= virtual:
            raise ValueError(f"Actual active work exceeds the dense schedule: {identity}")
        yield row(
            "exact_active_skip_fraction", "arm", "edge_outputs", virtual - actual, virtual,
            "audited dense-equivalent total and measured actual edge outputs",
            group="all_physical_streams", observations=arm.prefix,
        )
    copied = arm.rollup.get("copied_bytes")
    if copied is not None:
        yield row("mean_copied_state", "shot", "bytes", copied, arm.prefix,
                  "measured shot copied_bytes total", group="all_physical_streams", observations=arm.prefix)

    metrics = ("total_sweeps", "max_window_sweeps", "actual_edge_outputs")
    native = "stored shot endpoint counters"
    for metric in metrics:
        tail = _TopTail(arm.prefix)
        sums = [0] * len(OUTCOMES)
        for rows in _chunks(arm.shots):
            values = _work_values(rows, metric)
            tail.append(values)
            for code, _ in enumerate(OUTCOMES):
                sums[code] += int(values[rows["outcome"] == code].sum(dtype=np.uint64))
        grand_total = sum(sums)
        for name, n, work in zip(OUTCOMES, outcomes, sums, strict=True):
            yield row("mean_work_given_outcome", "shot", metric, work, int(n), native,
                      group=name, observations=int(n))
        # Exact top-k work shares hold even when some equal-cost shots are
        # selected at the boundary. Endpoint associations keep *all* tied shots.
        thresholds = list(tail.result(TAIL_PERCENTAGES, arm.prefix))
        for pct, k, threshold, work in thresholds:
            yield row("most_expensive_work_share", "shot", metric, work, grand_total, native,
                      group="all_physical_streams", top_percent=pct, threshold=threshold, observations=k)
        cutoff_counts = {threshold: np.zeros(len(OUTCOMES), dtype=np.int64)
                         for _, _, threshold, _ in thresholds}
        for rows in _chunks(arm.shots):
            values = _work_values(rows, metric)
            for threshold, size in cutoff_counts.items():
                size += np.bincount(rows["outcome"][values >= threshold], minlength=len(OUTCOMES))
        for pct, _, threshold, _ in thresholds:
            counts = cutoff_counts[threshold]
            size = int(sum(counts))
            for group, count in (
                *zip(OUTCOMES, counts, strict=True),
                ("E", counts[1] + counts[3]), ("U", counts[2] + counts[3]),
                ("F", counts[1] + counts[2] + counts[3]),
            ):
                yield row(
                    "failure_given_high_work", "shot", metric, int(count), size,
                    "stored shot counters; includes all ties at cutoff", group=group,
                    top_percent=pct, threshold=threshold, observations=size,
                )


def _availability(arm):
    identity = _identity(arm)
    dense = arm.arm.transfer_mode != "full_state_active"
    stored_geometry = bool(arm.config.get("windows")) and all(
        "edges" in w for w in arm.config.get("windows", [])
    )
    rows = [
        ("commit", "first invalid-commit window distribution", "partial",
         "shot.invalid_commits;window_index;commit_valid", "ordered window_index by shot with commit_valid",
         "The first position, the absence of U and the combined later-first group are identifiable."),
        ("commit", "invalid commits and total inconsistent retiring-check bits per shot", "stored",
         "shot.invalid_commits;shot.invalid_checks", "",
         "These counters support exact shot-grain distributions."),
        ("commit", "positive retiring-check residual-weight distribution across windows", "partial",
         "commit_valid;frequency;invalid_checks_sum", "individual invalid_check_weight per window",
         ("Zero weights, means and total inconsistent check bits are identifiable. "
         "Positive weights were summed inside each histogram bucket.")),
        ("commit", "probability of another invalid commit given any invalid commit", "reconstructed_exact",
         "shot.invalid_commits", "", ("The shot-level repeat probability conditions on U. "
         "A subsequent-window risk set also requires each failure position.")),
        ("commit", "E given U or not-U", "stored", "shot.outcome", "",
         "The four joint endpoint categories preserve the exact denominators."),
        ("commit", "failure by distance from first failure, streak lengths and temporal correlation",
         "unavailable", "position marginals;shot.invalid_commits",
         "ordered shot_id/window_index/commit_valid", "Within-stream ordering is absent."),
        ("commit", "work and convergence after a failed window", "unavailable",
         "shot totals;window histogram", "ordered joint work/success/failure keyed by shot and window",
         "Window histograms cannot be linked to individual failures."),
        ("workload", "top 1/5/10 percent of windows by completed sweeps", "stored",
         "window.iterations;frequency", "", "The exact histogram supports weighted order statistics."),
        ("workload", "top 1/5/10 percent of windows by actual edge outputs",
         "reconstructed_exact" if dense and stored_geometry else "unavailable",
         "window iterations;immutable geometry edges;shot.c2v_outputs;shot.v2c_outputs",
         "" if dense and stored_geometry else "per-window actual C2V/V2C output counts",
         "Dense completed sweeps and structural edge counts reconcile exactly with native outputs."
         if dense and stored_geometry else "Actual active work or missing static geometry cannot "
         "be inferred from completed sweeps; the measured shot counters are retained."),
        ("workload", "shot work tails and work vs E/U", "stored",
         "shot.sweeps;shot.max_window_sweeps;shot.c2v;shot.v2c;shot.outcome", "",
         "Shot IDs carry both measured work and outcomes. Threshold groups include all ties."),
        ("workload", "temporal autocorrelation, expensive streaks and consecutive-window sums",
         "unavailable", "position histograms;shot totals", "ordered per-shot window work sequence",
         "Position histograms preserve marginal workload, with no longitudinal pairing."),
        ("workload", "next-window cost conditional on an expensive window", "unavailable",
         "position histograms;shot totals", "joint consecutive work keyed by physical shot",
         "The previous and next window workload cannot be joined."),
        ("backlog", "backlog quantiles and recovery durations over hypothetical service budgets",
         "unavailable", "window workload marginals", "ordered per-shot per-window workload",
         "The queue recursion depends on within-shot sequence. Table is header-only."),
        ("messages", "V2C/C2V changes, sign flips and message residuals", "unavailable",
         "copied_bytes aggregate", "old/new messages or margins by window and global edge/variable ID",
         "Copy counts carry no numerical message values or signs."),
        ("messages", "retained equality, edge age and admitted versus retained region work",
         "unavailable", "window structure totals;aggregate actual edge work",
         "per-region or per-edge update counts and message equality", "No edge-grain trajectory was recorded."),
        ("messages", "boundary resets and affected variable histories", "unavailable",
         "shot.relay_resets;real_history_samples;padded_history_samples",
         "boundary reset events and affected variable IDs", ("Native relay resets are genuine clock events "
         "and do not encode graph-boundary resets.")),
        ("messages", "active skipping, including conditional or window-specific rates",
         "partial" if arm.arm.transfer_mode == "full_state_active"
         and arm.rollup.get("virtual_dense_edge_outputs") is not None else "not_applicable",
         "virtual_dense_edge_outputs;actual c2v_outputs;actual v2c_outputs",
         "virtual and actual work jointly by window and shot for conditional rates",
         "Exact arm-level count is available on audited active arms; no per-window/shot skip rate."),
        ("messages", "correction changes across windows", "unavailable", "final predicted_mask",
         "per-window live or committed correction vectors", "Final observable parity lacks intermediate candidates."),
        ("point_summary", "per-arm CPU consumption", "unavailable",
         "receipt.arm_decode_seconds;receipt.cpu_seconds", "per-arm CPU time",
         "Elapsed decode time is saved by arm. CPU time includes the full multi-arm source block."),
        ("window_position", "committed, new and retained variable/edge counts", "unavailable",
         "window.variables;window.edges;window.commit_blocks", "window membership/retirement maps",
         "The archived static plan records whole-window sizes and boundaries without membership counts."),
        ("window_budget_tradeoff", "matched-prefix p99 window iterations at a split storage block", "partial",
         "block window histogram;exact global shot IDs in endpoint data", "per-shot window iteration samples",
         "The cutoff can bisect a source histogram. Exact prefix means and shot-level ranks remain available."),
        ("window_position", "initial/final full-window residual syndrome weights", "unavailable",
         "invalid_checks_sum;full_success", "initial_residual_weight;final_full_window_residual_weight",
         "Retiring-bit inconsistency and full-window validity do not encode these weights."),
    ]
    for product, quantity, status, stored, missing, reason in rows:
        yield {
            **identity, "product": product, "quantity": quantity, "status": status,
            "source_fields": stored, "missing_source_fields": missing, "reason": reason,
        }


def write_dynamics(stages, output):
    """Write six compact dynamical products from independently audited stage data."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    fields = {
        "intervention_exposure": EXPOSURE,
        "intervention_convergence_histograms": ALIGNED,
        "commit_failure_statistics": COMMIT,
        "workload_temporal_statistics": WORK,
        "backlog_statistics": BACKLOG,
        "data_availability": AVAILABILITY,
    }
    counts = dict.fromkeys(fields, 0)
    paths = {name: output / f"{name}.csv" for name in fields}
    scratch = {name: path.with_suffix(".csv.tmp") for name, path in paths.items()}

    def records(name, values):
        for row in values:
            writers[name].writerow(row)
            counts[name] += 1

    try:
        with ExitStack() as stack:
            writers = {}
            for name, columns in fields.items():
                stream = stack.enter_context(scratch[name].open("w", encoding="utf-8", newline=""))
                writers[name] = csv.DictWriter(stream, (*COMMON, *columns), lineterminator="\n")
                writers[name].writeheader()
            if "main" not in stages or not stages["main"].prefix:
                records("data_availability", [{
                    "stage": "main", "product": "all_dynamics", "quantity": "main cohort",
                    "status": "unavailable", "missing_source_fields": "audited main common prefix",
                    "reason": "No nonempty audited main prefix was provided. Available stages retain separate identities.",
                }])
            for stage in stages.values():
                for arm in stage.arms.values():
                    if not arm.prefix:
                        continue
                    counts_by_outcome = np.zeros(len(OUTCOMES), dtype=np.int64)
                    for rows in _chunks(arm.shots):
                        counts_by_outcome += np.bincount(rows["outcome"], minlength=len(OUTCOMES))
                    if int(sum(counts_by_outcome)) != arm.prefix:
                        raise ValueError(f"Endpoint outcome counts differ from the audited prefix: {arm.identity}")
                    expo, aligned, availability = _intervention(arm)
                    records("intervention_exposure", expo)
                    records("intervention_convergence_histograms", aligned)
                    records("commit_failure_statistics", _commit_rows(arm, counts_by_outcome))
                    records("workload_temporal_statistics", _work_rows(arm, counts_by_outcome))
                    records("data_availability", availability)
                    records("data_availability", _availability(arm))
        for name, target in scratch.items():
            target.replace(paths[name])
    finally:
        for path in scratch.values():
            path.unlink(missing_ok=True)
    return {paths[name].name: count for name, count in counts.items()}


def data_dictionary():
    """Return Markdown for the dynamics CSV schema, units, and missingness."""
    return """## Intervention, commit, workload and availability tables

The common grouping key is `stage, sample_set_id, configuration, decoder_family,
transfer_mode, clock_policy`. `stage` separates the primary, pilot, smoke and diagnostic
cohorts. `sample_set_id` identifies the physical random stream; the configuration ID
identifies window width W, stride F and sweep budget B. Those three values are also
given in `window`, `stride` and `cap`. `repetitions` is the extraction-round count.
`physical_shots` is the number of complete streams in the audited shared prefix
[`first_shot_id`, `exclusive_last_shot_id`). A blank value means unavailable,
inapplicable, or an undefined ratio with zero denominator. The availability table
states the reason when a requested metric could not be recovered. Numeric zero is
an observed or exact derived count or rate.

### Intervention exposure

`intervention_exposure.csv` adds `measure`, `clock_grain`, `scope`, `phase`,
`intervention_ordinal`, `first_schedule_sweep`, `last_schedule_sweep`,
`termination_schedule_sweep`, `elapsed_sweeps_since_intervention`, `numerator`,
`denominator`, `denominator_unit`, `value` and `source`.
The clock is either one persistent clock per physical stream or one reset clock per
window. `scope` specifies whether the observation is a stream end, any window,
the first physical window, or a shot reaching a phase in any window.
`phase` identifies the initial segment, one of three PriorTilt phases, or a relay leg.
Ordinals start at one for subsequent pulse/leg intervals, with zero for the initial
segment. A phase summary can span many ordinals. Schedule bounds are one-based
completed sweeps, inclusive. An open phase has a blank last bound. An intervention
runs before its first affected sweep, so a termination after that sweep has
`elapsed_sweeps_since_intervention=1`. Elapsed sweeps are blank before any intervention.
`termination_schedule_sweep` gives the offset from the beginning of the recorded
clock and is populated for termination-count rows.
`numerator` is the total sweeps, event count, history samples, or count of
reaching/terminating observations named by the measure. `value` divides
`numerator` by `denominator`, whose unit is explicit.
`source` distinguishes counters from exact schedule reconstruction. PriorTilt
entered intervals include an applied pulse followed by fewer than six sweeps;
completed intervals contain six. Relay entered-leg counts distinguish the initial
segment from post-initial genuine resets. Positive padding is counted only by the
stored history counter. A stream-end observation expresses a total clock and
supplies no individual later-window convergence time.

`intervention_convergence_histograms.csv` adds `scope`, `window_class`, `phase`,
`intervention_ordinal`, `schedule_sweep`, `elapsed_sweeps_since_intervention`,
`windows_in_group`, `at_risk_windows`, `windows_exposed_at_interval_start`,
`full_convergence_events`, `capped_unsuccessful`, `cap_hits`, `terminations`,
`valid_commit_terminations`, `invalid_commit_terminations` and
`full_convergence_hazard`. Scope includes every reset-clock window or only the
first persistent-clock window. Initial, interior and terminal classes remain
separate. The risk set is the count of windows that have completed the present
sweep or continued past it. The interval-start count is the risk set at the first
sweep of the current initial segment or intervention interval. All termination
columns count windows at the specified sweep; cap hits include valid convergence
at the cap. The hazard divides full convergence events by at-risk windows.
Unsuccessful capped windows contribute to the risk set at the cap and are then
censored. Counts use aggregate window outcomes and do not imply independent
window observations.

### Invalid commits and workload

`commit_failure_statistics.csv` adds `measure`, `scope`, optional
`window_index` (zero-based physical position) and `window_class`,
optional `count_value` (the exact integer frequency bin), `numerator`,
`denominator`, `denominator_unit` and `value`.
The bins `invalid_commits_per_shot` and `inconsistent_check_bits_per_shot` are
whole-stream totals. Window-position rows count invalid commits, zero retiring
residual weights, the fraction of retiring-check bits in error or mean weight
conditional on an invalid commit. The first-failure rows recover exact first
failure at position zero, none, or some later position with unknown ordinal.
`another_invalid_commit_given_any_invalid_commit` is the probability that a
complete stream has at least two invalid commits among streams with at least one.
`logical_mismatch_given_commit_status` uses separate conditioned U and not-U
shot denominators. `value` is always the given numerator divided by the given
denominator, with no extrapolation from marginal position histograms.

`workload_temporal_statistics.csv` adds `measure`, `grain`, `metric`, `group`,
`top_percent`, `threshold`, `observations`, `numerator`, `denominator`,
`value`, and `source`. Units follow the metric: completed sweeps, edge outputs
across both directions, or bytes copied. `grain` distinguishes physical streams,
windows, and an arm-wide ratio. `group` identifies the pooled population or the
exact joint E/U category. `most_expensive_work_share` sums the largest
ceil(`top_percent` × N / 100) values, divides by all work, and reports that
selected count in `observations`. `threshold` is the smallest value selected;
the exact sum is unchanged by how ties at the threshold are allocated.
`failure_given_high_work` includes all shots at or above this threshold, even if
ties make the high-work set larger than the nominal fraction. The denominator and
`observations` are the true number of such shots; the numerator counts the selected
outcome in that set. `mean_work_given_outcome` divides work by shots in that
outcome category. `exact_active_skip_fraction` divides the difference between
virtual dense outputs and actual native outputs by virtual dense outputs; both are
arm-level totals. `mean_copied_state` divides measured byte totals by physical shots.
The dense per-window edge counts are structural edges × completed sweeps × two
directions, reconciled to measured endpoint totals. Active per-window counts are
unavailable. Exact shot tails scan bounded batches and retain only the largest 10%
for one arm and one metric at a time, at most 200,000 integers at 2,000,000 shots.

`backlog_statistics.csv` exposes a header for a future observed ordered workload.
`work_unit` and `service_budget` give the supplied cost unit and assumed service
per window arrival. `ordered_windows` and `physical_streams` are their observation
counts; `mean_backlog`, `max_backlog`, `p95_backlog` and `p99_backlog` refer to
queued costs. `recovery_episode_count`, `mean_recovery_windows`,
`p95_recovery_windows` and `max_recovery_windows` refer to recoveries in window
arrivals. With the available position marginals and final endpoints, no service
budget, backlog or recovery measurement is estimable. Accordingly the file has no
data rows.

`data_availability.csv` adds `product` and `quantity` (requested feature),
`status` (stored, reconstructed_exact, partial, unavailable, or not_applicable),
`source_fields`, `missing_source_fields` and `reason`. File headers continue to
identify conditional schemas when a quantity is unavailable. A missing main cohort
does not substitute the pilot or diagnostics for the primary sample.
"""
