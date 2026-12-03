# Configurable parameters

`configs/mero_default.json` is the normative default snapshot. The implementation must expose a validated Python parameter object and C++ equivalent, round-trip it to JSON, and compare its omitted-argument values to this file in tests. A field omitted from a partial user configuration receives its default recursively. Reject unknown keys and invalid types; do not ignore misspellings.

| Field | Default | Operand or schedule controlled |
|---|---|---|
| `max_iterations` | 18060 | Maximum completed flooding iterations |
| `llr_clip` | 128.0 | Independent marginal and V2C saturation; degree-one check magnitude |
| `memory.warmup_iterations` | 2 | Initial iterations with applied gamma=0, while histories advance |
| `memory.mean_window` | 8 | Window defining mu |
| `memory.absolute_window` | 8 | Window defining A |
| `memory.recompute_interval` | 8 | Full history-sum recomputation interval, in physical ring-slot order |
| `memory.prior_coefficient` | 0.2 | Coefficient a multiplying original L in gamma numerator |
| `memory.oscillation_coefficient` | 0.8 | Coefficient c multiplying max(A−abs(mu),0) |
| `memory.destination_history_weight` | 0.5 | Lambda multiplying gamma times old C2V history |
| `offset.enabled` | true | Whether the specified offset pulses are active |
| `offset.first_iteration` | 61 | First pulse, using completed previous iterations |
| `offset.period` | 6 | Pulse spacing and offset hold duration |
| `offset.window` | 6 | Number of preceding iterations for eligibility/extrema |
| `offset.phases[*].through_iteration` | 780, 6060, null | Inclusive end of each absolute phase; last phase continues |
| `offset.phases[*].threshold` | 1.4, 1.4, 2.1755 | Strict S < theta L eligibility |
| `offset.phases[*].positive_probability` | 0.196, 0.118, 0.1396 | Probability of positive offset among eligible nodes |
| `offset.phases[*].positive_scale` | 0.5, 0.5, 0.2 | Multiplier of negative extrema |
| `offset.phases[*].negative_scale` | 0.392, 0.56, 1.75 | Magnitude multiplier of positive extrema |
| `rng_seed` | 2026120101 | Global uint64 key; combine with shot, original column, absolute pulse |

`mu` and `A` themselves are computed from the trajectory. Expose their windows, not replacement scalar values. Window changes require correct rolling histories. The two windows may differ; default matching windows can share one ring to reduce memory.

Use positive integer windows/recompute intervals, nonnegative integer warmup and cap, positive finite clip, finite coefficients, nonnegative offset magnitude scales, and probabilities in [0,1]. Require `max_iterations <= 2**32-1` to match the output dtype and use checked wide arithmetic for iteration/pulse counters. Seeds and shot IDs must fit uint64; reject negative or oversized Python integers rather than wrapping them. Check all buffer-size products before allocation. The selected model uses nonnegative gamma coefficients and lambda in [0,1], but the formula is defined for finite coefficient overrides; do not add an undisclosed gamma clamp. Check overflow/nonfinite runtime state and raise a numerical error instead of returning fabricated convergence. Explicitly document any supported coefficient-domain restriction before adding one.

Phase endpoints must be increasing, the final endpoint must be null, each new phase must start on an offset pulse, and `first_iteration >= window + 1` when offsets are enabled. A shorter cap may finish before any pulse. With `enabled=false`, do not require an offset history buffer in the hot path. Changed windows and phase tables are parameterizations of MERO-BP, not separately named decoder models.

The fixed rules are flooding, immutable original prior, binary64, `R<=0` hard decisions, no direct P in R, old-h subtraction, first-valid stopping, the integer keyed generator and the default syndrome-derived ID serialization. These are algorithm/interface semantics rather than tuning knobs.

Non-algorithm options are constructor `get_detail` and explicit `prior_format`; method arguments select packed input/output and shot IDs. The runtime is single-threaded. Outer simulator worker count, task concurrency, batch length, storage chunk size and profiling options belong to the simulator/driver configuration and must not be silently selected from machine core count inside the decoder.

After construction, expose a read-only normalized configuration. Do not permit mutation of a live decoder's parameters while decoding. A new parameter object/decoder gives a clear lifecycle and configuration hash.
