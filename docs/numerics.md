# Numerical and state-transition contract

The equations in `algorithm.md` define MERO-BP. This document fixes the default evaluation order needed to preserve its selected numerical trajectory. Do not relax these rules for throughput without passing the complete conformance gate and recording the change.

## Types, prior and topology

Use IEEE binary64 for L, messages, histories, strength, offsets and weights. Use unsigned fixed-width integer arithmetic for the RNG. Store check-major edges in ascending row and column order; each variable traverses incident edges in the corresponding check-major order. Preserve original column identifiers for the RNG. Do not reorder variables according to degree or merge mechanisms in the production constructor.

For probability input, evaluate `log((1.0 - p) / p)` in binary64. Validate the supported range before conversion and reject a nonfinite resulting L. The explicit positive-LLR input path bypasses transcendental conversion and permits exact historical fixture comparisons. Initial R and v equal L without clipping. C2V is not separately clipped. The degree-one magnitude is the configurable clip C.

Validate matrix values before integer narrowing. Dense/CSR/CSC forms representing the same ordered binary matrix must produce the same graph. Inspect duplicate sparse coordinates before `sum_duplicates`; reject duplicates with a clear error rather than silently changing a binary matrix into weighted entries. Input matrices and priors cannot be mutated by later caller edits: retain owned immutable graph/prior storage.

## Check unit

Compute two minima with multiplicity, and XOR the syndrome bit with each incoming `signbit`. For outgoing edge e, exclude its sign and its occurrence of the magnitude. A tied smallest magnitude remains available through the second minimum. Use `copysign` or a tested equivalent to preserve signed zero. `value < 0` is insufficient as a sign-bit test. Empty checks produce no messages and still participate in parity validation.

## Variable unit

In ascending incident-edge order, accumulate Q from +0.0. Calculate

```
P = gamma * (old_R - L)
base = (L + P) + b
raw_R = (L + b) + Q
new_R = clip(raw_R)
```

For d incident edges, use the following order. `prefix` may be one reusable scratch buffer of the maximum variable degree, rather than an E-sized array.

```
acc = base
for j = 0, ..., d-1:
    prefix[j] = acc
    acc = acc + m[j]
tail = +0.0
for j = d-1, ..., 0:
    field = prefix[j] + tail
    sub = (gamma * lambda) * old_h[j]
    if sub != 0.0:
        field = field - sub
    new_v[j] = clip(field)
    tail = tail + m[j]
```

The default is not `(base+Q)-m[j]` and not `clipped_R-m[j]`. The latter also discards the V2C-only memory path. After the old history is consumed:

```
carry = gamma * old_h[j]
new_h[j] = m[j] if carry == 0.0 else m[j] + carry
```

Skipping exact-zero subtraction/addition preserves the original signed-zero behavior. Clip R and v independently with `min(max(x,-C),C)`; do not clip P, h or the base field.

## Marginal rings

At the default W=8, initialize each ring slot to L and each sum to `8.0*L`. Read the incoming sums to compute mu/A with multiplication by 0.125 before inserting current R. Slot index is `(t-1) % 8`.

After replacing the slot, at t divisible by 8, re-sum slots 0 through 7 from +0.0 in physical ring order. Otherwise use `(old_sum-old_slot)+new_R` and the analogous absolute-value update. Do not replace this with chronological re-summing every iteration: floating-point association affects long trajectories.

For nondefault windows, define each ring's slot `(t-1)%W`, reciprocal `1.0/W` computed once, and full physical-slot recomputation when t is divisible by the configured recomputation interval. With equal mean and absolute windows, share one ring and maintain two sums. With different windows, maintain the two exact statistics without reading overwritten history.

## Offset statistics

At defaults, passes 55–60 form the first consumed block. At the beginning of pass 61, consume that block to replace b. At the end of pass 61, start a fresh statistics block for 61–66, and continue. The stored sum accumulates completed clipped R chronologically from +0.0. Maxima include zero, current clipped R, and all current clipped V2C for that variable.

The default nonoverlapping-block implementation requires only S, E_plus and E_minus per node. A general independent window/period implementation retains per-pass R and per-node extrema in bounded rings. At each nondefault pulse, recompute S from +0.0 in oldest-to-newest order across precisely the preceding window; compute the maxima over those same entries. This fixes its arithmetic without changing the default chronological-block result. Require equality to a dense full-edge-history test oracle. Do not save edge histories per time step in production.

Select phase by the pulse's absolute iteration. Use strict `S < threshold*L` and strict `u < positive_probability`. Reset b to +0.0 before applying an eligible offset; ineligible nodes lose previous b. The chosen offset is held on nonpulse iterations. Increasing max_iterations never resets the clock.

## Keyed RNG

All operations below wrap modulo 2^64; shifts are logical right shifts. There is no implicit additive constant in mix.

```
mix(x):
    x ^= x >> 30
    x *= 0xbf58476d1ce4e5b9
    x ^= x >> 27
    x *= 0x94d049bb133111eb
    return x ^ (x >> 31)

shot_key = mix(mix(seed ^ 0x4849535442494153) ^ shot_id)
node_key = mix(mix(shot_key ^ 0x5054524f554e4431) ^ original_variable_id)
pulse_index = 1 + (t - first_iteration) / period
u = double(mix(node_key ^ pulse_index) >> 11) * 0x1p-53
```

The division is exact integer division at a pulse boundary. All defaults agree with the selected reference. Keys depend on absolute pulse index, not eligibility or how many earlier draws were requested. Cache or defer keys only if the resulting bits are unchanged. Standard-library random distributions are not a substitute for this generator.

## Hard decisions, parity and weight

Hard decision is `R <= 0.0`, so both signed zeros yield one. Incremental residual/observable parity is allowed, but tests must compare it after each step to independent sparse GF(2) matrix multiplication. Support K=0 and K>64 without integer-word restrictions. Packed arrays use little-endian bit order, and unused high padding bits in outputs are zero.

Compute correction weight from immutable L and final hard bits in ascending original variable order. Do not include b, P, h or the channel likelihood's constant term. Zero syndrome at initialization has weight zero.

## Compiler and optimization policy

Use C++17. Baseline release optimization is conventional `-O3` with strict floating-point association and `-ffp-contract=off` on GCC/Clang; do not use `-ffast-math`, `-Ofast`, unsafe algebraic reassociation or flush-to-zero changes. On MSVC use the strict equivalent and check the reference fixtures. Architecture-specific instructions are optional and never an undeclared wheel requirement.

SIMD across independent shots can preserve scalar order within each shot, but it adds lane state and masking. Adopt it only after measured benefit and the same exact golden outputs, iterations, residuals and marginal comparisons. Parallel reductions over a node's neighbors are not allowed to alter association. No OpenMP/TBB/BLAS worker pool is used by the core.

The conformance fixture includes authoritative binary64 L and final R. Separate a prior-to-LLR libm discrepancy from an update-order discrepancy. Do not use a broad numeric tolerance to excuse a changed hard decision, stopping iteration or observable. A platform-specific transcendental discrepancy should be recorded and isolated with the LLR entry point.

## Bounded diagnostic support

The production `get_detail` option returns only final R. A C++ test hook may request a bounded list of iteration probes to test intermediate state, including first memory activation and offset boundaries. Compile or guard that hook so normal decoding does not allocate a trajectory. The test hook must not change arithmetic or stopping.
