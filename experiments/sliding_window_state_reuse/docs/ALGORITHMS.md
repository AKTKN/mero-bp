# Numerical contracts for the streaming kernels

The module uses binary64 synchronous flooding, with the physical-prior
log-odds prepared once and left immutable. All decoders take a local syndrome
and a sparse graph. The graph supplies sorted check-major and variable-major
edge traversals with a shared check-major edge identity. Each sweep completes
all check outputs before any variable update. The caller tests convergence only
after the variable updates and then exports or transports state. The selected
compiler flags disable fast math and floating-point contraction.

## Standard min-sum and PriorTilt

Standard min-sum uses the zero-offset PriorTilt convention with scaling one.
An incoming message is negative for the check update when it compares
`<= 0.0`, so both signed zeros count as negative in these two families.
Relay instead takes the sign bit, so only negative zero counts as negative.
Every family sets a hard bit when its posterior is `<= 0.0`.
The check kernels retain the two least absolute magnitudes, including repeated
minima. Empty checks produce no messages. A degree-one check emits binary64's
maximum finite magnitude with the syndrome sign, as in both source kernels.
There is no message clipping or configured magnitude floor in this profile.

In each variable's incident-check order, start from the effective prior and
write each forward prefix before adding that edge's message. The full forward
sum is the posterior. A reverse pass adds the accumulated suffix to each
prefix, leaving the destination contribution out. The implementation does not
subtract the destination from the completed posterior, because this changes
the floating-point expression.

PriorTilt stores six explicitly aligned per-node slots. Each real slot holds
the completed posterior and the minimum and maximum over the posterior and
every outgoing V2C message. Slots 0 through 5 of the first interval correspond
to sweeps 55 through 60. On sweep 61, fold the six posteriors from zero in
chronological order. Evaluate the strict threshold and draw only for eligible
nodes. Replace all old offsets and clear the six slots before executing that
sweep. The same sequence applies at every subsequent six-sweep boundary. A
fresh node records its physical prior in the already elapsed slots and marks
them as padded. Before the first interval no slots are collected. A pulse
after a window shift sees the transported or padded histories created by that
shift.

| Modified round ordinal | Positive probability | Positive scale | Negative scale | Sum threshold factor |
|---:|---:|---:|---:|---:|
| 1–120 | 0.196 | 0.5 | 0.392 | 1.4 |
| 121–1000 | 0.118 | 0.5 | 0.56 | 1.4 |
| 1001 onward | 0.1396 | 0.2 | 1.75 | 2.1755 |

## Relay

The first 80 sweeps use gamma 0.125. The live effective prior is evaluated in
source order as `L * (1 - gamma) + previous_posterior * gamma`. The posterior
updates at every sweep. Active finite-source priors use no extra rescaling.
At the next sweep after the initial segment, and then every 60 sweeps, the
kernel loads a new gamma per global variable from the half-open uniform
interval [-0.24, 0.66). It resets V2C to physical L and C2V to zero while
preserving the existing posterior. These resets advance with the explicit
completed-sweep clock. The experiment wrapper has no separate whole-stream
leg cap, so valid per-window caps cannot run out of interventions. The source
conformance helper reproduces the whole-shot return of the initial failed
candidate when every leg fails. Sliding-window commitment uses the last live
candidate for every family.

## Stream keys and work

The streaming generator uses SplitMix64's finalizer as a stateless integer
mixer. It folds the seed, decoder-family domain, physical shot ID,
persistent/local domain, window index for a local clock, ordinal, and global
variable ID. It uses the top 53 bits of the resulting key for a uniform draw.
The exact key order and constants are in `cpp/kernel.cpp`. The Rust source
arithmetic tests inject the same explicit draws in both implementations.
Ordinary streaming keys define a different stream from the source `StdRng`.

Exact reversible skipping uses byte equality on the V2C row and target
syndrome for C2V, and on the effective binary64 prior and incoming C2V values
for the complete V2C/posterior computation. An unchanged signature reuses the
previous numerical outputs. Cache invalidation on graph shifts and relay
resets forces a complete dependency refresh. PriorTilt still observes a real
history sample per node, per applicable virtual sweep, even when messages are
reused. Cached values are never processed asynchronously.

Counters record completed virtual sweeps, final computed C2V and V2C scalar
outputs, recalculated posteriors, executed PriorTilt pulses and relay resets,
and real and padded history observations. Copying retained state and
initializing an edge to its prescribed reset value are separate from
computing a message output. An ordinary dense sweep computes exactly twice
the number of active edges in message outputs. Counters and diagnostics do
not affect numerical updates.

## Source identities

- PriorTiltDecoder `8eefd37d694b5942fe60ec6d5c82ce97f3d2a450`,
  `decoder/src/lib.rs` SHA-256
  `f3ee0550460277750dfb431b7e329af653cf3f86094a1bf7b9e1b2aea3d73095`.
  PriorTilt is by Min Ye and Nicolas Delfosse, with IonQ copyright 2026 and a
  CC BY-NC-SA 4.0 source license.
  [Pinned PriorTilt implementation](https://github.com/ionq-publications/PriorTiltDecoder/blob/8eefd37d694b5942fe60ec6d5c82ce97f3d2a450/decoder/src/lib.rs)
- Relay `5eb5b8fc61b2169066962ef90e4a6826024b5565`,
  `crates/relay_bp/src/bp/min_sum.rs` SHA-256
  `9c47d4e6af9d7c03aa1ec718c756df13ef1de2311a44e3979fdb54ac612485ea`,
  `crates/relay_bp/src/bp/relay.rs` SHA-256
  `813306a9f53abc52f19b2d6c4e2aee4ee6e397b57d90bac3104b9b3d9fb821f7`.
  The implementation is credited to Thomas Alexander and Tristan Müller,
  with IBM copyright 2025 and an Apache 2.0 source license.
  [Pinned relay-bp implementation](https://github.com/trmue/relay/tree/5eb5b8fc61b2169066962ef90e4a6826024b5565)

The C++ code and the fixture generator are isolated to the experiment. The
generator inserts trace hooks and scripted draws into temporary copies after
checking the exact Rust source bytes. It does not change either imported
decoder wheel or the production MERO-BP implementation.

## Reproducing the numerical gate

From the experiment directory, use the CMake option `SLIDING_BUILD_TESTS=ON`
and run the `sliding_kernel` test. The strict standalone run is also
described in [the validation receipt](../tests/fixtures/kernel_validation.txt).
Its source fixture has 43 exact comparisons: 24 PriorTilt live snapshots,
16 relay live snapshots, two successful first stops, and the upstream failed
relay whole-shot result after two relay legs. The trajectories cover the first
and both later PriorTilt phase boundaries, and the first two relay leg
boundaries. Comparisons include binary64 bits of V2C, C2V, posterior,
PriorTilt offset or relay gamma, and hard decisions as applicable. Separate
C++ tests verify signed-zero and tie semantics, exact dense/active semantic
state including histories, checkpoint restore, prior padding, keyed draws,
and actual-work counters.

To regenerate the checked-in compact fixture, obtain the two source
revisions listed above and run:

```sh
python tests/fixtures/kernel_trace_build.py \
  --priortilt-source /path/to/PriorTiltDecoder \
  --relay-source /path/to/relay \
  --output tests/fixtures/kernel_source_trace.txt
```

The generator verifies the file hashes and runs the instrumented copies in
temporary directories. It uses Cargo lock files and the existing cached
dependencies. The fixture's relay build succeeded with the local Rust 1.89
toolchain and `--ignore-rust-version` because the pinned manifest declares
Rust 1.92. The release arithmetic source files compared here have the
verified hashes above. The trace generator does not replace any dependency
or production source.

## Exact local throughput optimization

The benchmark kernel counts dense outputs after the complete C2V/V2C pass. The check kernel tracks the two smallest magnitudes including multiplicity. The common variable degrees one through four use a register-sized prefix/suffix computation with the same accumulation order. PriorTilt collects outgoing extrema within the reverse V2C pass, with a separate scan on exact cache hits. Source fixtures, absolute clocks and replayed RNG stay unchanged.

On 32 held-out Gong BB144 streams per family, a pinned single-core interleaved benchmark measured median paired CPU speedups of 1.121× for standard messages, 1.119× for full-state PriorTilt and 1.161× for full-state relay. Every batch preserved window and endpoint bytes, including work counters. [Timing summary](../provenance/kernel_optimization_summary.csv) · [Batch timings](../provenance/kernel_optimization_timings.csv)
