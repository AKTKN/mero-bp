# Serial and layered study engine

The opt-in C++17 `StudyDecoder` in `mero/study.hpp` owns a `Graph`, positive original log odds, a `StudyOptions` configuration, one mutable shot state and reusable scratch. It accepts the same canonical binary CSR shapes as `Graph`, with checks H(M,N) and observables O(K,N). The existing `Decoder` and default MERO API retain their numerical contract. Study flooding is the simultaneous control for the horizontal kernel. Its delta summation order and first extrinsic clipping can differ from the historical MERO prefix/suffix implementation.

## Scheduling and state

* `SchedulePlan(graph, layers, order)` takes zero-based check IDs. An empty table requests flooding. Otherwise each check appears exactly once. Each nonempty layer must have disjoint variable neighborhoods. One check per layer gives check-serial. Only layers are reordered. Fixed order follows the table. Alternating order reverses even absolute sweeps. Random order uses unbiased Fisher–Yates with the MERO shot key, a separate schedule tag and the absolute sweep.
* `reset(syndrome, shot_id)` takes M binary bytes and a uint64 identity. It restores the original prior, zero hard candidate, zero messages and initial histories. A zero syndrome is valid at sweep zero.
* `run(plan, sweeps, stop_on_valid)` spends a relative budget and first checks the current state. The caller provides the cap explicitly. Passing false forces the whole budget even from a valid state. A new plan continues from the same messages, tilt, memory and sweep clock. Depth adds the actual layer count for each completed sweep, with one for flooding.
* `state()` borrows the live state until the next mutation. `snapshot()` makes an owning copy including syndrome, residual, key, absolute phase, fields, C2V messages, memory, tilt statistics, winner and activity histories. `restore(copy)` resumes it on the originating decoder. Plans and snapshots must stay with that decoder and cannot outlive it. Scratch is overwritten on use and is excluded. The caller serializes access and keeps observable truth outside decoding.

## One sweep

Let L be the prior, r the C2V messages and F the unclipped running field initialized to L. A check reads `clip(F_i − r_ai + b_i + P_i − λ c_ai)` for each incident variable i, where b, P and c are frozen from the preceding sweep. The check applies sign-bit parity and two minima with multiplicity. A tie assigns the first minimum to the first canonical column. A degree-one constraint uses the configured magnitude limit. An empty row contributes no messages and still counts for parity. The optional ramp scales messages by `1 − 2^(-t)` for absolute sweep t. Each changed edge adds its new-minus-old message to F. Layered updates are immediately visible to subsequent layers. Simultaneous flooding applies the deltas to a separate copy of F while every check reads the previous F.

At the beginning of sweep t, the previous marginal history determines γ(t). The observation after all checks is `R(t) = clip(F + b(t))`. The next V2C memory uses `P(t) = γ(t) [R(t−1) − L]` and `c(t) = γ(t) [r(t−1) + c(t−1)]`. Each edge consumes its previous carry once before replacing it. The common term and destination correction enter V2C only. The default warmup suppresses memory for two completed sweeps.

| Memory option | Rule after warmup |
| --- | --- |
| none | γ = 0 |
| constant | Fixed γ, default 0.15 |
| adaptive | Existing MERO marginal window and strength, default window eight |
| track | Replace the two moving means by exponential estimates of R and absolute R, initialized to L and updated at the end with gain 1/4. Use the MERO strength formula on the preceding estimates. |
| pulse | Use the track estimates. Compare the MERO numerator to 1/16, 3/16, 3/8 and 5/8 times the denominator and return the corresponding level 0, 1/8, 1/4, 1/2 or 3/4. Equality selects the higher level. |

Track and pulse are deterministic study choices. Their memory updates consume no random variates and use no hyperbolic tangent. Pulse avoids division in the strength computation. Optional randomized schedules and tilt have independent controls.

The [PriorTilt](https://arxiv.org/abs/2611.13373) option uses the package [offset rule](offset.md) attributed to Min Ye and Nicolas Delfosse. The default pulse at the beginning of sweep 61 consumes completed sweeps 55–60. It enters R(61) and the outgoing V2C for sweep 62. The completed sweep records extrema of the final extrinsics and marginal. Switching plans leaves the pulse and RNG clocks untouched.

## Diagnostics and checks

A hard bit is one at R ≤ 0. Changed bits toggle neighboring residuals. Validity means zero residual. Each completed call reports K observable bits, original-prior cost, minimum absolute marginal, iterations, depth, and `hist`, the cumulative number of changes of minimum-input edge on checks unsatisfied at sweep entry. First visits do not count. With diagnostics enabled, `run` contains the current same-winner streak for each check, zero for an empty row. The N-byte `active` mask identifies variables with at least one transition **between** the most recent 64 completed hard decisions. The initial zero guess is excluded. The implementation needs only the last flip time.

Storage for E check edges is O(E + M + N + nnz(O) + K) plus the selected finite marginal and tilt histories. Each retained snapshot adds one state copy. No trajectory is required. `cpp/tests/test_study.cpp` checks a direct exclusion-sum oracle, exact tiny and forced-pulse cases, schedule validity, within-layer permutations, independent parity, active windows, winner streaks, memory strengths and snapshot continuation across random and alternating plan switches.

## Online continuation and batch execution

The Python study interface exposes a relative sweep budget for each run. On
a stalled trajectory the alternate schedule takes the remaining portion of
the original cap. A flagged valid candidate changes to the other schedule,
retaining the current messages. If the NC switch already happened, the held
trajectory changes back to the initial schedule. The C++ continuation keeps
an independent snapshot for the best valid original-prior cost and returns
the actual sweeps and depth separately from the selected state. Adaptive
stopping selects the first strictly lower-cost valid solution. A fixed hold
selects the minimum cost over its full budget, retaining the earlier solution
on ties. No observable truth is passed to this policy.

The optional study batch extension applies one schedule to contiguous uint8
syndromes of shape (B,M) with explicit uint64 IDs of length B. It returns
observable bytes (B,K), iterations, validity and prior cost. A 256 MiB output
limit applies per call. It uses one fresh decoder per worker and no nested
parallelism. Standard builds and the PBS experiment do not enable this module.

## Portable risk computation

The first PBS pilot agreed with the local run on every classification,
iteration count, cost, minimum absolute marginal and hard-decision diagnostic.
NumPy log1p in the two-feature score differed in 73 of 1,344 rows by up to two
binary64 representable steps. The exact-equality pilot stopped. Use a fixed
40-digit decimal context and round-to-nearest-even logarithm for the two
scalar log1p terms, then return to binary64. A bounded cache stores only
computed scalar log values. The message kernel, policy and frozen thresholds
are unchanged. On the Dev preparation host, portability.py replays the NC
switches, checks the original score and compares all gate decisions. All
23,966 first-valid rows agreed at each of 1%, 2% and 5%.
