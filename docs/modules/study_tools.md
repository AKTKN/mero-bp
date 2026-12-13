# Serial and layered study tools

## Detector schedules

`mero_bp.schedules.build_schedules(H, times)` takes a binary matrix of shape
(M, N) and an integer vector of length M. Each result contains nonempty lists of
zero-based detector indices. Every detector appears exactly once. Two detectors
conflict whenever they share any mechanism, including an even number of shared
mechanisms. All colorings preserve the input row order as the initial priority.
When reordering physical checks, permute the times with the checks and map the
resulting row numbers back to the decoder's coordinate system.

| Key | Forward order |
| --- | --- |
| `serial` | One check per layer, in input order |
| `greedy` | Global first-fit coloring in input order |
| `timeblock` | Separate first-fit colorings in increasing round order |
| `wavefront` | Stagger the second half of each round with the first half of its successor. Forbid colors still occupied by any earlier round outside this pair. |
| `sparse2` | Start from global greedy coloring. Move one check at a time to a legal color that strictly reduces distance-two pairs, for up to eight passes. Keep every original color nonempty. |

`structure` checks coverage and independence. Its `layers` counts scheduled barriers.
`dependency_depth` counts the longest chain of check conflicts oriented by the
forward schedule. These can differ even in pure schedules. `distance2_pairs`
counts unordered within-layer pairs with a common neighbor in the check conflict
graph. `time_inversions` counts conflicting pairs from different times in which
the later check runs first. `cross_time_pairs` counts all such cross-time edges.
The distance-two control may also change temporal order. Compare both statistics
before drawing a causal conclusion.

## Controlled interventions

`factorial` starts with per-round greedy coloring. In each round with M checks
and K initial colors, the upper budget is max(K, min(3K, floor(0.6M))). The
middle budget is the rounded-down midpoint. Each increased budget limits layer
width to ceil(M / budget) during coloring. If this needs too many colors, the
algorithm falls back to the original coloring. It then halves the largest layer
until the exact budget is reached. Identical budgets are coalesced.

For each budget, nested disjoint swaps move one check in each direction between
two different rounds, preserving every layer's size. Each selected pair makes
two layers mixed. Targets of 0%, 25%, 50%, and 100% refer to the share of mixed
layers and round to the nearest pair. Singletons and conflicts can prevent a
target from being attained. Use `mixed_fraction` for the realized share of
mixed layers. `purity` is the sum of the largest single-round population of
each layer divided by the total number of checks. A fully mixed set of layers
can still have high purity. A color split can also leave the ordering of all
conflicting updates unchanged.

## Offline failure analysis

`ModelDiagnostics(H, O, priors)` owns validated CSR matrices and a probability
vector in the same N-column domain. Syndrome vectors have length M. Hard
decisions, sampled faults and the activity mask have length N. Each call returns
scalar measurements for a single shot. The analysis receives sampled truth only
after decoding.

For nonconvergence, `nc` computes the residual d = s XOR Hx, differences
x XOR truth, and the boundary of S consisting of inactive mechanisms sharing a
check with S. The neighborhood uses ordinary incidence. Gaussian elimination
over GF(2) checks solvability of H restricted to S, then to S plus its boundary.
Sparse supports use integer column pivots. Broad supports can use a row cache
when the packed matrix fits the 32 MiB bit budget. A soluble residual establishes
the existence of a valid correction in this subspace. Its observable class and
the decoder's ability to reach it remain separate questions.

For wrong logical convergence, `mc` builds an index of joint H and O signatures
on first use. For every pair in the current support, look up third columns whose
signature equals the pair XOR. Such a triple preserves both syndrome and logical
word. Toggle the triple with the largest strict reduction in the product of prior
odds, breaking ties by sorted column IDs. Each move turns two occupied positions
into one or three into zero. Repeat to a local fixed point for both the decoder
and sampled representatives. Each step inspects support pairs without enumerating
all pairs in the model. Every probability is interpreted as the exact rational
value of the supplied binary64 number. Products of (1-p)/p compare costs without
rounding the logarithms. `cost_order` is the sign of the reduced decoder cost
minus the reduced truth cost. This test describes local representatives. It
cannot certify global class optimality or an unavoidable error.

## Paired statistics and tests

`auroc` treats larger scores as more risky and gives ties half credit. A missing
class yields NaN. `risk_coverage` accepts scores up to and including a threshold,
keeping entire ties together. For the minimum absolute marginal gate, use the
negative of that marginal magnitude. `mcnemar` compares failure bits in matched
shot order and returns rescues by the second method, regressions, and the exact
two-sided binomial p-value on discordant pairs. `holm` adjusts a declared
family of comparisons in original order.

`tests/python/test_study_tools.py` checks every 2 by 3 binary matrix against
brute force, hand-computed cost and statistical cases, and the real BB144
fixture's conflict-free schedules and intervention counts.
