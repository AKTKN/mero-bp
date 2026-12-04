# Comparator and paper metric audit

The configuration uses the standard X- and Z-memory experiments in Ye and
Delfosse, *PriorTilt: Decoding quantum LDPC codes with sparse perturbations of
belief propagation priors*. The physical rate is the published CNOT error
probability. BB144 uses 12 cycles under the Bravyi uniform circuit-level model.
BB70 and GB102 use 9 cycles under the Tripier moving-qubit model with loss and
leakage excluded. A simulator view called `xyz` retains the whole detector
stream of each single-basis memory circuit. The paper's dedicated BB144
joint-decoding circuits are outside this benchmark.
[Paper v1, §V](https://arxiv.org/html/2611.13373v1#S5) ·
[Author circuit manifest at 8eefd37](https://github.com/ionq-publications/PriorTiltDecoder/blob/8eefd37d694b5942fe60ec6d5c82ce97f3d2a450/StimCircuit/manifest.json)

## Exact configuration

[paper_parameters.json](paper_parameters.json) contains the adapter parameters and
the exact PriorTilt rate lookup. The review used the local author checkout at
`8eefd37d694b5942fe60ec6d5c82ce97f3d2a450`. All 13 schedules match the full
precision of `THREE_PHASE_SCHEDULES`, the task table, and every standard
`decoder_params` row in the authors' nine comparator CSVs. The CSVs contain
26 rows for each comparator, one per code, rate, and memory basis. All 78
rows report zero discards. GB102 at 0.0005 deliberately uses the schedule
optimized at 0.0008, as the authors' `optimized_at` field records.
[Author schedule source](https://github.com/ionq-publications/PriorTiltDecoder/blob/8eefd37d694b5942fe60ec6d5c82ce97f3d2a450/priortilt/params.py) ·
[Author paper CSVs](https://github.com/ionq-publications/PriorTiltDecoder/tree/8eefd37d694b5942fe60ec6d5c82ce97f3d2a450/simulation_results/paper_data)

| Decoder | Native budget | Stopping rule |
|---|---|---|
| MERO-BP | 18,060 iterations | First syndrome-consistent correction or cap |
| PriorTilt F64 | 60 ordinary iterations plus at most 3,000 modified rounds of six iterations (18,060 total) | First syndrome-consistent correction or cap |
| RelayDecoderF64 | Initial leg of 80 iterations plus at most 300 later legs of 60 iterations (18,080 total) | First syndrome-consistent correction or cap |
| Upstream BeamSearch | Width 32, 40 initial iterations plus at most 10 rounds of 30 iterations (340 maximum sweeps along one branch) | First syndrome-consistent result or search exhaustion |

PriorTilt's Rust code chooses an offset phase from the number of completed
modified rounds just before computing the next round's offsets. Rounds
`1..b1`, `b1+1..b2`, and `b2+1..3000` use phases 1, 2 and 3. The native
schedule tuple is `(prob_positive, pos_coef, neg_coef, threshold_factor)`.
The native API applies the minus sign to the nonnegative `neg_coef`. In
the `priortilt-global-shot-v1` policy, the adapter resolves the requested
seed 2026120401 against the sample identity and stream, then reseeds the
Rust `rand` 0.8.8 generator from each absolute shot ID. The configured
MERO stream is separate and requests its released seed 2026120101.
[Rust scheduler and native API](https://github.com/ionq-publications/PriorTiltDecoder/blob/8eefd37d694b5942fe60ec6d5c82ce97f3d2a450/decoder/src/lib.rs) ·
[Simulator PriorTilt adapter](https://github.com/AKTKN/qec-decoder-sim/blob/ca3bab60a13f770c4afc274ccc0d0cd25d006d2f/src/qec_decoder_sim/decoders/adapters/priortilt.py)

Relay Table I and the CSVs agree on `gamma0` and the uniform interval for
each code. The CSV counts the initial leg in `max_rounds=301`. The
native setting `num_sets=300` counts the subsequent legs. In Relay 0.3.0
(`5eb5b8fc61b2169066962ef90e4a6826024b5565`), `alpha: null` selects a
constant scaling of 1.0. The exposed iteration scaling factor takes effect
with `alpha: 0`. The F64 constructor uses no optional clipping,
quantization, or fixed gamma matrix here. The simulator resolves
`relay-fixed-per-shot-v1` with requested and effective seed 0. Native
`decode_detailed` reseeds `StdRng` and initializes the BP state on every
shot. The serial batch API calls that method for each row.
[PriorTilt paper, Table I](https://arxiv.org/html/2611.13373v1#S5.T1) ·
[Relay native decoder](https://github.com/trmue/relay/blob/v0.3.0/crates/relay_bp/src/bp/relay.rs) ·
[Relay scaling implementation](https://github.com/trmue/relay/blob/v0.3.0/crates/relay_bp/src/bp/min_sum.rs) ·
[Relay Python binding](https://github.com/trmue/relay/blob/v0.3.0/crates/relay_bp_py/src/bp/relay.rs)

BeamSearch uses the `beam32_340iters` preset from the authors' upstream
`5100dc0520672ed2c5b3801f02e62eeb88bd3613` implementation. Its named
preset sets width 32, 40 initial iterations and 30 iterations per round,
and inherits `max_rounds=10` and `num_results=1` from the Sinter wrapper.
This accounts for the result limit omitted from the PriorTilt paper CSVs.
The C++ decoder returns upon finding one syndrome-consistent result. The
simulator's persistent sidecar builds a fresh native engine for each
nonzero shot. The native `iter` getter refers to the latest inner loop's
counter. The 340-sweep limit describes branch depth. Summed branch work
and native iterations are unavailable in the simulator's stored rows.
[BeamSearch paper v2](https://arxiv.org/abs/2512.07057v2) ·
[Named preset](https://github.com/ionq-publications/BeamSearchDecoder/blob/5100dc0520672ed2c5b3801f02e62eeb88bd3613/simulation_functions.py) ·
[Wrapper defaults](https://github.com/ionq-publications/BeamSearchDecoder/blob/5100dc0520672ed2c5b3801f02e62eeb88bd3613/sinter_beamsearch.py) ·
[Native C++](https://github.com/ionq-publications/BeamSearchDecoder/blob/5100dc0520672ed2c5b3801f02e62eeb88bd3613/decoder/src_cpp/beam_search.hpp)

The simulator exports PriorTilt's `priortilt.iterations`,
`priortilt.rounds`, `priortilt.native_converged` and
`priortilt.syndrome_consistent`. The round counter includes a partially
executed final round. The native decoder also has offset statistics, which
the adapter resets and keeps internally. Relay's public
`relay_bp.converged` field carries the syndrome-consistency role and
`relay_bp.iterations` counts the work across executed legs. BeamSearch
stores `beamsearch.syndrome_consistent`.
[Simulator decoder registry](https://github.com/AKTKN/qec-decoder-sim/blob/ca3bab60a13f770c4afc274ccc0d0cd25d006d2f/src/qec_decoder_sim/decoders/registry.py) ·
[Simulator BeamSearch adapter](https://github.com/AKTKN/qec-decoder-sim/blob/ca3bab60a13f770c4afc274ccc0d0cd25d006d2f/src/qec_decoder_sim/decoders/adapters/beamsearch_upstream.py)

The MERO profile comes from the repository's released default. Its
`recompute_interval=8` recomputes the history sums on absolute iterations
divisible by 8. The two configured history windows are both length 8.
[Released MERO configuration](../../../configs/mero_default.json) ·
[History implementation](../../../cpp/src/memory.cpp)

## Paper reference statistic

The authors count a shot if any observable bit differs. The paper reports
the sum of each basis's observable mismatch rate divided by extraction
cycles. Recomputing `errors / shots / syndrome_rounds` from the nine
standard raw CSVs matched all 78 basis values in `paper_figure_data.csv`
exactly. The supplied one-sigma reference uncertainties also matched,
using `sqrt(max(errors, 1)) / shots / syndrome_rounds`. At BB144
`p=0.003`, the resulting 12-cycle X+Z rates are approximately
`5.74060e-5` for PriorTilt, `1.08481e-4` for Relay and `1.10142e-4` for
BeamSearch. These values are author reference data.
[Author aggregation and simulation](https://github.com/ionq-publications/PriorTiltDecoder/blob/8eefd37d694b5942fe60ec6d5c82ce97f3d2a450/simulation_functions.py) ·
[Author figure data](https://github.com/ionq-publications/PriorTiltDecoder/blob/8eefd37d694b5942fe60ec6d5c82ce97f3d2a450/simulation_results/paper_data/paper_figure_data.csv)

At the lowest rates, the published experiments used between 100 million and
one billion shots **per basis and comparator**. The new million-shot
design has limited precision in that range. The campaign's uncertainty
and its separate invalid-correction failure metric are computed from its
own counts.

## Bounded installed-engine probes

Run the audit from the repository root with the intended Python environment
and the two Git checkouts at the revisions above.

```bash
python benchmarks/platform/priortilt_paper/scripts/audit_paper.py \
  --author-source "$PRIOR_TILT_SOURCE" --beam-source "$BEAMSEARCH_SOURCE" --native
```

The probes used single-thread Python commands with
`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1`
and tiny synthetic matrices. They validate scheduling, seed semantics and
native availability independently of the physical pilot. The command
exited 0 in the clean pinned validation environment.

| Engine | Probe | Observed result |
|---|---|---|
| `priortilt-rs==1.0.0` | For each schedule and each of three marked phases, decode an impossible syndrome on a `2×2` matrix at caps `1,b1,b1+1,b2,b2+1,2999,3000`. Zero the offset coefficients and activate eligibility only in the marked phase. | All 273 native calls counted exactly two eligible nodes per active round, six iterations per modified round, and zero extra rounds after the cap. |
| `relay-bp==0.3.0` | With each code's exact settings, compare fresh decodes, serial batch, reversed batch and reused two-chunk decoding for a repeated attainable syndrome, an impossible syndrome and a zero syndrome on a `3×2` matrix. Independently recompute detector parity. | Corrections, posteriors, iteration counts and success flags agree exactly. The attainable hard case needs 86/88/89 iterations for BB144/BB70/GB102 with seed 0 and returns the other binary solution at iteration 84 with seed 1. The impossible case uses all 18,080 iterations and the zero case stops at 1. |
| `beam-search-decoder==0.1.0+upstream.5100dc0` | Ask the persistent simulator sidecar for corrections on a full-rank `3×3` matrix and solve its three parity equations directly. The source review also checked the native getters against all five preset fields in a bounded local probe. | All eight ordered and repeated sidecar requests returned the unique binary correction. |

The Rust/Python versions above were read from installed distribution
metadata. The source checkout audit used `git rev-parse HEAD` for PriorTilt
and BeamSearch, and `git ls-remote --tags https://github.com/trmue/relay.git`
plus a shallow `v0.3.0` checkout for Relay. The reproducible source audit
reads the committed CSVs and parses the committed parameter declarations
without running the authors' simulation. The paper repository's
noncommercial circuit bytes and source stay outside MERO's public tree.
[Author license](https://github.com/ionq-publications/PriorTiltDecoder/blob/8eefd37d694b5942fe60ec6d5c82ce97f3d2a450/LICENSE)
