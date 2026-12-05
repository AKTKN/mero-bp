# Persistent-state sliding-window decoding: implementation and experiment specification

Version: 1.0 — 2026-12-06

## 1. Objective and authorized scope

Implement and evaluate an independent research module inside `AKTKN/mero-bp` for sliding-window decoding with reusable inference state. The inner decoder families are **standard min-sum BP, PriorTilt, and relay-bp**. The question is whether retaining overlap-region messages and, separately, decoder history reduces decoding work at an acceptable logical error rate relative to restarting each window.

This task authorizes implementation, local tests, source-conformance checks, a small public-implementation reproduction, the paired simulation campaign, and analysis. This document specifies work for Codex; it does not report experiments already performed.

Keep production MERO-BP, its defaults, public constructor, native extension, and existing benchmark configurations unchanged. Do not add MERO as a fourth experimental decoder. Do not add adaptive gain control, prediction/search, an ensemble, or a new postprocessor to the main comparison.

The user's future idea is **adaptive advancement**: keep a sufficiently large observation window but increase the number of committed rounds, and thus the shift, when accumulated decoding work allows catching up. This changes the stride `F`, rather than merely shrinking `W`. Record this direction in `FUTURE_WORK.md`. **Do not implement or tune adaptive W/F in this task.** All primary comparisons use fixed W and F. Record actual committed-round counts and work so a later stride experiment can reuse the data format.

The approximate 200,000-shot budget refers to **independent complete physical memory experiments shared across arms**, not 200,000 decoder calls, windows, or extraction rounds. Disclose the multiplication by the number of arms. Use at most eight CPU cores locally, with one native thread per worker.

## 2. Inspected sources and repository integration

The following revisions were inspected when preparing this specification. They are reproducibility anchors, not instructions to reset the user's working tree.

| Source | Inspected revision | Role |
|---|---|---|
| `AKTKN/mero-bp` | `4db2a4a7540e10fa3e43e320e82162969d2b49ee` | Host repository and existing parameter profiles |
| `AKTKN/qec-decoder-sim` | `2cd4c672c0aef7a5bfde666969e120e1e7254891` | Circuit construction, matrix preparation, sampling, evaluation conventions |
| `gongaa/SlidingWindowDecoder` | `05d6b1f478f2b044effdc7477278647dfb99db07` | Reference window driver and BB circuit |
| `ionq-publications/PriorTiltDecoder` | `8eefd37d694b5942fe60ec6d5c82ce97f3d2a450` | PriorTilt update and state semantics |
| `trmue/relay` | `5eb5b8fc61b2169066962ef90e4a6826024b5565` | Audited relay update and leg semantics |

Read current `AGENTS.md`, repository status, and installed dependency identities first. If the working revisions differ, audit the relevant differences and record the actual pins in `SOURCE_MANIFEST.json`. Never silently replace a source profile because a later package default differs. Preserve attribution and applicable source notices for adapted code. Keep reference-only dependencies and upstream source copies outside the production package.

The existing root instructions describe a single production decoder. The user's current request explicitly authorizes these three decoders in this isolated experiment. Record that narrow scope in the experiment's `AGENTS.md`; do not rewrite the root instructions to relax unrelated requirements.

### 2.1 Suggested layout

```text
experiments/sliding_window_state_reuse/
  AGENTS.md
  STATUS.md
  README.md
  SOURCE_MANIFEST.json
  THIRD_PARTY_NOTICES.md
  pyproject.toml
  CMakeLists.txt
  configs/
    reference_bb72.yaml
    main_bb144.yaml
    diagnostics.yaml
  docs/
    ALGORITHMS.md
    GRAPH_AND_COMMIT_CONTRACT.md
    STATE_AND_CLOCK_CONTRACT.md
    VALIDATION_REPORT.md
    EXPERIMENT_REPORT.md
    FUTURE_WORK.md
  src/mero_bp_sliding_ablation/
    circuit_profile.py
    temporal_model.py
    reference_harness.py
    sampling.py
    runner.py
    results.py
    analysis.py
    cli.py
  cpp/
    graph_view.*
    check_update.*
    variable_update.*
    min_sum.*
    prior_tilt.*
    relay.*
    state_transport.*
    window_engine.*
    counters.*
    bindings.cpp
  tests/
    cpp/
    python/
    fixtures/
  outputs/                 # ignored generated outputs
```

Names may follow local conventions, but the isolation boundary is mandatory. Use a separately named extension and Python import namespace. Prefer C++ for per-edge/per-iteration/per-window loops and Python for preparation, orchestration, aggregation, and plotting. A batch call must run the entire sequence of windows natively; avoid millions of Python-to-native calls, one per BP sweep or window. Do not depend on MERO private C++ ABI or silently monkeypatch an installed decoder.

### 2.2 Reuse public simulator functionality

At the inspected simulator revision:

- `qec_decoder_sim.benchmark.providers.build_circuit` returns a `CircuitArtifact` with semantic detector records, including `round`, `basis`, `check_id`, and `boundary`.
- `prepare_circuit` returns a prepared point with its artifact and projected views. A `PreparedView` supplies `detector_map`, `raw_dem`, `matrix_model`, and `model_hash`; it does **not** itself carry the semantic round table.
- `qec_decoder_sim.dem_manager` exports `DemMatrixSpec`, `DemMatrixModel`, and `build_dem_matrices`.
- `SamplingIdentity` and `DemSampler` support deterministic, bounded, packed sampling in fixed 256-shot source blocks.
- External protocol-2 factories are supported, but the first implementation can use an independent experiment runner importing these public preparation and sampling components.

Prefer the independent runner. It can collect per-window histograms without changing the simulator's metadata schema. Keep the exact public API call signatures under a small compatibility module, tested against the pinned simulator. Do not copy the whole simulator or add upstream adapters.

If an external factory is also useful, use the existing `module:function` protocol, `create(view, resolved, resources)`, and `decode_batch(detectors, context)`. Bind a semantic temporal sidecar to the model hash. Protocol metadata may carry scalar per-shot counters; a scalar total-iteration field cannot substitute for a per-window iteration histogram.

## 3. Mathematical objects and causal graph construction

All parity operations below are over GF(2). Prepare one global, undecomposed detector-error model for each finite memory experiment:

\[
H\in\mathbb F_2^{m\times n},\qquad
O\in\mathbb F_2^{k\times n},\qquad
\boldsymbol p\in(0,1)^n,\qquad
L_i=\log\frac{1-p_i}{p_i}.
\]

Here a column is a **fault-mechanism variable**, not necessarily a data qubit. A shot supplies detector vector \(s\in\mathbb F_2^m\); its true observable vector \(\ell\in\mathbb F_2^k\) is available only to the evaluator. The decoder predicts \(\hat\ell=O\hat e\). It must never receive sampled fault truth or true observables.

Build the main matrix once using raw hyperedges, exact joint detector-and-observable support merging, and explicit conflict handling. Preserve the chosen extraction options and repetition representation. Do not remerge columns separately in each window: two variables can have the same currently visible support but different future support or logical action. Preserve observable-only mechanisms and their contribution to the sampled truth.

### 3.1 Stable temporal identity

Use `CircuitArtifact.detectors` and the selected view's detector map to assign every selected detector to its ordered detector block \(\tau(a)\in\{0,\ldots,T-1\}\). Preserve the physical extraction-round index and initial/terminal boundary kind separately. Do not infer time from an arbitrary coordinate axis, graph coloring, or `detector_id // constant` outside an audited reference fixture.

For every nonempty column, define

\[
o(i)=\min_{a:H_{ai}=1}\tau(a),\qquad
z(i)=\max_{a:H_{ai}=1}\tau(a).
\]

The owner \(o(i)\) is a graph bookkeeping convention; it is not an estimate of the physical fault time. Store stable global variable IDs, check IDs, and edge IDs `(global_check_id, global_variable_id)`. A ring-buffer position is never an identity.

A window with left block \(b_w\), size W, and right block \(r_w=\min(b_w+W-1,T-1)\) contains check set

\[
\mathcal A_w=\{a:b_w\le\tau(a)\le r_w\}
\]

and every uncommitted, nonempty variable with \(b_w\le o(i)\le r_w\). Its matrix is the restriction to these rows and columns. Check factors beyond the observed frontier are absent; their syndrome values must not be read. Known graph structure may be prepared in advance.

A variable at the right frontier can have later incident checks which are not yet visible. Keep its identity and physical prior. Add those edges when their checks enter the window. The main profile uses real fault variables, corresponding to the reference's `method=0`; do not substitute synthetic boundary variables in the main reuse comparison.

Validate the temporal span \(z(i)-o(i)+1\). For the selected BB profile, check the expected one/two-block support against the actual prepared model. Verify the chosen W/F leaves a future-observation buffer for committed variables. The implementation must test this from the graph, not assume it from the code name. The primary W=6,F=1 setting and reference/diagnostic W=3,F=1 satisfy this for span two.

Require \(1\le F\le W\). To observe the full support of every nonterminal committed column, require \(W\ge F+\Delta_{\max}-1\), where \(\Delta_{\max}=\max_i(z(i)-o(i)+1)\). For span two this is W>=F+1. Also check the actual per-window support directly, including initialization and terminal boundaries.

### 3.2 Commit, syndrome, and observable invariants

For a nonterminal window, set

\[
\mathcal C_w=\{i:b_w\le o(i)<b_w+F\},\qquad
\mathcal K_w=\{a:b_w\le\tau(a)<b_w+F\}.
\]

The final window commits **all** remaining real variables and retires all remaining checks. Determine the final window from the actual detector-block plan, including the terminal readout block; do not calculate it from extraction-round count alone.

Let \(\mathcal C_{<w}\) be previously committed columns and \(\hat e_{\mathcal C_{<w}}\) their immutable decisions. The residual used at window w is

\[
s_a^{(w)}=s_a\oplus
\bigoplus_{i\in\mathcal C_{<w}}H_{ai}\hat e_i.
\]

For every retiring check, all its currently uncommitted neighbors belong to \(\mathcal C_w\). Therefore the commit residual is computable from the committed prefix alone:

\[
\rho_a^{(w)}=s_a^{(w)}\oplus
\bigoplus_{i\in\mathcal C_w}H_{ai}\hat e_i,
\qquad a\in\mathcal K_w.
\]

Apply the commit exactly once:

\[
s^{(w+1)}=s^{(w)}\oplus H_{:,\mathcal C_w}\hat e_{\mathcal C_w},
\qquad
\hat\ell\leftarrow\hat\ell\oplus O_{:,\mathcal C_w}\hat e_{\mathcal C_w}.
\]

The implementation may retain only active/future residual buffers instead of a full syndrome copy. Keep enough pending parity information for crossing supports. Retired-check residuals remain in a sticky failure record. Never revise a committed decision or erase a previous inconsistency when later observables happen to match.

Columns with empty H support must have an explicit policy. They supply no syndrome information. For the main positive-LLR profile the decoder chooses their prior-mode value, usually zero, and their sampled logical effect remains in the evaluator. Test a synthetic observable-only column even if no such column occurs in the selected BB instance.

## 4. Inner decoder algorithms and numerical contracts

An iteration is one complete synchronous flooding sweep, starting with C2V and followed by marginal/V2C/history updates. Keep a common stopping and export protocol across experimental modes, but preserve each source decoder's numerical conventions. In particular, do not import MERO's clip of 128 into PriorTilt or relay silently.

For standard min-sum, with V2C \(v_{i\to a}\) and C2V \(m_{a\to i}\),

\[
m_{a\to i}^{(t)}=
\alpha(-1)^{s_a^{(w)}}
\prod_{j\in N(a)\setminus i}\operatorname{sgn}(v_{j\to a}^{(t-1)})
\min_{j\in N(a)\setminus i}|v_{j\to a}^{(t-1)}|,
\]

\[
R_i^{(t)}=L_i+\sum_{a\in N(i)}m_{a\to i}^{(t)},\qquad
v_{i\to a}^{(t)}=L_i+\sum_{c\in N(i)\setminus a}m_{c\to i}^{(t)}.
\]

Use \(\alpha=1\), float64, and no memory, bias, decimation, or OSD. Record hard-decision and zero-sign conventions, degree-one treatment, summation order, and saturation behavior in `ALGORITHMS.md`. Define these operational details explicitly and test them. The main standard kernel may use PriorTilt's unmodified plain-min-sum numerical conventions for a direct zero-bias conformance test. Do not enable compiler fast-math or implicit reduced precision.

### 4.1 PriorTilt

Implement the source's prior-offset algorithm, including its partial-round statistics. It uses

\[
R_i^{(t)}=L_i+b_i^{(t)}+\sum_a m_{a\to i}^{(t)},\qquad
v_{i\to a}^{(t)}=L_i+b_i^{(t)}+\sum_{c\ne a}m_{c\to i}^{(t)}.
\]

The initial segment has 60 iterations. Each subsequent modified round has six iterations. The last six iterations of the initial segment supply the first offset statistics. For one completed six-iteration statistics interval, retain the posterior sum \(S_i\), and minimum/maximum over **both posteriors and all outgoing V2C messages**. If \(S_i<\theta L_i\), replace the offset by

\[
b_i=\begin{cases}
c_+\max(-u_i^{\min},0),&U_i<\pi,\\
-c_-\max(u_i^{\max},0),&U_i\ge\pi.
\end{cases}
\]

For ineligible variables, set the new offset to zero. This condition uses the **sum**, not its average. Offset replacement does not reset BP messages. Reset only the interval statistics at an ordinary pulse. Preserve the exact source order of eligibility, RNG use, assignment, and updates.

Freeze the existing BB144 p=0.003 paper-profile coefficients across all reuse modes:

| Modified-round range | pi | c+ | c- | theta |
|---|---:|---:|---:|---:|
| 1–120 | 0.196 | 0.5 | 0.392 | 1.4 |
| 121–1000 | 0.118 | 0.5 | 0.56 | 1.4 |
| 1001 onward | 0.1396 | 0.2 | 1.75 | 2.1755 |

Validate these ranges against source tests: the schedule boundaries are counts of completed modified rounds, not BP iterations. Keep native numerical behavior, including the absence of a MERO clip, separate from mathematical shorthand. Do not replace the parameter profile with the simulator's unrelated single-phase default. Resolve enough allowed modified rounds to cover the predeclared stream-sweep bound, retaining the last phase thereafter; a native `max_rounds` must not truncate a global-clock stream before its declared per-window caps.

### 4.2 Relay-BP

Use the source recurrence

\[
L_{i,\mathrm{eff}}^{(t)}=(1-\gamma_i)L_i+\gamma_iR_i^{(t-1)},
\]

\[
R_i^{(t)}=L_{i,\mathrm{eff}}^{(t)}+\sum_a m_{a\to i}^{(t)},\qquad
v_{i\to a}^{(t)}=L_{i,\mathrm{eff}}^{(t)}+\sum_{c\ne a}m_{c\to i}^{(t)}.
\]

The marginal in this recurrence updates every iteration; it is not a frozen anchor. Freeze the existing benchmark settings: initial segment 80, initial gamma0=0.125, subsequent legs of 60 iterations, per-variable gamma uniform in [-0.24,0.66), alpha=None (scaling 1), float64, and first syndrome-consistent result (`stop_nconv=1`). The simulator's general gamma0=0.1 default is not this selected profile.

At a genuine relay-leg boundary, retain current R, draw/load the next gamma vector, reset C2V to zero and V2C to physical L, and reset the leg-local iteration counter. **A window shift is not a relay-leg boundary.** Execute genuine leg resets even in reuse modes; suppressing them would define another decoder.

A global-clock stream can outlast 300 legs. Permit enough legs to cover the predeclared stream cap, without allocating an all-legs-by-all-variables table. Preserve the same draw law and leg length. Record the resolved bound; never silently wrap a coefficient sequence or restart the initial segment at exhaustion.

The source whole-shot decoder returns a saved initial-leg failure candidate if all legs fail. Its returned posterior is consequently not always its final live posterior. Keep a native-compatible result-selection path for conformance tests. The sliding engine uses the common live-candidate fallback in Section 6; document this common bounded-window wrapper separately from the native whole-shot return policy.

### 4.3 Source parity and resumable boundaries

The simulator's current Python wrappers expose whole-shot decoding, not message-state import/export. Repeatedly calling those wrappers is not a warm-start implementation. Implement source-audited resumable kernels in the independent module, or minimally expose pinned source kernels through an isolated extension with explicit state ownership.

Required state includes V2C/C2V, marginal, decoder-specific bias/history, leg/phase and partial-interval counters, deterministic randomness state or keys, and operation counters. The audited PriorTilt and relay sources test convergence after their same-iteration updates. Preserve that completed-sweep export boundary. If another reference backend stops earlier, explicitly normalize its export by completing the pending same-iteration update, without changing its detected stop iteration or selected hard decision, and count the completion work. Do not resume a new C2V sweep from a half-updated state.

Check unchanged-graph `run(a); snapshot; restore; run(b)` against `run(a+b)` for both state and outputs. Use native-compatible random streams or injected identical draw tapes for exact kernel comparison. If the streaming RNG differs from the upstream RNG, describe it as a streaming convention and test transition equivalence under equal draws; do not claim native bitwise stochastic equivalence for different random inputs.

## 5. State-transfer modes and clock controls

Keep `decoder_family`, `transfer_mode`, and `clock_policy` as separate fields. Hyperparameter changes belong in structured configuration, not opaque model names.

### 5.1 Primary comparison

| Mode | Message initialization after shift | Auxiliary inference history | Intervention clock |
|---|---|---|---|
| `cold` | native prior-based initialization | reset | window-local |
| `messages` | retain surviving V2C/C2V | reset | window-local |
| `messages_global_clock` | retain surviving V2C/C2V | reset | persistent |
| `full_state` | retain surviving V2C/C2V | retain surviving variable history | persistent |

Run all four for PriorTilt and relay. For standard min-sum, the last three are mathematically identical because there is no auxiliary memory or phase clock. Run only `cold` and `messages`; verify alias equivalence in tests. Thus there are **ten distinct primary arms**.

The comparisons have explicit purposes: cold versus messages tests message initialization at the same reset schedule rule; messages versus messages_global_clock tests clock persistence; messages_global_clock versus full_state tests auxiliary history transport with the same clock policy and event-key convention. Different early stopping can produce different realized cumulative clocks at the same physical window; report that exposure as part of the resulting dynamics. Do not attribute all changes from cold to full_state to message reuse alone.

A window-local clock restarts the native initial schedule when a new window opens. A persistent clock counts actual completed flooding sweeps along the physical shot, including sweeps in earlier windows. Copying old values is not a new sweep. Ordinary early exit and a graph shift do not reset this clock. Record pulse/leg exposure, since a reset-clock run with a short cap can spend its entire life in the initial schedule.

In the exact active variant, a logically completed dense sweep still advances the clock even when some message outputs were cached. Its actual edge-work counters record the skipped operations separately; caching must not delay or accelerate the intervention schedule.

For `messages_global_clock`, retain/reconstruct control state such as current leg identity and gamma field from the global event clock, but reset inference history: relay's previous-marginal memory to L; PriorTilt's offsets to zero and interval-history initialization as below. Otherwise phase and history effects would remain mixed.

### 5.2 Message mapping and new graph information

Only copy values on surviving global edges. New V2C edges start at the native physical-prior value and new C2V edges start at zero. Remove states for committed variables and retired edges. After mapping, always begin with a C2V sweep before consuming C2V for a V2C update. This refreshes retained checks whose target syndrome, neighbor set, or boundary status changed. It also avoids an uncounted extra boundary sweep.

For window-local `messages`, first reset auxiliary/control state (relay R=L and gamma=gamma0; PriorTilt offset=0 and initial-segment state), then map the surviving messages. Do not call a whole native `initialize_decoder()` after copying: it would overwrite the reused V2C values. Initialize only genuinely new edges after the copy. For global-clock modes, reconstruct the retained control position before processing any pending pulse or leg event.

The copied V2C values are an initial guess for the new graph, not exact messages on that graph. Keep L immutable. Never set `prior = previous_posterior` and then add retained C2V to it.

A shifted window must perform at least one complete sweep before testing a reused hard decision. Apply the same minimum of one sweep to cold windows in the main experiment. This removes a stale-parity zero-iteration shortcut. A separate native conformance test can preserve its upstream zero-syndrome shortcut. Record this shared wrapper convention.

If a genuine relay-leg reset is due at the new-window boundary, it takes precedence over copying V2C values; apply the native reset exactly once, while preserving the selected history-transfer policy for R.

Use one precise event order: finish and export a complete sweep, before any next-iteration intervention; commit and shift if scheduled; map/reset histories for the new graph; execute any pulse or leg reset due before the next sweep exactly once; then perform C2V followed by variable/history updates. This applies when a shift occurs exactly after PriorTilt iteration 60 or 66, and at relay leg boundaries. At a shift, new/reset variables therefore use the specified padded interval history when an immediately pending pulse is evaluated.

### 5.3 Partial history and new variables

Persist full-state histories only for variables that survive the shift. New relay variables initialize R=L and obtain the gamma assigned to their global variable ID in the current leg. New PriorTilt variables start with offset zero.

Use an explicit six-slot per-variable statistics representation for PriorTilt (posterior and outgoing-message extrema), aligned to the common statistics interval, not a freely sliding last-six window. The first interval consists of initial iterations 55–60; later intervals are consecutive six-iteration modified rounds. Suppose k slots of the current interval have elapsed when a variable is admitted or its history is reset. Fill exactly those k elapsed slots with physical L (posterior=min=max=L); leave future slots unfilled. Each actual sweep fills its own interval slot. The next pulse uses exactly six completed slots, then clears the next interval. Do not sum six padding values plus new observations or mix slots across a pulse. Before the initial 55–60 interval there is no active offset-statistics accumulation.

This prior padding preserves the six-sample threshold scale without treating missing observations as zero. Track real versus padded samples separately. Test that a complete interval of six real updates reproduces upstream statistics. No variable-specific phase advancement is introduced. A variable admitted exactly before a pending pulse has six padded slots and zero prior offset until the ordinary eligibility rule is evaluated.

Intermediate sums and extrema include only elapsed slots, not unfilled future positions. Store an interval-position mask or reconstruct the elapsed prefix. Preserve chronological floating-point accumulation order in source-conformance mode.

For a full-state variable, carry its previous offset, history slots, and partial-interval position. Historical information from departing checks remains in this mode. A separate boundary reset below measures the consequence; subtracting the last C2V value does not remove an accumulated marginal history exactly.

### 5.4 Additional diagnostic modes from the proposed comparison

Implement and test these after the primary kernels; run them on a smaller, explicitly labelled paired subset rather than multiplying the whole 200,000-shot campaign.

| Mode | Exact definition | Parent comparison |
|---|---|---|
| `marginal_seed` | Initialize every outgoing V2C of a surviving variable from its saved final R; C2V starts at zero; retain physical L; reset auxiliary history and window-local clock. The seed affects initialization only. | cold and messages |
| `full_state_boundary_reset` | Start from full_state. Reset decoder-specific history/offsets for variables incident on new/removed/changed checks; keep the same global clock and message mapping. Include changes of residual syndrome and neighbor set in the changed-check mask. | full_state |
| `full_state_active` | Start from full_state (messages for standard MS). Skip only update units whose complete numerical transition is provably unchanged; reactivate on graph, neighbor-message, or intervention changes. | identical dense parent |

For standard MS, boundary-history reset is an alias of messages. Do not simulate it twice. Marginal seeding is a deliberately less informative warm-start control; it is not a new channel likelihood.

The active implementation is **reversible skipping**, not irreversible decimation in the overlap region. For each C2V/V2C computation unit, require exact equality of its complete numerical dependency signature before reusing its output. Use exact equality initially, not an arbitrary tolerance or only hard-decision stability. PriorTilt pulses, relay-leg changes, new detector data, and dirty neighbor edges reactivate affected units. Preserve synchronous old/new buffers so scheduling changes do not change the dense algorithm. History sums, interval counters, and phase clocks must still advance exactly as in the dense virtual sweep, even when the numerical message output is cached. A constant message does not imply a constant accumulating interval sum.

Test bitwise endpoint and **semantic inference-state** equality against the dense parent, including messages, marginals, history, virtual clocks, and intervention exposure. Exclude actual-work counters from this equality: they intentionally differ. If semantic equality fails, keep this mode disabled in results until fixed; do not relabel it as a successful implementation.

### 5.5 Randomness

The streaming experiment uses deterministic keys containing physical shot ID, decoder stream, stable global variable ID, and pulse/leg ordinal. Include window index for reset-clock event identities; use the global event ordinal for persistent-clock identities. Do not key by worker ID, local column slot, process RNG consumption order, or observed success.

Within a clock family, share intervention draws across transfer modes when their event identities match. `messages_global_clock` and `full_state` must use the same event-key convention. Recompute a current gamma from its key when needed rather than storing all past/future leg tables. Preserve source draw distributions. Separate kernel arithmetic conformance under replayed draws from Monte Carlo comparisons using these streaming keys.

## 6. Common stop, commit, and fallback policy

Use the following primary policy for every decoder and every transfer mode:

1. Admit the next scheduled detector blocks and map/initialize state causally.
2. Perform flooding sweeps up to the same per-window cap B. After each complete sweep, test **all currently visible checks** for early stopping.
3. On early success, or when the cap is reached, take the last live hard decision.
4. Evaluate the retiring-check residual \(\rho_{\mathcal K_w}\) before any shift.
5. If the retiring prefix is valid, commit it, even if the uncommitted part of the window remained invalid at the cap. Record that distinction.
6. If the retiring prefix is invalid, apply the same bounded fallback: **force-commit that last live candidate, set a sticky invalid-commit flag, and continue to the next window**. No extra search, retry, future lookahead, candidate selection using truth, or decoder-specific rescue.
7. Update residual syndrome and observables exactly once, then shift by fixed F (or complete the terminal flush).

This is an explicit fail-and-advance policy, not a recovery claim. It keeps the workload bounded and exposes the requested commit inconsistency. All shots remain in the denominator. Continue failed shots to the end so work measurements and observable mismatches remain defined without survivor selection.

OSD is permitted only in the reference-conformance harness in Section 7. It is not a main-experiment fallback. If a different common recovery rule is requested later, it must be a separate named campaign with its extra work included.

Define a whole-shot syndrome failure U by any invalid committed prefix, including the terminal one. At stream end it must agree with the direct full-matrix test \(H\hat e\ne s\) when a full correction is retained for audit. Define E by \(O\hat e\ne\ell\), W by E and not U, and F by E or U. Maintain the joint 2-by-2 counts, so U with correct observables is not lost.

## 7. Mandatory validation before the main experiment

### 7.1 Source and kernel checks

Freeze source hashes, package versions, compiler flags, and actual decoder parameters. Compare the module's fixed-graph transition kernels with their source implementations. For stochastic kernels use upstream-compatible randomness or identical replayed draw tapes. Test successful and unresolved cases, not only a zero syndrome.

Required transition cases include PriorTilt's first pulse, a pause inside its six-iteration statistics interval, the 120-to-121 modified-round transition, relay's 80-to-81 and 140-to-141 transitions, and the native unresolved-result selection. In addition, check the shared sliding wrapper's explicit live-candidate fallback. No silent reuse of MERO clipping, sign conventions, or RNG is allowed.

### 7.2 Public sliding-window implementation conformance

Use Gong, Cammerer, and Renes, *Toward Low-latency Iterative Decoding of QLDPC Codes Under Circuit-Level Noise*, arXiv:2403.18901, and its pinned public implementation as the reference. Section III defines the commit/residual procedure; the source provides a practical small-case oracle. The paper does not supply a measured message-reuse improvement to assume in advance.

The **mandatory local reproduction** is public-driver agreement:

| Item | Reference setting |
|---|---|
| Code | BB72, [[72,12,6]] |
| Physical p | 0.004 |
| Repetitions | upstream `num_repeat=6` |
| Memory/view | Z memory, source-compatible selected Z detector sector |
| Window/stride | W=3, F=1 |
| Boundary representation | upstream `method=0` real columns |
| Shortening | disabled |
| Inner oracle | `ldpc.BpOsdDecoder`, minimum-sum, alpha=1, BP cap 200, OSD_CS order 10 |
| Shots | start 256 for debugging, require 1024 common shots for final gate |

The OSD backend is a reference-only dependency. Use the same installed inner oracle and exactly the same syndrome vectors in (a) the lightly wrapped upstream window driver and (b) the new cold driver. This isolates window extraction and commitment from changes in the inner decoder. Preserve upstream column order, probability conversion, and all boundary details for this fixture.

Compare each window's row/column IDs, H/O/prior values, residual input, committed correction, and retiring residual, followed by the complete correction and predicted observables. Require **zero mismatches** on the 1024-shot sample and deterministic boundary fixtures. Matching aggregate LER while individual commits differ does not pass this gate.

Also test W=4,F=1 and a nontrivial-tail W=3,F=2 configuration on a small subset, preserving the source's actual final-window rule. If the source driver has a limitation for a tail geometry, document it, use an independently constructed exact toy oracle for that geometry, and keep the mandatory W3/F1 source comparison unchanged.

The reference converter deliberately adds probabilities for duplicate detector-and-observable signatures, whereas the main preparation uses exact XOR aggregation. The source circuit also omits some noise locations included in other modern profiles. Therefore:

- Freeze source circuit bytes and source H/O/prior arrays for the conformance fixture.
- Do not substitute an unrelated uniform-noise or PriorTilt-paper circuit and call it a reproduction.
- Keep the reference conversion policy separate from the main matrix policy.
- Remove only optional plotting/Cython imports when making a lightweight source wrapper; record every compatibility patch and preserve algorithmic code.

The inspected simulator has `builtin.gong_bb_memory` and a corresponding BB source audit. Use it to cross-check circuit semantics and detector maps, but still execute the new window-driver conformance test. Existing circuit tests are not a substitute for testing the new commit engine.

### 7.3 Numerical sanity check at accessible error rates

After exact conformance, run 4,096 independent BB72 reference shots at p=0.004 using the same two drivers. Save counts and intervals; paired endpoints should again agree exactly. This provides a concrete numerical record for the small-code setting without requiring rare-error sampling. The reference-only shot counts are separate from the main 200,000.

An optional published-notebook anchor is available at BB144, p=0.004, R=12, W3/F1, **method=1**, BP200+OSD-CS10, no shortening. The pinned notebook records 254/10,000 failures in one run and 242/10,000 in another. Its recorded per-round values are approximately 0.00214172 and 0.00203939. No seed is recorded. This is a different boundary representation; do not use these counts as a target for method=0.

If this optional anchor is run, predeclare 10,000 shots and report binomial uncertainty and the source settings. Do not rerun seeds until a count looks close. It is supplemental; exact public-driver conformance on BB72 is the mandatory gate permitted by the user's request.

For source reproduction, report its union failure rate F/N and the source normalization \(1-(1-F/N)^{1/R}\), alongside E/N and U/N. Do not divide by the 12 logical qubits or change R to R-1 silently.

### 7.4 Release gate

The main Monte Carlo campaign is blocked until kernel tests, graph/commit tests, pause/resume tests, and the mandatory public-driver conformance pass. Debug failures autonomously. If an external dependency cannot be obtained, produce a precise blocked-validation record rather than running an unvalidated main campaign or inventing matching data.

## 8. Local experiment plan

### 8.1 Main configuration

Use one interpretable primary point before attempting a large grid:

| Field | Default for this experiment |
|---|---|
| Circuit provider | `builtin.gong_bb_memory`, pinned source-derived noise profile |
| Code | BB144, [[144,12,12]] |
| Physical error probability | 0.003 |
| Physical memory | Z memory, both stabilizer families measured physically |
| Decoder view | `z_only`; retain all 12 logical observables |
| Syndrome-extraction repetitions | upstream `num_repeat=48`, with source-defined initial and terminal boundaries |
| Main window size | W=6 detector-round blocks |
| Main advancement | F=1 detector-round block |
| Main cap | B=256 complete flooding sweeps per window |
| Stop and fallback | Section 6, identical for every arm |
| Independent physical shots | 200,000, paired across the ten primary arms |
| Main sampler seed | 2026120601 |
| Pilot sampler seed | 2026120602, excluded from main inference |
| Reference sampler seed | 2026120603 |
| Streaming intervention seed | 2026120604, with family-specific namespaces |
| Numerical precision | float64 |
| CPU use | at most eight cores total; one native thread per worker |

These values are explicit starting choices for the new window study, not claimed historical MERO benchmark conditions. W6 leaves more observation context than the W3 reference while remaining substantially smaller than R48. The existing PriorTilt/relay parameter profiles in Section 4 remain fixed across all arms and diagnostics. Do not tune a different profile per transfer mode.

Prepare and hash the exact circuit, selected detector metadata, H/O/prior representation, temporal maps, and parameters. Sample the full physical detector/observable model once per source block and project the selected view using `detector_map`. Do not independently sample each decoder or infer true observables from its projected syndrome.

Include the terminal detector block explicitly. R=48 does not imply exactly 48 detector blocks; with the inspected Gong Z-memory convention there is also a terminal closure block. Store actual window starts, ends, commit sets, and terminal commit length in the plan manifest.

Assert concrete plan fixtures: R6 gives T7 detector blocks; W3/F1 yields five windows with commit lengths(1,1,1,1,3), W4/F1 yields four with(1,1,1,4), and W3/F2 yields three with(2,2,3). The primary R48/W6/F1 case has T49 blocks, 44 windows, 43 one-block commits, and one final six-block commit.

### 8.2 Staged execution

1. **Correctness smoke:** deterministic fixtures and up to 256 random physical shots; all requested modes. No performance claims.
2. **Pilot:** 1,024 independent physical shots, all ten primary arms. Record throughput, peak RSS, invalid-commit rates, and projected runtime for the full plan. Use this to choose worker count and microbatch sizes, not model parameters or a winning arm. Keep a resumable main target even if the estimate is long.
3. **Primary paired study:** all ten arms on the same 200,000 physical streams at the primary setting. Two million decoder-stream executions are expected before additional diagnostics. Do not redefine this as only 200,000 aggregate decoder calls.
4. **Diagnostic transfer modes:** marginal_seed, boundary reset, and exact active skipping on the first 10,000 main shot IDs. Compare with the corresponding parent arms restricted to exactly those IDs. Do not pool these estimates with full-sample estimates without labelling N.
5. **Small W/B checks:** use the same first 10,000 main shot IDs, all distinct primary arms, at `(W=3,B=256)`, `(W=12,B=256)`, `(W=6,B=64)`, and `(W=6,B=1024)`. F stays 1 and R stays 48. This is a small sensitivity check, not a Cartesian product of every W and B.

Reuse the source samples for all W/B settings. Comparisons with the primary setting must use the matching subset. At the default sample sizes, the additional settings entail 400,000 decoder-stream executions, and the eight nonduplicate diagnostic modes add 80,000. The maximum intended main-plus-diagnostic total is about 2.48 million decoder-stream executions on 200,000 unique main physical streams, plus the much smaller validation/pilot runs. Generate a precise workload ledger from the resolved configuration.

The implementation must run, checkpoint, and resume this staged plan autonomously. If the local session or an explicit runtime limit ends, keep the same frozen experiment identity and resume ranges. Report actual N and unfinished phases; do not claim that a partial run completed the target. No overnight permission prompt is needed for already authorized local computation, but do not exceed configured hardware limits.

Do not choose a smaller N because an apparent advantage has appeared, or drop slow/nonconvergent shots. Do not promote a diagnostic variant to the primary claim after inspecting its result. A later confirmation campaign can use a fresh seed if the user elects to pursue it.

## 9. Required metrics and statistical analysis

### 9.1 Logical and syndrome outcomes

For complete physical shot j, retain:

- \(E_j=\mathbf1[\hat\ell_j\ne\ell_j]\), a block observable mismatch across the 12 observables;
- \(U_j=\mathbf1[\exists w:\rho_{j,\mathcal K_w}\ne0]\), any invalid commit;
- \(W_j=E_j(1-U_j)\), a syndrome-valid logical failure;
- \(F_j=E_j\lor U_j\), the total failure measure that includes unresolved commitments.

Report E/N and F/N separately, with U/N and W/N. Use E/N as the explicitly named logical-observable block error rate; use F/N as the operational failure rate and the source-reproduction failure convention. An apparent E improvement accompanied by more U must remain visible.

For the simulator-compatible per-round figure, additionally report

\[
p_{E,\mathrm{round}}=1-(1-E/N)^{1/R},\qquad
p_{F,\mathrm{round}}=1-(1-F/N)^{1/R}.
\]

These are declared block-survival normalizations, not an assertion of independent logical-vector transitions. R is the 48 physical extraction repetitions, not the number of windows, detector blocks, or logical qubits. Transform binomial interval endpoints monotonically. Preserve raw block counts and denominators. Report zero-count upper bounds without replacing zero by a pseudocount.

### 9.2 Iterations and commit inconsistency

Let \(I_{jw}\) be completed flooding sweeps in window w of shot j, including the final failed sweep if the cap is reached. Report:

- pooled **per-window** mean and nearest-rank p99, including capped windows;
- per-shot total \(I_j=\sum_w I_{jw}\), its mean and p99;
- per-shot work per physical extraction round \(I_j/R\);
- per-shot maximum window iteration count, useful for identifying tail windows;
- distributions separately for the initial, interior, and terminal windows;
- fraction of full-window early successes and cap hits.

The nearest-rank p99 is the smallest integer i for which the empirical cumulative fraction is at least 0.99. If many values reach B, report the capped p99 and the cap-hit fraction; do not report it as an uncensored convergence-time estimate.

For commitments report both

\[
q_{\mathrm{commit}}=
\frac{\sum_{j,w}\mathbf1[\rho_{j,\mathcal K_w}\ne0]}{\sum_j n_{w,j}},
\qquad
q_{\mathrm{check}}=
\frac{\sum_{j,w}|\rho_{j,\mathcal K_w}|}{\sum_{j,w}|\mathcal K_w|}.
\]

Also report U/N. These are respectively an invalid-commit-event rate, retiring-check bit inconsistency, and a whole-shot inconsistency rate; their denominators differ. Identify terminal commits explicitly when their size differs from F.

### 9.3 Actual edge work

Maintain uint64 counters for actual C2V scalar outputs computed and actual V2C scalar outputs computed. Sum them to obtain

\[
\mathcal W_j=\mathcal W_{C2V,j}+\mathcal W_{V2C,j}.
\]

A full sweep on a window with \(|\mathcal E_w|\) edges contributes \(2|\mathcal E_w|\) outputs under the declared complete-sweep convention. Include structural refresh, export completion, and any retry or fallback computation if introduced in an explicitly different campaign. For active skipping count only outputs actually recomputed, while also retaining virtual dense sweep counts. Do not estimate work solely as `iterations * one constant edge count` when the graph or active set varies.

Report total and mean edge work per physical shot and per extraction round, plus its p99. Keep separate counts for marginal/history updates, parity checks, copied state bytes, and relay resets where practical; these are not edge-message outputs. Report wall time, CPU time, and peak RSS separately. Fewer iterations do not by themselves imply lower measured runtime.

### 9.4 Paired inference

Use identical physical shot IDs across arms. Report paired failure transitions (A-only failure, B-only failure, both, neither) for E, U, and F. Report paired differences with confidence intervals; an exact McNemar calculation is suitable for discordant binary outcomes.

Bootstrap **complete physical streams**, not individual windows, for confidence intervals on mean work and ratios. Windows from one stream are correlated. For per-window quantile uncertainty, resample whole streams and recompute the pooled histogram; alternatively report the exact empirical quantile without an uncertainty claim. The primary metrics and every diagnostic must state sample count and subset identity.

Analyze the requested comparisons directly: whether message reuse saves work; whether carrying history helps beyond clock continuation; whether gains change with W/B; whether commit errors account for any LER change; and whether boundary resets or exact skipping affect the result. Do not introduce new control models or claim a benefit before these measurements.

## 10. API, data products, and bounded resource design

### 10.1 Native engine contract

Expose small, testable units for graph creation, one C2V update, one variable update, one complete sweep, snapshot/restore, window remapping, commitment, and counters. The high-level interface should include single-shot and batch decoding; batch decoding should process shots sequentially inside each worker unless an explicit bounded vectorization is shown to help.

An example logical API, to be adapted to the module's binding conventions:

```python
engine = SlidingDecoder(temporal_model, decoder_config, transfer_config, window_config)
result = engine.decode(detectors, shot_id, diagnostics=False)
batch = engine.decode_batch(detectors_batch, shot_ids, collect_histograms=True)
```

Inputs contain no observable truth. Results include predicted observables, syndrome-consistency flag, invalid-commit counts, total/max-window iterations, C2V/V2C work, and bounded histogram/aggregate diagnostics. Optional final correction or a full state snapshot is test/diagnostic-only. Support checkpoint/resume at a coherent sweep/window boundary. A resumed run must preserve random events, schedule state, counters, and the committed-observable accumulator exactly.

### 10.2 Data products

Write an immutable run manifest with code/dependency hashes, source identity, physical profile, matrix and temporal-map hashes, decoder configuration, RNG convention, worker/thread settings, schemas, seeds, and shot ranges.

Required compact outputs are:

1. `point_summary.csv` or Parquet: arm/configuration identity, N, E/U/W/F, per-round normalizations, intervals, mean/p99 iteration metrics, commit rates, and edge-work metrics.
2. `window_iteration_histograms.parquet`: counts indexed by arm/configuration, initial/interior/terminal class, iteration count, full-window success/cap status, and commit-valid status.
3. `shot_metrics.parquet` in bounded shards: one compact endpoint row per shot/arm/configuration with physical shot ID, E/U/F, total/max-window iterations, invalid-commit and invalid-check counts, C2V/V2C work, and observable mismatch bitmask.
4. `paired_comparisons.csv`: paired counts and differences on identical shot subsets.
5. `phase_exposure.csv`: counts of PriorTilt pulses/modified rounds, relay legs/resets, and real/padded history samples by mode, aggregated online.
6. `resource_summary.json` and a resumable completion ledger for source-block ranges.
7. `VALIDATION_REPORT.md` and `EXPERIMENT_REPORT.md`, with figure files in PDF and PNG.

Do not claim that a source seed alone recreates a random stream without pinned simulator/Stim versions and source-model identity. Preserve the small reference syndrome/observable fixtures and their hashes. Large main raw samples may be regenerated from the immutable manifests and fixed source-block scheme instead of duplicated per arm.

If exact existing MERO CSV compatibility is useful, emit a separate compatibility view. Never put pooled per-window iterations into a column that historically meant whole-shot iterations without a new schema identifier.

### 10.3 Memory, I/O, and execution limits

- Use one immutable sparse graph/model per worker or a read-only shared mapping. Never allocate an array with axes `(all_shots, all_windows, all_iterations, all_edges)`.
- Live decoder state is O(active-window edges plus active-window history). The prepared finite-source topology may be O(global-model edges); disclose this separately. Do not claim the finite-source preparation is constant in R.
- Do not store a dense full H, all dense window matrices, or all relay gamma tables. Use sparse views or bounded reusable boundary/interior templates with stable-ID maps.
- Preserve fixed 256-shot source blocks for randomness, while choosing smaller decode microbatches such as 16–64 based on the pilot. Rebatching must not change physical samples or decoder randomness.
- Start with up to seven single-thread workers and a light coordinator, permitting eight workers if the coordinator is idle and the eight-core limit is respected. Set OpenMP/BLAS/native thread limits to 1 before imports. Avoid nested multiprocessing.
- Bound in-flight work to roughly twice the worker count. Submit block/range IDs and small configuration handles, not pickled native states or repeated large sparse matrices.
- Process multiple arms for a source block using shared sampled input, sequentially reusing working buffers. Instantiate immutable prepared objects once per worker, not per shot.
- Set an explicit configurable RAM budget, initially the smaller of 4 GiB and half the detected available RAM for the whole job. Reduce workers/batch sizes before decoding if the estimate exceeds it. Record actual RSS. Do not silently change W, B, or model parameters to meet the memory budget.
- Aggregate histograms online. Write compact shards after bounded batches, not one file per shot/window. Use atomic shard/manifest replacement, a single summary writer, and idempotent resume keys. Cap shard size and avoid concurrent append to one CSV.
- Keep at most 32 selected diagnostic trajectories, with a fixed bounded number of windows/iterations; selection is by deterministic shot-ID hashing within defined outcome groups. Count discarded candidates rather than growing a reservoir indefinitely.
- Exclude generated sample data, binaries, and large results from Git. Save source, small fixtures, manifests, and compact summaries; produce a separate results archive.

Measure complexity and memory under doubled shot count: peak live memory should remain approximately constant at fixed worker/batch/window settings. Check at two stream lengths that decoder-state memory remains window-bounded, while acknowledging separately any finite-source model growth.

## 11. Required tests

Tests must inspect both numerical units and end-to-end parity. The following are acceptance requirements, not a request to create superficial tests mirroring implementation code.

### 11.1 Hand-computable message update

For \(H=[1\;1]\), syndrome 1, and priors (0.1,0.2), use \(L=(\log9,\log4)\). A plain unscaled min-sum sweep gives C2V \((-\log4,-\log9)\), posterior \((\log(9/4),-\log(9/4))\), and hard correction (0,1). Outgoing V2C remains the physical prior because each variable has only one check. Assert these values and H correction=syndrome.

Also test degree-one checks, zero/tied minimums, signed zero, repeated minimum values, empty supports, and nonuniform priors against the declared kernel semantics. Check exact subtraction/exclusion behavior against a slow independent implementation; an optimized two-minimum check update must match it.

### 11.2 Hand-computable commit fixture

Use four one-check detector blocks and

\[
H=\begin{pmatrix}
1&1&0&0&0\\
0&1&1&0&0\\
0&0&1&1&0\\
0&0&0&1&1
\end{pmatrix},\qquad
O=\begin{pmatrix}0&1&0&0&1\end{pmatrix}.
\]

The owners are (0,0,1,2,3). With a supplied candidate e=(0,1,0,1,0), syndrome s=(1,1,1,1), W3/F1, the first commit is columns 0 and 1. It changes the global residual to(0,0,1,1) and the logical accumulator to 1. The next window is terminal and commits the remaining columns; final syndrome residual is zero and predicted observable is 1. Verify these facts with a mock inner decoder independently of BP.

Force an invalid first prefix in a second test and verify the sticky U flag survives later windows, even if the final observable happens to match. Test the final shorter/multi-round commit and exactly-once column commitment.

### 11.3 State, causality, and deterministic execution

Required additional tests:

1. Incremental residual and observable accumulation equals direct global H/O multiplication for randomly generated bounded-span toy models and arbitrary committed candidates.
2. Every nonempty column is committed exactly once; no retiring check retains an uncommitted neighbor; newly admitted edges map to the correct global IDs after buffer wraparound.
3. Mutating detector values strictly beyond the current observation frontier leaves all current decisions and state identical. A decoder never accesses truth observables.
4. Physical L arrays remain bitwise unchanged across every window and bias/leg event.
5. Pause/resume inside a PriorTilt round and immediately around a relay leg produces the same future state and result as uninterrupted execution. Include simultaneous graph shifts immediately after PriorTilt iterations 60 and 66 and verify map-before-pending-pulse order.
6. An identical graph with F=0 in a **test-only remap operation** retains state exactly; F=0 is not a supported simulation stride.
7. New/right-frontier edges and changed residual checks are refreshed before V2C consumption. A stale C2V cache cannot change the first shifted sweep.
8. Message-only and full-state modes are identical for standard MS; boundary-history-reset is also an alias there.
9. Explicit leg resets still occur in reuse modes; global-clock mode does not restart the 80-iteration segment on every shift.
10. New/reset PriorTilt nodes use the specified prior padding, and six real observations reproduce unpadded statistics. Phase boundaries and cap cuts do not drop partial histories.
11. Decoder results and source samples are invariant under worker count 1 versus 8, microbatch changes, execution order, and interruption/resume. Replay/key mapping is tested independently of native RNG parity.
12. Actual output-update counters match a deliberately slow instrumented oracle on small graphs, including final state completion, empty active sets, and boundary refresh.
13. Dense and active variants produce identical semantic states, commit decisions, and intervention timing under identical draws; their actual-work counters may differ. Active code must not silently become layered/asynchronous BP or freeze interval-statistic accumulation.
14. All three families take the identical force-commit path at the cap; no family silently invokes OSD, native best-of-leg selection, or future data.
15. A full-window case covering the whole stream agrees with a standalone fixed-graph engine using the same wrapper conventions and random input.
16. Public BB72 driver conformance and finite-source terminal-boundary tests in Section 7 pass.
17. Scoring includes a synthetic observable-only fault and distinguishes observable-correct U failures from valid logical failures.
18. Restarted output shards neither duplicate nor omit shot/arm rows, and aggregate counts can be rebuilt solely from compact endpoints.

For a source library whose public API hides intermediate arrays, use a small, separately tracked instrumentation patch or source-generated draw/state fixtures. Record the patch hash. Do not call a mismatch a harmless floating-point difference if it changes a hard decision, iteration count, or commit; investigate the numerical operation order.

## 12. Development phases and agent responsibilities

The parent Codex agent owns design decisions, the run manifest, the integration branch, and acceptance of each phase. Delegate genuinely independent work: source/API inspection, native kernel implementation, graph/commit implementation, and test/analysis audit. Assign nonoverlapping files or worktrees; one agent integrates shared interfaces. Keep a readable `STATUS.md` with completed gates, current revisions, commands, results, deviations, and the next executable step.

### Phase 0 — Inspect and freeze

Read repository instructions/status, inspect public APIs, resolve source pins, verify decoder parameters, and create the isolated module scaffold and scoped instructions. Produce the temporal/model and state/clock contracts before coding the optimized loop. Record the branch and a clean baseline test result.

Acceptance: actual source identities, isolation boundary, parameter profile, reference fixture plan, and resource budget are concrete and reviewable. Routine implementation choices are authorized; do not stop to ask the user to approve this plan.

### Phase 1 — Reference graph and window engine

Implement immutable temporal metadata, window views, commitment, pending residual parity, logical accumulation, terminal handling, and common fallback with a mock inner decoder and a slow Python oracle. Implement the lightweight upstream reference harness.

Acceptance: toy invariants, causality, public BB72 driver agreement, and the small numerical sanity record pass. If kernels are not yet available, the reference-only oracle is sufficient for this phase; it does not authorize skipping native-kernel tests before main runs.

### Phase 2 — Source-faithful resumable kernels

Implement standard min-sum, PriorTilt, and relay kernels as isolated, debuggable units. Add snapshot/restore, control counters, injected randomness, and source-conformance fixtures. Preserve genuine PriorTilt and relay transition semantics.

Acceptance: arithmetic tests, fixed-graph source parity, unresolved-selection tests, coherent state export, pause/resume, and operation counters pass. Explicitly document any native-wrapper versus streaming-wrapper difference.

### Phase 3 — State transport and diagnostics

Implement cold, messages, messages_global_clock, and full_state; add marginal seeding, boundary-history reset, and exact reversible active skipping. Verify identity mappings and clock/RNG controls. Do not implement adaptive stride or irreversible overlap decimation.

Acceptance: no-prior-replacement, stable-ID, new-node-history, graph-shift, mode-alias, and dense/active equivalence tests pass. A failing optional diagnostic cannot be silently included as a valid result; fix it or mark it blocked while completing validated primary work.

### Phase 4 — Efficient runner and pilot

Implement simulator imports, deterministic source blocks, bounded native batches, online histograms, compact endpoints, resume, and analysis. Run source validation and kernel tests as a combined gate, then the smoke and independent pilot. Optimize only against a preserved correctness oracle.

Acceptance: identical results across batching/workers/resume, bounded RSS/I/O, no nested threads, measured work ledger, and frozen primary configuration. Show projected runtime before starting the long job, but continue autonomously within configured limits.

### Phase 5 — Main study and analysis

Execute the fixed paired plan, keep progress checkpoints, and produce the requested metrics and paired comparisons. Run diagnostic subsets and W/B checks without parameter tuning. Use the same fallback and explicit sample subsets throughout.

Acceptance: completed target or accurately documented partial ranges, independent count recomputation, work-counter consistency, interval/quantile verification, and figures generated from saved compact data. The report must state results whether reuse helps, harms, or changes the tradeoff.

### Phase 6 — Independent audit and handoff

Assign an agent that did not own the window loop to review causal access, commit coverage, syndrome/observable scoring, clock confounds, selected-candidate semantics, native-source fidelity, counters, and memory limits. Resolve correctness findings before finalizing. Run the production MERO regression smoke to verify isolation.

Acceptance: updated docs/status, a concise final report, runnable commands, compact reproduction archive, and no unreported failed gates. Do not describe synthetic/pilot numbers as a completed 200,000-shot study.

Commit completed phases on an isolated research branch. Follow the existing session's authorization for pushing that branch when the configured remote is available. Do not merge into main, rewrite history, change unrelated user files, or upload large simulation outputs. If remote access is absent, retain local commits and continue; a push failure is not a reason to discard validated local work.

## 13. Final deliverables from the Codex implementation

Provide the implemented isolated module, tests, pinned manifests, and reproducible commands for validation, pilot, main run, resume, analysis, and archive creation. `python -m mero_bp_sliding_ablation.cli --help` should expose the workflow without requiring edits to production MERO configuration.

The experiment report must include:

- Exact code/noise/view/window/commit/clock/seed/parameter definitions and deviations from this specification.
- The BB72 source-conformance evidence, actual reference numerical counts, and kernel-test results.
- LER and total-failure tables with N and intervals, all requested iteration and commit statistics, total edge work, and paired effect estimates.
- Work-versus-error plots, iteration survival/distribution plots, commit inconsistency by stream position, and W/B sensitivity on matched subsets.
- The distinction between message reuse, clock continuation, and auxiliary-history reuse, supported by their direct comparisons.
- Resource measurements, completed shot ranges, and an honest statement of any unfinished diagnostic or run.

Use the repository's plotting style or `rsmf` when available; export readable PDF and PNG figures with labelled denominators and units. A single-p primary experiment does not produce a physical-error-rate curve; use work/error comparisons rather than inventing additional p points.

Create a final ZIP containing reproduction code/configuration, source manifests and notices, the small reference fixtures, compact result tables/endpoints sufficient to recompute the report, the Markdown report, and figures. Exclude environments, build trees, giant trajectories, redundant raw source samples, and binaries that are reproducible from source. Include a checksum manifest. Keep all complete deliverables in the independent experiment directory and record their locations in `STATUS.md`.

## 14. Primary references and implementation evidence

These references identify source algorithms and APIs. The proposed transfer modes, common bounded fallback, and new simulation settings are experimental definitions in this specification, not claims of results from these sources.

1. A. Gong, S. Cammerer, and J. M. Renes, *Toward Low-latency Iterative Decoding of QLDPC Codes Under Circuit-Level Noise* (2024), [arXiv:2403.18901](https://arxiv.org/abs/2403.18901), especially Section III and the conclusion.
2. [Pinned reference `osd.py`](https://github.com/gongaa/SlidingWindowDecoder/blob/05d6b1f478f2b044effdc7477278647dfb99db07/osd.py), [reference FAQ](https://github.com/gongaa/SlidingWindowDecoder/blob/05d6b1f478f2b044effdc7477278647dfb99db07/FAQ.md), and [source circuit/converter](https://github.com/gongaa/SlidingWindowDecoder/blob/05d6b1f478f2b044effdc7477278647dfb99db07/src/build_circuit.py).
3. [Pinned Sliding Window OSD notebook](https://github.com/gongaa/SlidingWindowDecoder/blob/05d6b1f478f2b044effdc7477278647dfb99db07/Sliding%20Window%20OSD.ipynb), optional recorded numerical anchor. It is not the source of new experiment results.
4. [Simulator BB source audit](https://github.com/AKTKN/qec-decoder-sim/blob/2cd4c672c0aef7a5bfde666969e120e1e7254891/docs/development/code_family_extension/BB_UPSTREAM_AUDIT.md), [Gong provider](https://github.com/AKTKN/qec-decoder-sim/blob/2cd4c672c0aef7a5bfde666969e120e1e7254891/src/qec_decoder_sim/benchmark/providers/gong_bb.py), [preparation](https://github.com/AKTKN/qec-decoder-sim/blob/2cd4c672c0aef7a5bfde666969e120e1e7254891/src/qec_decoder_sim/benchmark/prepare.py), and [sampling](https://github.com/AKTKN/qec-decoder-sim/blob/2cd4c672c0aef7a5bfde666969e120e1e7254891/src/qec_decoder_sim/benchmark/sampling.py).
5. M. Ye and N. Delfosse, *PriorTilt: Decoding quantum LDPC codes with sparse perturbations of belief propagation priors* (2026), [arXiv:2611.13373](https://arxiv.org/abs/2611.13373); [pinned PriorTilt kernel](https://github.com/ionq-publications/PriorTiltDecoder/blob/8eefd37d694b5942fe60ec6d5c82ce97f3d2a450/decoder/src/lib.rs).
6. T. Müller et al., *Improved Belief Propagation Is Sufficient for Real-Time Decoding of Quantum Memory* (2025), [arXiv:2506.01779](https://arxiv.org/abs/2506.01779); [audited relay implementation](https://github.com/trmue/relay/blob/5eb5b8fc61b2169066962ef90e4a6826024b5565/crates/relay_bp/src/bp/relay.rs) and [min-sum implementation](https://github.com/trmue/relay/blob/5eb5b8fc61b2169066962ef90e4a6826024b5565/crates/relay_bp/src/bp/min_sum.rs).
7. [Existing MERO BB144 p=0.003 parameter profile](https://github.com/AKTKN/mero-bp/blob/4db2a4a7540e10fa3e43e320e82162969d2b49ee/benchmarks/platform/priortilt_paper/configs/bb144/p0p003.v4.yaml), used only to freeze the PriorTilt/relay coefficients, not to assert identical physical circuits.
8. [Simulator external decoder registry](https://github.com/AKTKN/qec-decoder-sim/blob/2cd4c672c0aef7a5bfde666969e120e1e7254891/src/qec_decoder_sim/decoders/registry.py), if an optional external factory is implemented.
