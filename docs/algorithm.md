# MERO-BP algorithm specification

Status: normative mathematical specification for the selected default decoder. Numerical evaluation order is specified separately in `numerics.md`. Parameter defaults are in `../configs/mero_default.json`. This document describes the decoder and its interface; historical experiments and failure-mechanism arguments are outside the package scope.

## 1. Inputs and notation

Let H be a binary check matrix of shape (M,N), O a binary observable-flip matrix of shape (K,N), and s a binary syndrome of shape (M,). Variable i labels a fault mechanism; it need not label one physical qubit. For independent mechanism probabilities p_i in (0,1/2), define the immutable positive prior log odds

\[
L_i=\log\frac{1-p_i}{p_i}.
\]

The public constructor accepts probabilities by default and positive finite LLRs when `prior_format="llr"` is explicit. Reject values outside this documented core domain rather than silently clipping or interpreting their units. The native simulator adapter must check the actual supplied probability range. A future deterministic/affine-prior preprocessing extension requires a separate explicit specification; it is not a hidden part of this implementation.

Let E=nnz(H). V2C messages v, C2V messages m, and accumulated C2V histories h have E entries. R, Q, P, b, gamma, mu and A have N entries. The neighborhood of variable i is ∂i; that of check a is ∂a. Define clip_C(x)=min(C,max(-C,x)), with default C=128. The check syndrome s is the measured target; the decoder checks Hx=s over GF(2).

## 2. Initialization and iteration count

Each shot starts independently with R_i^(0)=L_i, v_(i→a)^(0)=L_i, m^(0)=h^(0)=b^(0)=0 and hard candidate x=0. All marginal-history slots are initialized to L_i. No previous shot's state survives. If s=0, return the zero candidate with `iterations=0`, `converged=True`, observables zero and, if requested, marginal L.

Iteration t is one complete flooding C2V sweep followed by variable/memory updates and the parity check. Count completed iterations. The default maximum is 18,060. On cap exhaustion, return the last candidate and `converged=False`; its observable prediction is still O times that candidate. An internal error or invalid input raises an exception and is not represented as nonconvergence.

## 3. C2V update

For every edge, compute from the entire previous V2C state:

\[
m_{a\to i}^{(t)}
=(-1)^{s_a}
\prod_{j\in\partial a\setminus\{i\}}\operatorname{sgn}(v_{j\to a}^{(t-1)})
\min_{j\in\partial a\setminus\{i\}}|v_{j\to a}^{(t-1)}|.
\]

The implementation uses sign bits, including signed zero, and a two-minimum kernel with correct repeated-minimum handling. A degree-one check emits a saturated constraint of magnitude C and sign (-1)^s_a. A degree-zero check emits no messages; its parity is always zero. If its requested syndrome is one, it remains unsatisfied through the cap. Do not add a shortcut with a different iteration count without an explicit interface decision.

\[
Q_i^{(t)}=\sum_{a\in\partial i}m_{a\to i}^{(t)}.
\]

## 4. Marginal-history strength

The two history windows W_mu and W_A default to eight. Values before iteration 1 are initialized to L_i. At iteration t, use completed marginals only:

\[
\mu_i^{(t-1)}=\frac{1}{W_\mu}\sum_{k=1}^{W_\mu}R_i^{(t-k)},
\qquad
A_i^{(t-1)}=\frac{1}{W_A}\sum_{k=1}^{W_A}|R_i^{(t-k)}|.
\]

\[
V_i^{(t-1)}=\max\{0,A_i^{(t-1)}-|\mu_i^{(t-1)}|\},
\qquad
\gamma_i^{(t)}=
\begin{cases}
0,&t\le t_w,\\
\dfrac{aL_i+cV_i^{(t-1)}}{L_i+A_i^{(t-1)}},&t>t_w.
\end{cases}
\]

Defaults are t_w=2, a=0.2 and c=0.8. With positive L the denominator is positive. There is no extra gamma clipping operation. Mu and A are derived statistics; their window lengths and the coefficients are configurable. Changes of these parameters do not switch to a different controller.

## 5. Marginal and V2C update

Define the displacement and common V2C memory term

\[
D_i^{(t-1)}=R_i^{(t-1)}-L_i,
\qquad P_i^{(t)}=\gamma_i^{(t)}D_i^{(t-1)}.
\]

Using the offset b already selected for iteration t, update

\[
R_i^{(t)}=\operatorname{clip}_C\left(L_i+b_i^{(t)}+Q_i^{(t)}\right),
\]

\[
v_{i\to a}^{(t)}=\operatorname{clip}_C\left(
L_i+P_i^{(t)}+b_i^{(t)}
+\sum_{c\in\partial i\setminus\{a\}}m_{c\to i}^{(t)}
-\lambda\gamma_i^{(t)}h_{a\to i}^{(t-1)}
\right),
\]

\[
h_{a\to i}^{(t)}=m_{a\to i}^{(t)}+\gamma_i^{(t)}h_{a\to i}^{(t-1)}.
\]

The default lambda is 0.5. All V2C updates use old h; update h only after its old value has been consumed. P enters V2C and is absent from current R. h is the accumulated C2V history. Do not substitute a V2C moving average or a sum of h for P. R and v are clipped independently; P and h are not clipped.

Gamma is zero during warmup, but R history and h still advance. At activation, there is no message reset. The default gamma is node-specific and common to that node's incident edges; destination-history subtraction is edge-specific.

## 6. PriorTilt-style offsets

This offset construction is attributed to Min Ye and Nicolas Delfosse, *PriorTilt: Decoding quantum LDPC codes with sparse perturbations of belief propagation priors*, arXiv:2611.13373 (2026), https://arxiv.org/abs/2611.13373. See `references.bib`. MERO-BP retains the selected offset schedule while using the message-memory updates above.

Default offsets are zero through t=60. At pulse iterations t=t_b+qJ with t_b=61, J=6 and q=0,1,..., use the W_b=6 immediately preceding completed iterations:

\[
S_i(t)=\sum_{u=1}^{W_b}R_i^{(t-u)},
\]

\[
E_i^+(t)=\max\left(0,\{R_i^{(t-u)}\}_{u=1}^{W_b},\{v_{i\to a}^{(t-u)}\}_{a\in\partial i,u=1}^{W_b}\right),
\]

\[
E_i^-(t)=\max\left(0,\{-R_i^{(t-u)}\}_{u=1}^{W_b},\{-v_{i\to a}^{(t-u)}\}_{a\in\partial i,u=1}^{W_b}\right).
\]

The mathematical sum is over that set; the numerical rule accumulates oldest-to-newest for the default six-step block. Define eligibility by the strict comparison S_i(t)<theta L_i. For a keyed uniform u_(i,q) in [0,1), replace the offset with

\[
b_i^{(t)}=
\begin{cases}
0,&S_i(t)\ge\theta L_i,\\
c_+E_i^-(t),&S_i(t)<\theta L_i\ \land\ u_{i,q}<\pi,\\
-c_-E_i^+(t),&S_i(t)<\theta L_i\ \land\ u_{i,q}\ge\pi.
\end{cases}
\]

Hold this value between pulses. Each pulse replaces the old offset; it is not an increment. L remains immutable. Phase selection uses the absolute iteration at the pulse:

| Pulse iteration range | theta | pi | c_plus | c_minus |
|---|---:|---:|---:|---:|
| 61–780 | 1.4 | 0.196 | 0.5 | 0.392 |
| 781–6060 | 1.4 | 0.118 | 0.5 | 0.56 |
| 6061 onward | 2.1755 | 0.1396 | 0.2 | 1.75 |

The last phase persists if a caller increases the iteration budget. The window, first pulse, period, phase endpoints and each coefficient are configurable. Validate that the first pulse has the requested number of actual preceding iterations, and that phase changes align with pulse boundaries. For nondefault window/period combinations, compute the specified rolling window; do not approximate it by the default nonoverlapping blocks.

Per iteration, retaining the marginal and the per-variable positive/negative extrema across R and outgoing v is sufficient to evaluate these maxima. Full edge-message trajectories are unnecessary.

## 7. Randomness and shot identity

The historical keyed uniform uses seed 2026120101, the physical shot ID, original variable index, and absolute pulse number 1+q. Its exact 64-bit operations are in `numerics.md` and golden vectors. It does not consume a mutable global RNG stream. Calls may skip generating a variate for an ineligible node without changing other nodes' values.

The standalone API accepts explicit uint64 `shot_id`/`shot_ids`. If omitted, use the stable syndrome-content identity specified in `python_api.md`. This defines deterministic behavior for the native batch adapter, whose protocol supplies syndromes without physical IDs. Explicit IDs reproduce the historical per-shot stream; identical syndrome-derived IDs intentionally repeat the same choices. Record the policy in experiment metadata.

## 8. Hard decisions, results and stopping

\[
x_i^{(t)}=\mathbf1[R_i^{(t)}\le0],\qquad
r^{(t)}=Hx^{(t)}\oplus s,\qquad
\widehat o^{(t)}=Ox^{(t)}.
\]

Parity and observable products are over GF(2). Check convergence after each completed iteration and return immediately when r=0. Convergence reports syndrome consistency; the simulation compares estimated observables to sampled observables externally.

Return estimated observables, the prior-log-odds correction weight

\[
w=\sum_{i=0}^{N-1}L_i x_i,
\]

the iteration count, and the convergence flag. The weight uses original L, not offsets or current marginals, and is defined for the last candidate even when unconverged. Return final R only when `get_detail=True`. There is no postprocessing, restart ensemble, best-so-far substitution, or observable-truth-dependent stopping.

## 9. Complete order of one iteration

1. If t is an offset pulse, choose/replace b using summaries of iterations strictly before t.
2. Compute every C2V m^(t) from v^(t−1) and s.
3. For each variable, obtain gamma from its previous marginal history; form P from old R; accumulate Q; compute current R and all outgoing v using old h.
4. Update that variable's h, completed-iteration offset summaries, hard decision/parity toggles and marginal-history ring. Keep arithmetic order from `numerics.md`.
5. Finalize residual weight, increment completed-iteration count, and test first-valid termination.

Per-variable processing in steps 3–4 is permitted because all m^(t) are already fixed and each node's history is local. A layered C2V/V2C interleaving changes the algorithm and is excluded.
