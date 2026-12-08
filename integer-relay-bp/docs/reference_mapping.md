# Mapping to the Relay-BP FPGA paper

Primary reference: Maurer et al., [Real-time decoding of the gross code
memory with FPGAs](https://arxiv.org/html/2510.21600v1), Figure 3, sections
3 and 4.2, and Appendices A and C. The code referenced by the paper for
general Relay-BP is [trmue/relay at 5eb5b8f](https://github.com/trmue/relay/tree/5eb5b8fc61b2169066962ef90e4a6826024b5565).
In that revision, `crates/relay_bp/src/bp/min_sum.rs` uses one-based
normalization and a nonpositive hard-decision threshold. The relay
loop in `relay.rs` implements the prior-message reset and marginal
inheritance. Its Rust fixed-point path uses a generic fixed-point
multiply, while this project emulates Appendix C's truncated products.
The public package provides mathematical and software Relay controls. The
paper describes a custom integer gateware validation emulator in §7.
Its hardware vectors and RTL were unavailable for this implementation,
so results use the IBM-style reference defined here.

| Source | Operation and simulation convention |
|---|---|
| §3 and Appendix A | Flooding min-sum for one first solution. The initial leg starts with prior messages and stored prior marginals. At subsequent legs the same priors initialize outgoing messages, previous stored marginals carry forward, and memory coefficients are sampled again. |
| Figure 3(a) and §4.1 | A single CNU scan calculates two minima counting multiplicity, and computes syndrome XOR input signs. Software materializes the exclusive signed message on each edge. The schematic shares the minima and selects later at the VNU. |
| §4.1 check scaling | One-based, per-leg normalization is `m - (m >> t)` in integer; float uses `m*(1-2^-t)`. This is a defined shift convention. The paper gives the real factor, while integer rounding and exact controller indexing are not specified. |
| Figure 3(b,c) | The initialization mux is modeled as loading the priors into per-shot state. The first effective prior thus reduces to the original prior. At a leg boundary initialization resets outgoing edge messages while retaining the stored marginal for the effective-prior path. The implementation follows the Appendix A dependency order for the first update of each leg. Exact controller signal timing is unspecified. |
| Figure 3(c) and Appendix C | Evaluate the two beta products separately, add the stored marginal, and saturate the effective prior. Sum incoming messages into an independent full-width marginal. Use it for hard decisions and extrinsic messages; store a saturated copy for the next iteration. |
| §4.2 | Prior uses unsigned magnitude. Edges have a sign bit and symmetric magnitude range with canonical zero. Prior scaling uses nearest with ties up for nonnegative inputs. Stored marginal uses a symmetric numerical range representable by an N+1-bit two's-complement register. Public material leaves individual register saturation bounds open. |
| Appendix C | Truncate each unsigned magnitude partial product before adding; restore operand sign. Table 2 gives `P(15,7,8)=11`. The exact-product comparison uses nearest with ties away from zero and gives 13. |
| §4.2 and project convention | Sample the eight beta modes uniformly. The paper establishes the coefficient range. The rounded-continuous arm instead rounds a uniform gamma draw in [-0.24,0.66). |
| Existing software conventions | Hard decisions use the established MERO `Sigma <= 0` convention. Degree-zero checks emit no messages and still enter the syndrome comparison. Degree-one checks emit signed forcing. The historical Rust control performs a normal iteration on zero syndrome, so no configuration uses a shortcut in this campaign. |

The historical baseline uses the installed `relay-bp` Rust extension with
constant alpha 1, fixed decoder seed 0 and the same first-solution budget.
FP-IBM and FP-G8 are local double-precision references with per-leg IBM
normalization and keep the real-valued priors and marginals. FP-IBM uses
continuous memory and FP-G8 uses the uniform discrete memory alphabet.
The native ISO C++ implementation performs all message passing.

The author circuit in the established PriorTilt-paper catalog defines
the benchmark. Timing and error estimates use its 12-round X-memory
circuit including the author final MX readout and all 12 observables.
The paper has experiments with differing terminal noise, detector
selection, sliding windows, and relay budgets. Those protocol differences
matter when comparing results. The native graph accepts any compatible
binary Tanner matrix, including input from Z-memory.
