# Integer arithmetic

For magnitude width N, Qmax = 2^N − 1. Scale original positive prior
log-odds by S, round nearest (ties upward), and clip to [0, Qmax].
When the prior fault probability is zero the prior reaches Qmax.
The check update uses XOR of the syndrome and input signs with the
destined edge's sign removed. A tied minimum remains the minimum when
one of its instances is excluded. Canonical zero always has a positive
sign. Degree-one checks use signed forcing Qmax; degree-zero checks
have no edge outputs.

In each leg iteration t starts at 1. Normalize the exclusive minimum
m using m − floor(m / 2^t), with the shift guarded. Compute
`P(x) = sign(x) * sum(floor(beta_int * 2^b / M) for each set bit b of |x|)`.
The exact comparison rounds the magnitude of the full product once and
restores sign. When beta_int = M, the product is the identity.

For a variable with original prior L and previous stored marginal R,
the update is

```text
Lambda_raw = P(L) + R - P(R)
Lambda     = clip(Lambda_raw, -Qmax, Qmax)
Sigma      = Lambda + sum(C2V)
correction = (Sigma <= 0)
V2C[e]     = clip(Sigma - C2V[e], -Qmax, Qmax)
R_next     = clip(Sigma, -Qmax, Qmax)
```

The original prior and initial outgoing messages start at L. Initial
beta=7, M=8 is common to every integer arm. Legs use 80, then up to
300×60 iterations. Subsequent V2C resets leave the stored marginal
unchanged. Each subsequent gamma is keyed by campaign memory seed,
global shot ID, leg index, and variable index. The discrete alphabet
uses multiply-high mapping of a common unsigned uniform variate.
Rounded-continuous sampling uses exact integer endpoint arithmetic in
the integer kernel. Physical samples carry a separate fixed-block
Stim seed; diagnostic selection uses another independent seed.

The independent Python scalar oracle uses explicit graph exclusion
loops, integer division, and sign arithmetic. The production kernel
can fast-forward a verified repetition inside a leg once the integer
normalization is constant. It compares complete V2C and marginal state
under the leg's fixed coefficient field; only fully observed,
unconverged cycles can be skipped. It preserves the original first-stop
iteration accounting and inherited state. The timing output tracks both
algorithmic iterations and executed sweeps.
