# Logical hardware cost model

For a graph with E edges, V variables and maximum variable degree d,
the conceptual payload in each direction is E(N+1) bits. Priors need
VN bits, while effective priors and stored marginals each need V(N+1)
bits. A signed width of 1 + ceil(log2((d+1) Qmax + 1)) covers Sigma.
Using the same bound for exact extrinsic sums is conservative because
the subtraction removes one term already included in Sigma.

The signed sum before effective-prior clipping can be bounded by
Qmax + 2 floor(beta_max * Qmax / M) for the reduced product. The exact
control must account for rounding. An individual shifted partial
product magnitude is at most floor(beta_max * 2^(N-1) / M). Their sum
is at most the full unsigned product after division. Add a sign bit
where the signed intermediate is retained. Direct coefficient storage
uses ceil(log2(beta_max+1)) bits and a G-mode selector uses
ceil(log2(G)) bits for categorical arms. Both the coefficient and the
denominator of the initial leg are reported separately where applicable.

Each check compares N-bit magnitudes and combines signs with XOR.
Each degree-d variable adds d incoming C2Vs, adds the saturated
effective prior, and performs one extrinsic subtraction and comparison
against the range per edge. The reduced-memory path generates up to
N partial products per operand, requiring shifts and additions. The
coefficient selector may be implemented with a multiplexer. A uniform
dyadic alphabet requires log2(G) index bits. The rounded-continuous
control has a distinct probability-weighted selector.

The C++ storage and graph layout serve software performance. The
payload formula counts logical per-edge values. IBM Figure 3(a) carries
shared minima and an exclusion selector as part of the CNU interface.
The actual implementation is an RTL design question. The generated
`hardware_formats.csv` reports conceptual widths and payloads; the
CPU timing report measures software only.
