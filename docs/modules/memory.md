# Marginal history and strength

`MarginalHistory(variables, MemoryParameters)` owns a slot-major mean ring, running mean sum and running absolute sum. Equal windows share the ring's marginal values. Unequal windows use a second ring with its own chronology. Buffers use binary64 and contain `N*W_mu + 2*N` doubles for equal windows or `N*(W_mu+W_A) + 2*N` doubles for unequal windows.

`reset(prior)` fills each slot with its original LLR and initializes each sum with window length times L. `statistics(variable)` gives the completed mean and absolute mean using precomputed reciprocals. `record(iteration, variable, marginal)` replaces slot `(iteration-1) % W` and updates each sum, recomputing in ascending physical slot order at the configured interval. `memory_strength` applies the warmup and selected formula using the old statistics.

The tests check exact arithmetic with distinct windows and many wraparounds, periodic physical re-summing, synchronization with (old R), a constant history and an alternating history. [Evidence](../phase_results/phase_02.md)

The engine stages ring slot bases and the recomputation flag once per pass before visiting nodes. Every node uses that same clock for its history update while preserving the original binary64 update and physical-slot summation order.
