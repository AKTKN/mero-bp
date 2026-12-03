# Offset statistics, schedule and keyed RNG

## Files and ownership

`prior_offset.hpp` and `prior_offset.cpp` implement the offset schedule and own the node summaries. `rng.hpp` implements the stateless uint64 keyed uniform. The sparse prior perturbation rule follows Min Ye and Nicolas Delfosse, *PriorTilt: Decoding quantum LDPC codes with sparse perturbations of belief propagation priors*, arXiv:2611.13373 (2026). [PriorTilt](https://arxiv.org/abs/2611.13373)

## Interface

`PriorOffset(variables, parameters, max_bytes)` owns one copy of the enabled schedule. `reset()` restores zero offsets and fresh history. The decoder supplies the immutable prior vector and keyed shot identity to `begin_iteration(iteration, prior, shot_key)`. It reads the held scalar through `value(variable)` and calls `record(variable, marginal, positive, negative)` once that variable's clipped R and V2C values are complete. The two extrema include zero and the marginal, so isolated variables follow the same interface.

`offset_pulse_index()` returns the absolute one-based pulse index or zero off-pulse. `offset_phase()` selects the schedule entry by absolute iteration. `offset_eligible()` and `offset_choice()` apply the strict comparisons. In `rng.hpp`, `make_shot_key(seed, shot_id)` and `make_node_key(shot_key, variable)` apply the fixed uint64 mixers, and `keyed_uniform(node_key, pulse_index)` converts the upper 53 bits to binary64.

## Invariants

Default pulse 61 consumes completed passes 55–60. New blocks start at each pulse, whose replacement offsets are held through the following five passes. Phases start at 781 and 6061. Equal window and period use chronological block accumulators. Unequal window and period use rolling histories and sum oldest to newest at each pulse before overwriting the oldest slot.

## Verification and resources

`PriorOffset::planned_bytes()` checks the element counts and `memory_breakdown()` reports actual capacities for the offset vector, each of the three summaries and the phase table. The default retains four N-element double vectors plus the phases. Unequal window and period retain N doubles for held offsets and three `W_b*N`-element double rings. Disabled offsets use zero buffer bytes. These counts are independent of the iteration cap.

## Implementation record

The Phase 2 gate covers known-answer RNG vectors, window and phase boundaries, strict comparisons, replacement and clearing, and comparison with a full edge-history oracle. See the phase record for executed checks.
