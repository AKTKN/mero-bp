#include "mero/prior_offset.hpp"

#include "mero/capacity.hpp"
#include "mero/rng.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace mero {
namespace {

std::size_t history_elements(std::size_t variables, const OffsetParameters& parameters) {
    return parameters.window == parameters.period ? variables : checked_product(variables, parameters.window);
}

}  // namespace

std::uint64_t offset_pulse_index(std::uint64_t iteration, const OffsetParameters& parameters) noexcept {
    if (!parameters.enabled || iteration < parameters.first_iteration) {
        return 0;
    }
    const auto elapsed = iteration - parameters.first_iteration;
    return elapsed % parameters.period == 0 ? 1 + elapsed / parameters.period : 0;
}

const OffsetPhase& offset_phase(std::uint64_t iteration, const OffsetParameters& parameters) noexcept {
    for (const auto& phase : parameters.phases) {
        if (!phase.through_iteration || iteration <= *phase.through_iteration) {
            return phase;
        }
    }
    return parameters.phases.back();
}

bool offset_eligible(double prior, double sum, const OffsetPhase& phase) {
    const double cutoff = phase.threshold * prior;
    if (!std::isfinite(sum) || !std::isfinite(cutoff)) {
        throw std::overflow_error("nonfinite MERO-BP offset eligibility statistic");
    }
    return sum < cutoff;
}

double offset_choice(double positive, double negative, double uniform, const OffsetPhase& phase) {
    const double value = uniform < phase.positive_probability ? phase.positive_scale * negative
                                                               : -phase.negative_scale * positive;
    if (!std::isfinite(value)) {
        throw std::overflow_error("nonfinite MERO-BP prior offset");
    }
    return value;
}

std::size_t OffsetMemory::total() const noexcept {
    return values + marginal_history + positive_history + negative_history + phases;
}

std::size_t PriorOffset::planned_bytes(std::size_t variables, const OffsetParameters& parameters) {
    if (variables > std::numeric_limits<std::uint32_t>::max()) {
        throw std::length_error("offset variable count must fit in uint32");
    }
    if (!parameters.enabled) {
        return 0;
    }
    const auto values = mero::planned_bytes<double>(variables);
    const auto history = mero::planned_bytes<double>(history_elements(variables, parameters));
    const auto phases = mero::planned_bytes<OffsetPhase>(parameters.phases.size());
    return checked_add(checked_add(values, checked_product(3, history)), phases);
}

PriorOffset::PriorOffset(std::size_t variables, const OffsetParameters& parameters,
                         std::optional<std::size_t> max_bytes)
    : variables_(variables),
      parameters_{parameters.enabled, parameters.first_iteration, parameters.period, parameters.window, {}},
      block_history_(parameters.window == parameters.period) {
    check_workspace_budget(planned_bytes(variables, parameters), max_bytes);
    if (!parameters_.enabled) {
        return;
    }
    const auto elements = history_elements(variables, parameters);
    std::size_t used = 0;
    const auto allocate = [&](auto& values, std::size_t count) {
        using Value = typename std::decay_t<decltype(values)>::value_type;
        check_workspace_budget(checked_add(used, mero::planned_bytes<Value>(count)), max_bytes);
        values.resize(count);
        used = checked_add(used, capacity_bytes(values));
        check_workspace_budget(used, max_bytes);
    };
    allocate(values_, variables);
    allocate(marginal_history_, elements);
    allocate(positive_history_, elements);
    allocate(negative_history_, elements);
    allocate(parameters_.phases, parameters.phases.size());
    std::copy(parameters.phases.begin(), parameters.phases.end(), parameters_.phases.begin());
}

void PriorOffset::reset() noexcept {
    collect_ = false;
    record_base_ = 0;
    std::fill(values_.begin(), values_.end(), 0.0);
    std::fill(marginal_history_.begin(), marginal_history_.end(), 0.0);
    std::fill(positive_history_.begin(), positive_history_.end(), 0.0);
    std::fill(negative_history_.begin(), negative_history_.end(), 0.0);
}

void PriorOffset::begin_iteration(std::uint64_t iteration, const double* prior,
                                  std::uint64_t shot_key) {
    collect_ = parameters_.enabled && iteration >= parameters_.first_iteration - parameters_.window;
    if (!collect_) {
        return;
    }
    // In rolling mode the next slot to write is also the oldest completed
    // slot. A pulse reads its history before record() overwrites that slot.
    std::size_t oldest_slot = 0;
    if (!block_history_) {
        oldest_slot = static_cast<std::size_t>((iteration - 1) % parameters_.window);
        record_base_ = oldest_slot * variables_;
    }

    const auto pulse_index = offset_pulse_index(iteration, parameters_);
    if (pulse_index == 0) {
        return;
    }
    const auto& phase = offset_phase(iteration, parameters_);
    for (std::size_t variable = 0; variable < variables_; ++variable) {
        double sum = 0.0;
        double positive = 0.0;
        double negative = 0.0;
        if (block_history_) {
            sum = marginal_history_[variable];
            positive = positive_history_[variable];
            negative = negative_history_[variable];
            marginal_history_[variable] = 0.0;
            positive_history_[variable] = 0.0;
            negative_history_[variable] = 0.0;
        } else {
            auto slot = oldest_slot;
            for (std::size_t count = 0; count < parameters_.window; ++count) {
                const auto index = slot * variables_ + variable;
                sum += marginal_history_[index];
                positive = std::max(positive, positive_history_[index]);
                negative = std::max(negative, negative_history_[index]);
                if (++slot == parameters_.window) {
                    slot = 0;
                }
            }
        }
        values_[variable] = 0.0;
        if (offset_eligible(prior[variable], sum, phase)) {
            const auto node_key = make_node_key(shot_key, static_cast<std::uint32_t>(variable));
            values_[variable] = offset_choice(positive, negative, keyed_uniform(node_key, pulse_index), phase);
        }
    }
}

void PriorOffset::record(std::size_t variable, double marginal, double positive, double negative) {
    if (!collect_) {
        return;
    }
    if (block_history_) {
        const double total = marginal_history_[variable] + marginal;
        if (!std::isfinite(total)) {
            throw std::overflow_error("nonfinite MERO-BP offset history sum");
        }
        marginal_history_[variable] = total;
        positive_history_[variable] = std::max(positive_history_[variable], positive);
        negative_history_[variable] = std::max(negative_history_[variable], negative);
    } else {
        const auto index = record_base_ + variable;
        marginal_history_[index] = marginal;
        positive_history_[index] = positive;
        negative_history_[index] = negative;
    }
}

OffsetMemory PriorOffset::memory_breakdown() const noexcept {
    return {capacity_bytes(values_), capacity_bytes(marginal_history_), capacity_bytes(positive_history_),
            capacity_bytes(negative_history_), capacity_bytes(parameters_.phases)};
}

}  // namespace mero
