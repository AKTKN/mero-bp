#include "mero/memory.hpp"

#include "mero/capacity.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace mero {

namespace {

std::size_t ring_size(std::size_t variables, std::uint32_t window) {
    const auto count = checked_product(variables, window);
    planned_bytes<double>(count);
    return count;
}

}  // namespace

MarginalHistory::MarginalHistory(std::size_t variables, const MemoryParameters& parameters,
                                 std::optional<std::size_t> limit)
    : MarginalHistory(variables, parameters, BufferBudget(limit)) {}

MarginalHistory::MarginalHistory(std::size_t variables, const MemoryParameters& parameters,
                                 BufferBudget budget)
    : variables_(variables),
      parameters_(parameters),
      mean_reciprocal_(1.0 / parameters.mean_window),
      absolute_reciprocal_(1.0 / parameters.absolute_window),
      mean_ring_((check_workspace_budget(planned_bytes(variables, parameters), budget.remaining()),
                  budget.allocate<double>(ring_size(variables, parameters.mean_window)))),
      absolute_ring_(budget.allocate<double>(parameters.mean_window == parameters.absolute_window
                                                 ? 0
                                                 : ring_size(variables, parameters.absolute_window))),
      mean_sum_(budget.allocate<double>(variables)),
      absolute_sum_(budget.allocate<double>(variables)) {}

std::size_t MarginalHistory::memory_bytes() const {
    return capacity_bytes(mean_ring_) + capacity_bytes(absolute_ring_) + capacity_bytes(mean_sum_) +
           capacity_bytes(absolute_sum_);
}

std::size_t MarginalHistory::planned_bytes(std::size_t variables, const MemoryParameters& parameters) {
    if (!parameters.mean_window || !parameters.absolute_window || !parameters.recompute_interval) {
        throw std::invalid_argument("memory windows and recompute_interval must be positive");
    }
    const auto mean = ring_size(variables, parameters.mean_window);
    const auto absolute = parameters.mean_window == parameters.absolute_window
                              ? 0
                              : ring_size(variables, parameters.absolute_window);
    return mero::planned_bytes<double>(checked_add(checked_add(mean, absolute),
                                                   checked_product(variables, 2)));
}

void MarginalHistory::reset(const double* prior) {
    if (!variables_) {
        return;
    }
    for (std::size_t slot = 0; slot < parameters_.mean_window; ++slot) {
        std::copy_n(prior, variables_, mean_ring_.data() + slot * variables_);
    }
    if (!absolute_ring_.empty()) {
        for (std::size_t slot = 0; slot < parameters_.absolute_window; ++slot) {
            std::copy_n(prior, variables_, absolute_ring_.data() + slot * variables_);
        }
    }
    for (std::size_t variable = 0; variable < variables_; ++variable) {
        const double mean = parameters_.mean_window * prior[variable];
        const double absolute = parameters_.absolute_window * prior[variable];
        if (!std::isfinite(mean) || !std::isfinite(absolute)) {
            throw std::overflow_error("nonfinite initialized MERO-BP history sum");
        }
        mean_sum_[variable] = mean;
        absolute_sum_[variable] = absolute;
    }
}

HistoryStatistics MarginalHistory::statistics(std::size_t variable) const {
    return {mean_sum_[variable] * mean_reciprocal_,
            absolute_sum_[variable] * absolute_reciprocal_};
}

double MarginalHistory::strength(std::uint64_t iteration, std::size_t variable, double prior) const {
    return memory_strength(iteration, prior, statistics(variable), parameters_);
}

void MarginalHistory::begin_iteration(std::uint64_t iteration) {
    mean_base_ = ((iteration - 1) % parameters_.mean_window) * variables_;
    absolute_base_ = mean_base_;
    if (!absolute_ring_.empty()) {
        absolute_base_ = ((iteration - 1) % parameters_.absolute_window) * variables_;
    }
    recompute_ = iteration % parameters_.recompute_interval == 0;
}

void MarginalHistory::record(std::size_t variable, double marginal) {
    const auto mean_index = mean_base_ + variable;
    const double old_mean = mean_ring_[mean_index];
    double old_absolute = old_mean;
    mean_ring_[mean_index] = marginal;
    if (!absolute_ring_.empty()) {
        const auto absolute_index = absolute_base_ + variable;
        old_absolute = absolute_ring_[absolute_index];
        absolute_ring_[absolute_index] = marginal;
    }

    double mean = 0.0;
    double absolute = 0.0;
    if (recompute_) {
        const auto& retained_absolute = absolute_ring_.empty() ? mean_ring_ : absolute_ring_;
        for (std::size_t slot = 0; slot < parameters_.mean_window; ++slot) {
            mean = mean + mean_ring_[slot * variables_ + variable];
        }
        for (std::size_t slot = 0; slot < parameters_.absolute_window; ++slot) {
            absolute = absolute + std::abs(retained_absolute[slot * variables_ + variable]);
        }
    } else {
        mean = (mean_sum_[variable] - old_mean) + marginal;
        absolute = (absolute_sum_[variable] - std::abs(old_absolute)) + std::abs(marginal);
    }
    if (!std::isfinite(mean) || !std::isfinite(absolute)) {
        throw std::overflow_error("nonfinite MERO-BP history sum");
    }
    mean_sum_[variable] = mean;
    absolute_sum_[variable] = absolute;
}

double memory_strength(std::uint64_t iteration, double prior, HistoryStatistics statistics,
                       const MemoryParameters& parameters) {
    if (iteration <= parameters.warmup_iterations) {
        return 0.0;
    }
    const double variation = std::max(0.0, statistics.absolute_mean - std::abs(statistics.mean));
    const double numerator = parameters.prior_coefficient * prior +
                             parameters.oscillation_coefficient * variation;
    const double denominator = prior + statistics.absolute_mean;
    const double gamma = numerator / denominator;
    if (!std::isfinite(numerator) || !std::isfinite(denominator) || !std::isfinite(gamma)) {
        throw std::overflow_error("nonfinite MERO-BP memory strength");
    }
    return gamma;
}

}  // namespace mero
