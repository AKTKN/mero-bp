#pragma once

#include "mero/capacity.hpp"
#include "mero/parameters.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace mero {

struct HistoryStatistics {
    double mean;
    double absolute_mean;
};

class MarginalHistory {
public:
    MarginalHistory(std::size_t variables, const MemoryParameters& parameters,
                    std::optional<std::size_t> budget = std::nullopt);
    std::size_t memory_bytes() const;
    static std::size_t planned_bytes(std::size_t variables, const MemoryParameters& parameters);
    void reset(const double* prior);
    HistoryStatistics statistics(std::size_t variable) const;
    double strength(std::uint64_t iteration, std::size_t variable, double prior) const;
    void begin_iteration(std::uint64_t iteration);
    void record(std::size_t variable, double marginal);
    void record(std::uint64_t iteration, std::size_t variable, double marginal) {
        begin_iteration(iteration);
        record(variable, marginal);
    }

    const std::vector<double>& mean_ring() const { return mean_ring_; }
    const std::vector<double>& absolute_ring() const { return absolute_ring_; }
    const std::vector<double>& mean_sum() const { return mean_sum_; }
    const std::vector<double>& absolute_sum() const { return absolute_sum_; }

private:
    MarginalHistory(std::size_t variables, const MemoryParameters& parameters, BufferBudget budget);

    std::size_t variables_;
    MemoryParameters parameters_;
    double mean_reciprocal_;
    double absolute_reciprocal_;
    std::size_t mean_base_ = 0;
    std::size_t absolute_base_ = 0;
    bool recompute_ = false;
    std::vector<double> mean_ring_;
    std::vector<double> absolute_ring_;
    std::vector<double> mean_sum_;
    std::vector<double> absolute_sum_;
};

double memory_strength(std::uint64_t iteration, double prior, HistoryStatistics statistics,
                       const MemoryParameters& parameters);

}  // namespace mero
