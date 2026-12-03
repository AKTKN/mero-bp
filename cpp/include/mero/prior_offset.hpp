#pragma once

#include "mero/parameters.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace mero {

// Schedule helpers operate on validated parameters. A zero index denotes no pulse.
std::uint64_t offset_pulse_index(std::uint64_t iteration, const OffsetParameters& parameters) noexcept;
const OffsetPhase& offset_phase(std::uint64_t iteration, const OffsetParameters& parameters) noexcept;
bool offset_eligible(double prior, double sum, const OffsetPhase& phase) noexcept;
double offset_choice(double positive, double negative, double uniform, const OffsetPhase& phase) noexcept;

struct OffsetMemory {
    std::size_t values;
    std::size_t marginal_history;
    std::size_t positive_history;
    std::size_t negative_history;
    std::size_t phases;

    std::size_t total() const noexcept;
};

class PriorOffset {
public:
    // Parameters must have passed Parameters::validate().
    PriorOffset(std::size_t variables, const OffsetParameters& parameters,
                std::optional<std::size_t> max_bytes = std::nullopt);
    static std::size_t planned_bytes(std::size_t variables, const OffsetParameters& parameters);

    void reset() noexcept;
    // Stage one full pass before recording its new marginal and edge extrema.
    void begin_iteration(std::uint64_t iteration, const double* prior, std::uint64_t shot_key) noexcept;
    void record(std::size_t variable, double marginal, double positive, double negative) noexcept;
    double value(std::size_t variable) const noexcept {
        return parameters_.enabled ? values_[variable] : 0.0;
    }

    OffsetMemory memory_breakdown() const noexcept;
    std::size_t memory_bytes() const noexcept { return memory_breakdown().total(); }

private:
    std::size_t variables_;
    OffsetParameters parameters_;
    bool block_history_;
    bool collect_ = false;
    std::size_t record_base_ = 0;
    std::vector<double> values_;
    std::vector<double> marginal_history_;
    std::vector<double> positive_history_;
    std::vector<double> negative_history_;
};

}  // namespace mero
