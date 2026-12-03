#pragma once

#include <cstdint>
#include <optional>
#include <vector>

namespace mero {

struct MemoryParameters {
    std::uint32_t warmup_iterations = 2;
    std::uint32_t mean_window = 8;
    std::uint32_t absolute_window = 8;
    std::uint32_t recompute_interval = 8;
    double prior_coefficient = 0.2;
    double oscillation_coefficient = 0.8;
    double destination_history_weight = 0.5;
};

struct OffsetPhase {
    std::optional<std::uint32_t> through_iteration;
    double threshold;
    double positive_probability;
    double positive_scale;
    double negative_scale;
};

struct OffsetParameters {
    bool enabled = true;
    std::uint32_t first_iteration = 61;
    std::uint32_t period = 6;
    std::uint32_t window = 6;
    std::vector<OffsetPhase> phases{
        {780, 1.4, 0.196, 0.5, 0.392},
        {6060, 1.4, 0.118, 0.5, 0.56},
        {std::nullopt, 2.1755, 0.1396, 0.2, 1.75},
    };
};

struct Parameters {
    std::uint32_t schema_version = 1;
    std::uint32_t max_iterations = 18060;
    double llr_clip = 128.0;
    MemoryParameters memory;
    OffsetParameters offset;
    std::uint64_t rng_seed = 2026120101;

    void validate() const;
};

enum class PriorFormat { probability, llr };
double prior_log_odds(double value, PriorFormat format);

}  // namespace mero
