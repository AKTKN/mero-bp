#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "integer_relay_bp/arithmetic.hpp"

namespace integer_relay_bp {

enum class Arithmetic { integer, floating };
enum class MemoryProduct { reduced, exact };
enum class MemorySampling { discrete, rounded_continuous, continuous };

struct Options {
    Arithmetic arithmetic = Arithmetic::integer;
    unsigned magnitude_bits = 4;
    double llr_scale = 2.0;
    MemoryProduct memory_product = MemoryProduct::reduced;
    MemorySampling memory_sampling = MemorySampling::discrete;
    std::vector<unsigned> beta_alphabet{10, 9, 8, 7, 6, 5, 4, 3};
    unsigned memory_scale = 8;
    unsigned initial_leg_iterations = 80;
    unsigned subsequent_leg_iterations = 60;
    unsigned maximum_subsequent_legs = 300;
    std::uint64_t seed = 20261209;
    bool zero_syndrome_shortcut = false;
};

struct Result {
    int iterations = 0;
    int executed = 0;
    int leg = 0;
    int unsatisfied = 0;
};

struct TrajectoryRow {
    Result result;
    unsigned local_iteration = 0;
    unsigned hard_weight = 0;
    unsigned hard_changes = 0;
    unsigned zero_messages = 0;
    unsigned saturated_messages = 0;
    unsigned saturated_marginals = 0;
    unsigned zero_memory_contributions = 0;
    std::vector<double> c2v, v2c, marginal, full_marginal, effective_prior, gamma;
    std::vector<unsigned> beta, unsatisfied_check_support;
    std::vector<std::uint8_t> correction;
};

struct Diagnostics {
    Result result;
    int qmax = 0;
    std::uint64_t variable_updates = 0;
    std::uint64_t edge_updates = 0;
    std::uint64_t marginal_saturated = 0;
    std::uint64_t effective_prior_saturated = 0;
    std::uint64_t effective_prior_clipped = 0;
    std::uint64_t marginal_zero = 0;
    double max_abs_accumulator = 0;
    double effective_prior_abs_sum = 0;
    double max_abs_effective_prior = 0;
    std::uint64_t memory_cancellations = 0;
    std::uint64_t memory_product_truncations = 0;
    std::uint64_t memory_product_abs_error_sum = 0;
    std::vector<std::uint64_t> c2v_occupancy, v2c_occupancy;
    std::map<std::string, std::uint64_t> beta_counts, beta_counts_initial, beta_counts_subsequent;
    std::vector<TrajectoryRow> trajectory;
    std::vector<unsigned> unsatisfied_check_support, variable_support;
    std::vector<std::uint8_t> correction;
};

class Decoder {
public:
    Decoder(std::vector<std::uint64_t> indptr, std::vector<std::uint32_t> indices,
            std::vector<double> priors, Options options);
    ~Decoder();
    Decoder(Decoder&&) noexcept;
    Decoder& operator=(Decoder&&) noexcept;

    std::size_t checks() const noexcept;
    std::size_t variables() const noexcept;

    void decode_batch(const std::uint8_t* syndromes, const std::uint64_t* shot_ids, std::size_t count,
                      std::uint8_t* corrections, int* iterations, int* legs, int* unsatisfied,
                      std::uint64_t* nanoseconds = nullptr, int* executed = nullptr,
                      bool skip_cycles = true) const;
    Diagnostics diagnose(const std::uint8_t* syndrome, std::uint64_t shot_id,
                         unsigned cap, bool include_states, bool force,
                         bool include_trajectory = true) const;

private:
    struct Impl;
    std::unique_ptr<const Impl> impl_;
};

}  // namespace integer_relay_bp
