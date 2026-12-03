#include "test_support.hpp"

#include "mero/memory.hpp"
#include "mero/parameters.hpp"
#include "mero/prior_offset.hpp"
#include "mero/rng.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

using mero_test::exact;
using mero_test::throws;
using mero_test::within_ulps;

void test_strength() {
    const mero::MemoryParameters p;
    const double prior[]{2, 5, 5};
    mero::MarginalHistory history(3, p);
    history.reset(prior);
    REQUIRE(history.statistics(0).mean == 2);
    REQUIRE(history.statistics(0).absolute_mean == 2);
    REQUIRE(exact(mero::memory_strength(1, 2, history.statistics(0), p), +0.0));
    history.record(1, 0, -2);
    REQUIRE(history.statistics(0).mean == 1.5);
    REQUIRE(exact(mero::memory_strength(2, 2, history.statistics(0), p), +0.0));
    history.record(2, 0, -2);
    REQUIRE(history.statistics(0).mean == 1);
    REQUIRE(history.statistics(0).absolute_mean == 2);
    REQUIRE(within_ulps(mero::memory_strength(3, 2, history.statistics(0), p), 0.3));
    REQUIRE(within_ulps(mero::memory_strength(3, 5, {5, 5}, p), 0.1));
    REQUIRE(within_ulps(mero::memory_strength(3, 5, {0, 5}, p), 0.5));
    REQUIRE(within_ulps(mero::memory_strength(3, 5, {15, 15}, p), 0.05));
    REQUIRE(exact(mero::memory_strength(1, 5, {0, 5}, p), +0.0));
    REQUIRE(exact(mero::memory_strength(2, 5, {0, 5}, p), +0.0));

    history.reset(prior);
    const std::array<double, 8> completed{1, -2, 3, -4, 5, -6, 7, -8};
    for (std::size_t i = 0; i < completed.size(); ++i) {
        history.record(i + 1, 0, completed[i]);
        history.record(i + 1, 1, i % 2 == 0 ? 5 : -5);
        history.record(i + 1, 2, 15);
    }
    REQUIRE(history.statistics(0).mean == -0.5);
    REQUIRE(history.statistics(0).absolute_mean == 4.5);
    REQUIRE(within_ulps(mero::memory_strength(9, 2, history.statistics(0), p), 0.5538461538461539));
    REQUIRE(history.statistics(1).mean == 0);
    REQUIRE(history.statistics(1).absolute_mean == 5);
    REQUIRE(mero::memory_strength(9, 5, history.statistics(1), p) == 0.5);
    REQUIRE(history.statistics(2).mean == 15);
    REQUIRE(history.statistics(2).absolute_mean == 15);
    REQUIRE(mero::memory_strength(9, 5, history.statistics(2), p) == 0.05);

    auto custom = p;
    custom.prior_coefficient = -2;
    custom.oscillation_coefficient = 10;
    REQUIRE(mero::memory_strength(3, 2, {2, 1}, custom) == -4.0 / 3.0);
    REQUIRE(mero::memory_strength(3, 2, {0, 2}, custom) == 4);
    custom.absolute_window = 7;
    REQUIRE(mero::MarginalHistory::planned_bytes(3, p) < mero::MarginalHistory::planned_bytes(3, custom));
    REQUIRE(throws<std::exception>([&] {
        mero::MarginalHistory::planned_bytes(std::numeric_limits<std::size_t>::max(), p);
    }));
}

using TestRow = std::array<double, 3>;

// Keep whole chronological test trajectories and recover the old sample and
// the last sample assigned to each physical slot by their iteration numbers.
// This deliberately does not maintain or query a ring.
void update_oracle_sum(TestRow& sums, const TestRow& prior, const std::vector<TestRow>& completed,
                       std::size_t window, std::size_t interval, bool magnitude) {
    const auto sample = [&](std::size_t iteration, std::size_t node) {
        const double value = iteration == 0 ? prior[node] : completed[iteration - 1][node];
        return magnitude ? std::abs(value) : value;
    };
    const auto iteration = completed.size();
    for (std::size_t node = 0; node < sums.size(); ++node) {
        if (iteration % interval != 0) {
            const auto old_iteration = iteration <= window ? 0 : iteration - window;
            sums[node] = (sums[node] - sample(old_iteration, node)) + sample(iteration, node);
            continue;
        }
        double total = 0;
        for (std::size_t slot = 1; slot <= window; ++slot) {
            const std::size_t latest = iteration < slot ? 0 :
                                       slot + window * ((iteration - slot) / window);
            total += sample(latest, node);
        }
        sums[node] = total;
    }
}

void test_history_against_oracle(unsigned mean_window, unsigned absolute_window, unsigned interval) {
    const TestRow prior{2.0, 1.125, 0.125};
    mero::MemoryParameters parameters;
    parameters.mean_window = mean_window;
    parameters.absolute_window = absolute_window;
    parameters.recompute_interval = interval;
    mero::MarginalHistory history(prior.size(), parameters);
    history.reset(prior.data());
    std::vector<TestRow> completed;
    TestRow means{};
    TestRow absolute_means{};
    for (std::size_t node = 0; node < prior.size(); ++node) {
        means[node] = mean_window * prior[node];
        absolute_means[node] = absolute_window * prior[node];
    }
    const std::array<double, 9> noisy{1e16, -1e16, 1, -2, 0.25, -1e-14, -0.0, 8, -0.0625};
    const double mean_scale = 1.0 / mean_window;
    const double absolute_scale = 1.0 / absolute_window;
    for (std::size_t iteration = 1; iteration < 100; ++iteration) {
        TestRow row{};
        for (std::size_t node = 0; node < prior.size(); ++node) {
            const auto before = history.statistics(node);
            REQUIRE(exact(before.mean, means[node] * mean_scale));
            REQUIRE(exact(before.absolute_mean, absolute_means[node] * absolute_scale));
            row[node] = noisy[(iteration + 3 * node) % noisy.size()];
            history.record(iteration, node, row[node]);
        }
        completed.push_back(row);
        update_oracle_sum(means, prior, completed, mean_window, interval, false);
        update_oracle_sum(absolute_means, prior, completed, absolute_window, interval, true);
    }
}

void test_rng_vectors() {
    struct KnownAnswer {
        std::uint64_t seed;
        std::uint64_t shot;
        std::uint32_t node;
        std::uint64_t pulse;
        std::uint64_t shot_key;
        std::uint64_t node_key;
        double uniform;
    };
    // First five rows are from tests/fixtures/tiny_golden_cases.json.
    // The final row independently exercises unsigned wraparound at the extremes.
    const std::array<KnownAnswer, 6> vectors{{
        {2026120101, 0, 0, 1, 0x52f69c49ef7ce185, 0x7714c9d0c27a23fe, 0x1.262c50a80e558p-4},
        {2026120101, 31000002, 0, 1, 0x0c78601516a3e6f1, 0xc87ac8f6478c2d0e, 0x1.0095954f71c71p-1},
        {2026120101, 31000002, 8783, 121, 0x0c78601516a3e6f1, 0xe129f832c1ee7d26, 0x1.5efc6da429843p-1},
        {2026120101, 31013166, 4851, 1001, 0xcab09192d9f57b6f, 0x18679cd50a248fdf, 0x1.b0a1daf27900ep-2},
        {0, 9223372036854775815ULL, 17, 3000, 0x2eb2b952dcb18ae0, 0xb38f6114956d1285, 0x1.f04eb0c237b39p-1},
        {UINT64_MAX, UINT64_MAX, UINT32_MAX, UINT64_MAX, 0x4e15d4c96ef7a6a5, 0x5653627fcbd2c126, 0x1.e1cff37badd70p-1},
    }};
    for (const auto& test : vectors) {
        const auto shot_key = mero::make_shot_key(test.seed, test.shot);
        REQUIRE(shot_key == test.shot_key);
        const auto node_key = mero::make_node_key(shot_key, test.node);
        REQUIRE(node_key == test.node_key);
        REQUIRE(mero::keyed_uniform(node_key, test.pulse) == test.uniform);
    }
}

void test_clock_and_branches() {
    const mero::OffsetParameters parameters;
    const auto& phase1 = parameters.phases[0];
    REQUIRE(mero::offset_eligible(2, 0.5, phase1));
    REQUIRE(!mero::offset_eligible(2, 2.8, phase1));
    REQUIRE(mero::offset_choice(4, 6, 0.1, phase1) == 3);
    REQUIRE(mero::offset_choice(4, 6, 0.3, phase1) == -1.568);
    REQUIRE(mero::offset_choice(4, 6, phase1.positive_probability, phase1) == -1.568);
    struct Clock {
        std::uint64_t iteration;
        std::uint64_t pulse;
        std::size_t phase;
    };
    const std::array<Clock, 17> cases{{
        {54, 0, 0}, {55, 0, 0}, {60, 0, 0}, {61, 1, 0}, {62, 0, 0}, {66, 0, 0},
        {67, 2, 0}, {775, 120, 0}, {780, 0, 0}, {781, 121, 1}, {6055, 1000, 1},
        {6060, 0, 1}, {6061, 1001, 2}, {18055, 3000, 2}, {18060, 0, 2},
        {18061, 3001, 2}, {UINT64_MAX, 0, 2},
    }};
    for (const auto& test : cases) {
        REQUIRE(mero::offset_pulse_index(test.iteration, parameters) == test.pulse);
        if (test.iteration >= parameters.first_iteration) {
            REQUIRE(&mero::offset_phase(test.iteration, parameters) == &parameters.phases[test.phase]);
        }
    }

    auto disabled = parameters;
    disabled.enabled = false;
    REQUIRE(mero::offset_pulse_index(61, disabled) == 0);
    REQUIRE(mero::PriorOffset::planned_bytes(5, disabled) == 0);
    mero::PriorOffset off(5, disabled);
    off.reset();
    off.begin_iteration(61, nullptr, 0);
    off.record(0, -1, 2, 3);
    REQUIRE(exact(off.value(0), +0.0));
    REQUIRE(throws<std::exception>([&] {
        mero::PriorOffset::planned_bytes(std::numeric_limits<std::size_t>::max(), parameters);
    }));
}

void test_offset_replacement() {
    const double prior[]{2};
    const mero::OffsetParameters parameters;
    mero::PriorOffset offsets(1, parameters);
    offsets.reset();
    const auto shot_key = mero::make_shot_key(2026120101, 0);
    const std::array<double, 6> first_history{2, -1, 1, -3, 2.5, -1};
    for (std::uint64_t iteration = 1; iteration <= 67; ++iteration) {
        offsets.begin_iteration(iteration, prior, shot_key);
        if (iteration < 61 || iteration == 67) {
            REQUIRE(exact(offsets.value(0), +0.0));
        } else {
            REQUIRE(offsets.value(0) == 3.0);
        }
        if (iteration < 55) {
            offsets.record(0, -100, 70, 100);
        } else if (iteration <= 60) {
            offsets.record(0, first_history[iteration - 55], 4, 6);
        } else {
            offsets.record(0, 0.5, 1, 0);
        }
    }
    offsets.reset();
    offsets.begin_iteration(1, prior, shot_key);
    REQUIRE(exact(offsets.value(0), +0.0));
}

void test_offset_overflow() {
    const auto largest = std::numeric_limits<double>::max();
    const double prior[]{2};
    auto phase = mero::OffsetParameters{}.phases.front();
    phase.threshold = largest;
    REQUIRE(throws<std::overflow_error>([&] { mero::offset_eligible(2, 0, phase); }));

    const mero::OffsetParameters defaults;
    mero::PriorOffset block(1, defaults);
    block.reset();
    block.begin_iteration(55, prior, 0);
    block.record(0, largest, largest, 0);
    block.begin_iteration(56, prior, 0);
    REQUIRE(throws<std::overflow_error>([&] { block.record(0, largest, largest, 0); }));

    auto custom = defaults;
    custom.first_iteration = 4;
    custom.window = 3;
    custom.period = 2;
    custom.phases = {defaults.phases.back()};
    mero::PriorOffset rolling(1, custom);
    rolling.reset();
    for (std::uint64_t iteration = 1; iteration <= 3; ++iteration) {
        rolling.begin_iteration(iteration, prior, 0);
        rolling.record(0, largest, largest, 0);
    }
    REQUIRE(throws<std::overflow_error>([&] { rolling.begin_iteration(4, prior, 0); }));
}

struct OffsetFrame {
    TestRow marginal;
    std::array<double, 3> messages;
};

constexpr std::array<std::size_t, 4> edge_boundaries{0, 2, 3, 3};

// Exact modular definition, independently structured from the production keys.
// Here the high 53 bits are converted by integer division and ldexp.
double reference_uniform(std::uint64_t seed, std::uint64_t shot, std::size_t node,
                         std::uint64_t pulse) {
    const auto permute = [](std::uint64_t value) {
        value = (value ^ (value >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
        value = (value ^ (value >> 27)) * UINT64_C(0x94d049bb133111eb);
        return value ^ (value >> 31);
    };
    const auto salted = permute(seed ^ UINT64_C(0x4849535442494153)) ^ shot;
    const auto indexed = permute(permute(salted) ^ UINT64_C(0x5054524f554e4431)) ^ node;
    return std::ldexp(static_cast<double>(permute(permute(indexed) ^ pulse) / 2048), -53);
}

void test_offset_against_full_history(const mero::OffsetParameters& parameters, std::size_t passes) {
    const TestRow prior{2.0, 3.0, 1.0};
    constexpr std::uint64_t seed = 2026120101;
    constexpr std::uint64_t shot = 31000002;
    const auto shot_key = mero::make_shot_key(seed, shot);
    mero::PriorOffset summary(prior.size(), parameters);
    summary.reset();
    std::vector<OffsetFrame> completed;
    TestRow held{};
    const std::array<double, 9> noisy{2.0, -1.0, -1e-12, -2, 1e-12, 7, 0, 1e16, -1e16};
    for (std::size_t iteration = 1; iteration <= passes; ++iteration) {
        summary.begin_iteration(iteration, prior.data(), shot_key);
        if (iteration >= parameters.first_iteration &&
            (iteration - parameters.first_iteration) % parameters.period == 0) {
            const std::uint64_t pulse = (iteration - parameters.first_iteration) / parameters.period + 1;
            auto phase = parameters.phases.begin();
            while (phase->through_iteration && iteration > *phase->through_iteration) {
                ++phase;
            }
            for (std::size_t node = 0; node < prior.size(); ++node) {
                double total = 0;
                double high = 0;
                double low = 0;
                for (std::size_t i = completed.size() - parameters.window; i < completed.size(); ++i) {
                    const auto& frame = completed[i];
                    const double marginal = frame.marginal[node];
                    total += marginal;
                    high = std::max(high, marginal);
                    low = std::min(low, marginal);
                    for (std::size_t edge = edge_boundaries[node]; edge < edge_boundaries[node + 1]; ++edge) {
                        high = std::max(high, frame.messages[edge]);
                        low = std::min(low, frame.messages[edge]);
                    }
                }
                held[node] = 0;
                if (total < phase->threshold * prior[node]) {
                    const double u = reference_uniform(seed, shot, node, pulse);
                    held[node] = u < phase->positive_probability ? phase->positive_scale * (-low) :
                                                                  -phase->negative_scale * high;
                    // An all-nonnegative window has +0 negative extent.
                    if (held[node] == 0 && u < phase->positive_probability) {
                        held[node] = 0;
                    }
                }
            }
        }
        OffsetFrame frame{};
        for (std::size_t node = 0; node < prior.size(); ++node) {
            REQUIRE(exact(summary.value(node), held[node]));
            frame.marginal[node] = noisy[(iteration + 2 * node) % noisy.size()];
            frame.messages[node] = 3 * noisy[(5 * iteration + node) % noisy.size()];
        }
        for (std::size_t node = 0; node < prior.size(); ++node) {
            double high = std::max(0.0, frame.marginal[node]);
            double negative = std::max(0.0, -frame.marginal[node]);
            for (std::size_t edge = edge_boundaries[node]; edge < edge_boundaries[node + 1]; ++edge) {
                high = std::max(high, frame.messages[edge]);
                negative = std::max(negative, -frame.messages[edge]);
            }
            summary.record(node, frame.marginal[node], high, negative);
        }
        completed.push_back(frame);
    }
}

} // namespace

int main() {
    return mero_test::run([] {
        test_strength();
        test_history_against_oracle(8, 8, 8);
        test_history_against_oracle(3, 5, 4);
        test_history_against_oracle(3, 3, 2);
        test_rng_vectors();
        test_clock_and_branches();
        test_offset_replacement();
        test_offset_overflow();
        const mero::OffsetParameters defaults;
        test_offset_against_full_history(defaults, 18065);
        auto rolling = defaults;
        rolling.first_iteration = 7;
        rolling.period = 3;
        rolling.window = 5;
        rolling.phases[0].through_iteration = 12;
        rolling.phases[1].through_iteration = 21;
        test_offset_against_full_history(rolling, 90);
        rolling.window = 2;
        test_offset_against_full_history(rolling, 90);
    });
}
