#include "test_support.hpp"

#include "mero/check_update.hpp"
#include "mero/graph.hpp"
#include "mero/hard_decision.hpp"
#include "mero/parameters.hpp"
#include "mero/variable_update.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

namespace {

using mero_test::exact;
using mero_test::throws;
using mero_test::within_ulps;

void test_graph() {
    std::uint64_t check_offsets[]{0, 2, 4, 4, 5};
    std::uint32_t check_columns[]{0, 3, 1, 3, 0};
    std::uint64_t observable_offsets[]{0, 2, 2, 4};
    std::uint32_t observable_columns[]{0, 2, 1, 4};
    const mero::CsrMatrixView checks{4, 5, check_offsets, check_columns, 5};
    const mero::CsrMatrixView observables{3, 5, observable_offsets, observable_columns, 4};
    const mero::Graph graph(checks, observables);

    check_offsets[2] = 1;
    check_columns[1] = 4;
    observable_offsets[1] = 1;
    observable_columns[2] = 3;
    REQUIRE(graph.num_checks() == 4);
    REQUIRE(graph.num_variables() == 5);
    REQUIRE(graph.num_observables() == 3);
    REQUIRE(graph.num_edges() == 5);
    REQUIRE(graph.max_variable_degree() == 2);
    REQUIRE(graph.check_offsets() == std::vector<std::uint64_t>{0, 2, 4, 4, 5});
    REQUIRE(graph.edge_variables() == std::vector<std::uint32_t>{0, 3, 1, 3, 0});
    REQUIRE(graph.variable_offsets() == std::vector<std::uint64_t>{0, 2, 3, 3, 5, 5});
    REQUIRE(graph.variable_edges() == std::vector<std::uint32_t>{0, 4, 2, 1, 3});
    REQUIRE(graph.observable_offsets() == std::vector<std::uint64_t>{0, 2, 2, 4});
    REQUIRE(graph.observable_variables() == std::vector<std::uint32_t>{0, 2, 1, 4});

    check_offsets[2] = 4;
    check_columns[1] = 3;
    observable_offsets[1] = 2;
    observable_columns[2] = 1;
    REQUIRE(mero::Graph::planned_bytes(checks, observables) == graph.memory_bytes());
    REQUIRE(throws<std::exception>([&] { mero::Graph(checks, observables, 1); }));

    const std::uint64_t zero[]{0};
    const mero::Graph no_observables(checks, {0, 5, zero, nullptr, 0});
    REQUIRE(no_observables.num_observables() == 0);
    const mero::Graph empty({0, 0, zero, nullptr, 0}, {0, 0, zero, nullptr, 0});
    REQUIRE(empty.num_edges() == 0);
    REQUIRE(empty.max_variable_degree() == 0);

    const std::uint64_t two[]{0, 2};
    const std::uint32_t duplicate[]{1, 1};
    const std::uint32_t descending[]{3, 1};
    const std::uint32_t outside[]{1, 5};
    REQUIRE(throws<std::exception>([&] { mero::Graph({1, 5, two, duplicate, 2}, observables); }));
    REQUIRE(throws<std::exception>([&] { mero::Graph({1, 5, two, descending, 2}, observables); }));
    REQUIRE(throws<std::exception>([&] { mero::Graph({1, 5, two, outside, 2}, observables); }));
    REQUIRE(throws<std::exception>([&] { mero::Graph({1, 5, two, descending, 1}, observables); }));
    REQUIRE(throws<std::exception>([&] { mero::Graph({0, 4, zero, nullptr, 0}, observables); }));

    const std::uint64_t too_large = std::uint64_t{1} << 32;
    REQUIRE(throws<std::exception>([&] {
        mero::Graph({0, too_large, zero, nullptr, 0}, {0, too_large, zero, nullptr, 0});
    }));
    REQUIRE(throws<std::exception>([&] {
        mero::Graph({1, 5, two, nullptr, too_large}, observables);
    }));
}

void test_gf2_parity() {
    const std::uint64_t check_offsets[]{0, 2, 4, 4, 5};
    const std::uint32_t check_columns[]{0, 3, 1, 3, 0};
    const std::uint8_t bits[]{1, 0, 1, 0, 1};
    const std::uint8_t syndrome[]{1, 0, 0, 1};
    const std::uint8_t impossible_syndrome[]{1, 0, 1, 1};
    std::array<std::uint8_t, 4> actual{};
    mero::multiply_gf2(check_offsets, check_columns, 4, bits, actual.data());
    REQUIRE(actual == std::array<std::uint8_t, 4>{1, 0, 0, 1});

    // H is rectangular, check 2 is empty, and each of the 70 O rows
    // alternates between testing an enabled bit and an unset bit.
    std::vector<std::uint64_t> observable_offsets{0};
    std::vector<std::uint32_t> observable_columns;
    for (unsigned row = 0; row < 70; ++row) {
        observable_offsets.push_back(row + 1);
        observable_columns.push_back(row % 2);
    }
    const mero::Graph graph({4, 5, check_offsets, check_columns, 5},
                            {70, 5, observable_offsets.data(), observable_columns.data(), 70});
    REQUIRE(mero::syndrome_matches(graph, bits, syndrome));
    REQUIRE(!mero::syndrome_matches(graph, bits, impossible_syndrome));
    std::array<std::uint8_t, 70> predictions{};
    mero::multiply_gf2(graph.observable_offsets().data(), graph.observable_variables().data(), 70,
                      bits, predictions.data());
    for (std::size_t i = 0; i < predictions.size(); ++i) {
        REQUIRE(predictions[i] == 1 - i % 2);
    }
    std::array<std::uint8_t, 9> packed{};
    mero::pack_bits(predictions.data(), predictions.size(), packed.data());
    REQUIRE(packed == std::array<std::uint8_t, 9>{85, 85, 85, 85, 85, 85, 85, 85, 21});
    mero::multiply_gf2(nullptr, nullptr, 0, nullptr, nullptr);
}

std::vector<double> exclude_recipient(const std::vector<double>& incoming, std::uint8_t syndrome,
                                      double clip) {
    std::vector<double> result(incoming.size());
    for (std::size_t recipient = 0; recipient < incoming.size(); ++recipient) {
        bool negative = syndrome != 0;
        double magnitude = incoming.size() == 1 ? clip : std::numeric_limits<double>::infinity();
        for (std::size_t sender = 0; sender < incoming.size(); ++sender) {
            if (sender == recipient) {
                continue;
            }
            negative = negative != std::signbit(incoming[sender]);
            magnitude = std::min(magnitude, std::abs(incoming[sender]));
        }
        result[recipient] = negative ? -magnitude : magnitude;
    }
    return result;
}

void verify_check(const std::vector<double>& incoming, std::uint8_t syndrome, double clip,
                  const std::vector<double>& expected) {
    std::vector<double> actual(incoming.size());
    mero::check_update_row(incoming.data(), incoming.size(), syndrome, clip, actual.data());
    REQUIRE(std::equal(actual.begin(), actual.end(), expected.begin(), expected.end(), exact));
}

void test_check_updates() {
    verify_check({2, -3, 4}, 0, 128, {-3, 2, -2});
    verify_check({2, -3, 4}, 1, 128, {3, -2, 2});
    verify_check({-2, 2, 5}, 0, 128, {2, -2, -2});
    verify_check({-0.0, 2, -3}, 0, 128, {-2, +0.0, -0.0});
    verify_check({+0.0, 2, -3}, 0, 128, {-2, -0.0, +0.0});
    verify_check({-0.0, +0.0, -3}, 0, 128, {-0.0, +0.0, -0.0});
    verify_check({-2, -3, -4}, 0, 128, {3, 2, 2});
    verify_check({2, 3, 4}, 0, 128, {3, 2, 2});
    verify_check({300, 400}, 0, 128, {400, 300});
    verify_check({-2}, 1, 11, {-11});
    verify_check({2}, 0, 11, {11});
    verify_check({}, 1, 11, {});

    const std::array<double, 10> alphabet{-3, -2, -1, -0.0, +0.0, 1, 2, 3, -300, 300};
    std::mt19937 random(4126);
    for (int sample = 0; sample < 250; ++sample) {
        std::vector<double> row(random() % 30);
        for (auto& value : row) {
            value = alphabet[random() % alphabet.size()];
        }
        for (std::uint8_t syndrome : {0, 1}) {
            verify_check(row, syndrome, 4, exclude_recipient(row, syndrome, 4));
        }
    }

    const std::uint64_t offsets[]{0, 0, 3, 4};
    const std::uint64_t no_observables[]{0};
    const std::uint32_t columns[]{0, 1, 2, 2};
    const mero::Graph graph({3, 3, offsets, columns, 4}, {0, 3, no_observables, nullptr, 0});
    const std::uint8_t syndrome[]{1, 0, 1};
    const double incoming[]{-0.0, 2, -3, 2};
    std::array<double, 4> outgoing{};
    mero::check_update(graph, syndrome, incoming, 16, outgoing.data());
    const std::array<double, 4> expected{-2, +0.0, -0.0, -16};
    REQUIRE(std::equal(outgoing.begin(), outgoing.end(), expected.begin(), exact));
}

void test_variable_updates() {
    const std::uint32_t edges[]{1, 3, 0};
    const double messages[]{0.75, 1.0, 999.0, -0.5};
    double history[]{0.6, 0.2, 222.0, -0.4};
    double outgoing[]{0, 0, 111, 0};
    double prefix[3]{};
    double marginal = 0;
    double positive = 0;
    double negative = 0;
    mero::update_variable(edges, 3, messages, history, outgoing, prefix, 2.0, 3.0, 0.4,
                          0.25, 0.5, 3.0, marginal, positive, negative);
    REQUIRE(marginal == 3.0);
    REQUIRE(within_ulps(outgoing[1], 2.86));
    REQUIRE(outgoing[3] == 3.0);
    REQUIRE(outgoing[0] == 3.0);
    REQUIRE(outgoing[2] == 111.0);
    REQUIRE(within_ulps(history[1], 1.08));
    REQUIRE(within_ulps(history[3], -0.66));
    REQUIRE(within_ulps(history[0], 0.99));
    REQUIRE(history[2] == 222.0);
    REQUIRE(positive == 3.0);
    REQUIRE(negative == 0.0);

    const std::uint32_t two_edges[]{0, 1};
    const double two_messages[]{-2, -4};
    double old_history[]{4, -6};
    mero::update_variable(two_edges, 2, two_messages, old_history, outgoing, prefix, 5, 15,
                          0.2, 0, 0.5, 128, marginal, positive, negative);
    REQUIRE(marginal == -1.0);
    REQUIRE(within_ulps(outgoing[0], 2.6));
    REQUIRE(within_ulps(outgoing[1], 5.6));
    REQUIRE(within_ulps(old_history[0], -1.2));
    REQUIRE(within_ulps(old_history[1], -5.2));
    REQUIRE(within_ulps(positive, 5.6));
    REQUIRE(negative == 1.0);

    const std::uint32_t ordered[]{0, 1, 2};
    const double large_messages[]{1e16, -1e16, 3};
    double zeros[3]{};
    mero::update_variable(ordered, 3, large_messages, zeros, outgoing, prefix, 1, 1, 0, 0,
                          0.5, 128, marginal, positive, negative);
    REQUIRE(marginal == 4.0);
    REQUIRE(outgoing[0] == -128.0);
    REQUIRE(outgoing[1] == 128.0);
    REQUIRE(exact(outgoing[2], +0.0));

    const double negative_zero[]{-0.0};
    double with_history[]{5};
    mero::update_variable(ordered, 1, negative_zero, with_history, outgoing, prefix, 1, 1, 0, 0,
                          0.5, 128, marginal, positive, negative);
    REQUIRE(exact(with_history[0], -0.0));

    mero::update_variable(nullptr, 0, nullptr, nullptr, nullptr, nullptr, 1, 5, 0.5, -2,
                          0.5, 128, marginal, positive, negative);
    REQUIRE(marginal == -1.0);
    REQUIRE(positive == 0.0);
    REQUIRE(negative == 1.0);
    REQUIRE(exact(mero::clip_llr(-0.0, 3), -0.0));
    REQUIRE(exact(mero::clip_llr(+0.0, 3), +0.0));
}

void test_parameters_and_prior() {
    const mero::Parameters defaults;
    defaults.validate();
    REQUIRE(defaults.max_iterations == 18060);
    REQUIRE(defaults.llr_clip == 128.0);
    REQUIRE(defaults.memory.warmup_iterations == 2);
    REQUIRE(defaults.memory.mean_window == 8);
    REQUIRE(defaults.memory.absolute_window == 8);
    REQUIRE(defaults.memory.recompute_interval == 8);
    REQUIRE(defaults.memory.prior_coefficient == 0.2);
    REQUIRE(defaults.memory.oscillation_coefficient == 0.8);
    REQUIRE(defaults.memory.destination_history_weight == 0.5);
    REQUIRE(defaults.offset.enabled);
    REQUIRE(defaults.offset.first_iteration == 61);
    REQUIRE(defaults.offset.period == 6);
    REQUIRE(defaults.offset.window == 6);
    REQUIRE(defaults.offset.phases.size() == 3);
    REQUIRE(defaults.offset.phases[0].through_iteration == 780);
    REQUIRE(defaults.offset.phases[1].through_iteration == 6060);
    REQUIRE(!defaults.offset.phases[2].through_iteration);
    const std::array<std::array<double, 4>, 3> phase_constants{{
        {1.4, 0.196, 0.5, 0.392}, {1.4, 0.118, 0.5, 0.56}, {2.1755, 0.1396, 0.2, 1.75}}};
    for (std::size_t i = 0; i < phase_constants.size(); ++i) {
        const auto& phase = defaults.offset.phases[i];
        REQUIRE(phase.threshold == phase_constants[i][0]);
        REQUIRE(phase.positive_probability == phase_constants[i][1]);
        REQUIRE(phase.positive_scale == phase_constants[i][2]);
        REQUIRE(phase.negative_scale == phase_constants[i][3]);
    }
    REQUIRE(defaults.rng_seed == 2026120101);

    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const auto invalid = [&defaults](auto change) {
        auto altered = defaults;
        change(altered);
        REQUIRE(throws<std::exception>([&] { altered.validate(); }));
    };
    invalid([](auto& p) { p.llr_clip = 0; });
    invalid([&](auto& p) { p.llr_clip = inf; });
    invalid([](auto& p) { p.memory.mean_window = 0; });
    invalid([](auto& p) { p.memory.absolute_window = 0; });
    invalid([](auto& p) { p.memory.recompute_interval = 0; });
    invalid([&](auto& p) { p.memory.destination_history_weight = nan; });
    invalid([](auto& p) { p.offset.period = 0; });
    invalid([](auto& p) { p.offset.window = 0; });
    invalid([](auto& p) { p.offset.first_iteration = p.offset.window; });
    invalid([](auto& p) { p.offset.phases.clear(); });
    invalid([](auto& p) { p.offset.phases[0].through_iteration = 781; });
    invalid([](auto& p) { p.offset.phases[1].through_iteration = 780; });
    invalid([](auto& p) { p.offset.phases[2].through_iteration = 18060; });
    invalid([](auto& p) { p.offset.phases[0].through_iteration.reset(); });
    invalid([](auto& p) { p.offset.phases[0].positive_probability = -0.01; });
    invalid([](auto& p) { p.offset.phases[0].positive_probability = 1.01; });
    invalid([](auto& p) { p.offset.phases[0].negative_scale = -1; });

    auto custom = defaults;
    custom.max_iterations = 0;
    custom.memory.prior_coefficient = -0.4;
    custom.memory.destination_history_weight = 1.25;
    custom.validate();
    custom.max_iterations = std::numeric_limits<std::uint32_t>::max();
    custom.rng_seed = std::numeric_limits<std::uint64_t>::max();
    custom.validate();

    using mero::PriorFormat;
    REQUIRE(mero::prior_log_odds(0.2, PriorFormat::probability) == std::log(4.0));
    REQUIRE(mero::prior_log_odds(145, PriorFormat::llr) == 145);
    REQUIRE(mero::prior_log_odds(std::nextafter(0.5, 0.0), PriorFormat::probability) > 0);
    for (double value : {-0.1, -0.0, +0.0, 0.5, 0.8, inf, nan,
                         std::numeric_limits<double>::denorm_min()}) {
        REQUIRE(throws<std::exception>([&] { mero::prior_log_odds(value, PriorFormat::probability); }));
    }
    for (double value : {-1.0, -0.0, +0.0, inf, nan}) {
        REQUIRE(throws<std::exception>([&] { mero::prior_log_odds(value, PriorFormat::llr); }));
    }
}

void test_hard_bits() {
    const double marginals[]{-1, -0.0, +0.0, +1, -8, 2, 1, -5, -6};
    const std::array<std::uint8_t, 9> expected{1, 1, 1, 0, 1, 0, 0, 1, 1};
    std::array<std::uint8_t, 9> actual{};
    mero::hard_decisions(marginals, actual.size(), actual.data());
    REQUIRE(actual == expected);
    for (std::size_t i = 0; i < actual.size(); ++i) {
        REQUIRE(mero::hard_bit(marginals[i]) == expected[i]);
    }
    REQUIRE(mero::packed_width(actual.size()) == 2);
    std::uint8_t packed[]{0xff, 0xff};
    mero::pack_bits(actual.data(), actual.size(), packed);
    REQUIRE(packed[0] == 0x97);
    REQUIRE(packed[1] == 0x01);
    REQUIRE(mero::packed_width(0) == 0);
    mero::pack_bits(nullptr, 0, nullptr);
    const double prior[]{2, 3, 5, 7, 11, 13, 17, 19, 23};
    REQUIRE(mero::correction_weight(prior, actual.data(), actual.size()) == 63);

    const double wide_prior[]{1e16, 1, 1};
    const std::uint8_t all[]{1, 1, 1};
    REQUIRE(mero::correction_weight(wide_prior, all, 3) == 1e16);
    REQUIRE(exact(mero::correction_weight(nullptr, nullptr, 0), +0.0));
}

} // namespace

int main() {
    return mero_test::run([] {
        test_graph();
        test_gf2_parity();
        test_check_updates();
        test_variable_updates();
        test_parameters_and_prior();
        test_hard_bits();
    });
}
