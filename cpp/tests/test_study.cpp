#include "mero/study.hpp"
#include "test_support.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <vector>

namespace {

using namespace mero;
using mero_test::throws;

constexpr std::uint64_t hp[]{0, 2, 4, 6}, op[]{0, 2};
constexpr std::uint32_t hc[]{0, 1, 1, 2, 2, 3}, oc[]{0, 1};
constexpr CsrMatrixView h{3, 4, hp, hc, 6}, o{1, 4, op, oc, 2};
constexpr double prior[]{3, 2, 1, 4};
constexpr std::uint8_t syndrome[]{1, 0, 1}, zero[]{0, 0, 0};

void small_checks() {
    StudyDecoder decoder(h, o, prior, PriorFormat::llr);
    const auto& graph = decoder.graph();
    SchedulePlan flood(graph, {}), layered(graph, {{0, 2}, {1}}, StudyOrder::alternating);
    REQUIRE(throws<std::logic_error>([&] { decoder.run(flood, 1); }));
    REQUIRE(throws<std::invalid_argument>([&] { SchedulePlan bad(graph, {{0, 1}, {2}}); }));
    REQUIRE(throws<std::invalid_argument>([&] { SchedulePlan bad(graph, {{0}, {0}, {2}}); }));
    REQUIRE(throws<std::invalid_argument>([&] { SchedulePlan bad(graph, {{0}, {1}}); }));
    REQUIRE(throws<std::invalid_argument>([&] { SchedulePlan bad(graph, {{0}, {1}, {3}}); }));

    const auto& s = decoder.state();
    decoder.reset(zero, 19);
    decoder.run(layered, 64);
    REQUIRE(s.converged && !s.iterations && !s.depth && s.cost == 0 && s.min_abs == 1);
    decoder.reset(syndrome, 19);
    decoder.run(flood, 64);
    // Incoming check messages (-2,-3), (+1,+2), (-4,-1).
    REQUIRE(s.marginal == std::vector<double>({1, 0, -1, 3}));
    REQUIRE(s.hard == std::vector<std::uint8_t>({0, 1, 1, 0}));
    REQUIRE(s.converged && s.iterations == 1 && s.depth == 1 && s.cost == 3);
    REQUIRE(s.min_abs == 0 && s.observables[0] && s.run.empty() && s.active.empty());

    decoder.reset(syndrome, 19);
    decoder.run(layered, 1);
    // The middle check sees (-1,-3) from the outer checks.
    REQUIRE(s.marginal == std::vector<double>({1, -4, -4, 3}));
    REQUIRE(s.converged && s.depth == 2);
    decoder.run(layered, 1, false);
    REQUIRE(s.marginal == std::vector<double>({4, -4, -4, 4}));
    REQUIRE(s.converged && s.depth == 4 && s.iterations == 2);

    StudyDecoder other(h, o, prior, PriorFormat::llr);
    other.reset(zero, 0);
    REQUIRE(throws<std::invalid_argument>([&] { other.run(flood, 1); }));
    REQUIRE(throws<std::invalid_argument>([&] { other.restore(decoder.snapshot()); }));
}

constexpr std::uint64_t xp[]{0, 2, 4, 6, 8};
constexpr std::uint32_t xc[]{0, 1, 1, 2, 2, 3, 0, 3};
constexpr CsrMatrixView cycle{4, 4, xp, xc, 8};
// Inconsistent syndrome on a ring. Every valid candidate must have even parity.
constexpr std::uint8_t odd[]{1, 0, 0, 0};

// Reconstruct every extrinsic directly by summing all incident edges except
// the destination. Dyadic constants keep the short trajectory exactly representable.
void exclusion_oracle() {
    StudyOptions options;
    options.memory = StudyMemory::constant;
    options.constant = 0.5;
    options.parameters.llr_clip = 4;
    options.ramp = options.diagnostics = true;
    StudyDecoder decoder(cycle, o, prior, PriorFormat::llr, options);
    SchedulePlan plan(decoder.graph(), {{0, 2}, {1, 3}}, StudyOrder::alternating);
    decoder.reset(odd, 121);

    std::array<double, 8> messages{}, history{}, correction{};
    std::array<double, 4> common{}, last{3, 2, 1, 4};
    std::array<unsigned, 4> winner{}, streak{};
    std::array<bool, 4> unsatisfied{true, false, false, false};
    unsigned switches = 0;
    for (unsigned t = 1; t <= 6; ++t) {
        auto rows = t % 2 ? std::array{0, 2, 1, 3} : std::array{1, 3, 0, 2};
        for (auto a : rows) {
            double extrinsic[2]{};
            for (int j = 0; j < 2; ++j) {
                const auto e = 2 * a + j;
                const auto i = xc[e];
                auto raw = prior[i] + common[i] - correction[e];
                for (int f = 0; f < 8; ++f)
                    if (f != e && xc[f] == i) raw += messages[f];
                extrinsic[j] = std::clamp(raw, -4., 4.);
            }
            const unsigned next = std::abs(extrinsic[0]) > std::abs(extrinsic[1]);
            if (t > 1 && winner[a] != next) switches += unsatisfied[a];
            streak[a] = next == winner[a] ? streak[a] + 1 : 1;
            winner[a] = next;
            const auto scale = (odd[a] ? -1. : 1.) * (1. - std::pow(0.5, t));
            // For degree two the other extrinsic supplies both sign and magnitude.
            messages[2 * a] = scale * extrinsic[1];
            messages[2 * a + 1] = scale * extrinsic[0];
        }
        const double gamma = t <= 2 ? 0 : 0.5;
        for (int e = 0; e < 8; ++e) {
            correction[e] = 0.5 * gamma * history[e];
            history[e] = messages[e] + gamma * history[e];
        }

        decoder.run(plan, 1);
        const auto& state = decoder.state();
        REQUIRE(!state.converged && state.hist == switches);
        for (int i = 0; i < 4; ++i) {
            common[i] = gamma * (last[i] - prior[i]);
            auto belief = prior[i];
            for (int e = 0; e < 8; ++e)
                if (xc[e] == static_cast<unsigned>(i)) belief += messages[e];
            last[i] = std::clamp(belief, -4., 4.);
            REQUIRE(state.marginal[i] == last[i]);
            REQUIRE(state.hard[i] == (last[i] <= 0));
            REQUIRE(state.run[i] == streak[i]);
        }
        for (int a = 0; a < 4; ++a)
            unsatisfied[a] = (last[xc[2*a]] <= 0) ^ (last[xc[2*a + 1]] <= 0) ^ odd[a];
        REQUIRE(state.observables[0] == ((last[0] <= 0) ^ (last[1] <= 0)));
    }
}

void compare(const DecoderStateSnapshot& left, const DecoderStateSnapshot& right) {
    REQUIRE(left.hard == right.hard && left.active == right.active && left.run == right.run);
    REQUIRE(left.observables == right.observables && left.hist == right.hist);
    REQUIRE(left.depth == right.depth && left.iterations == right.iterations);
    REQUIRE(left.cost == right.cost && left.min_abs == right.min_abs);
    REQUIRE(left.converged == right.converged);
    REQUIRE(left.marginal.size() == right.marginal.size());
    for (std::size_t i = 0; i < left.marginal.size(); ++i)
        REQUIRE(mero_test::exact(left.marginal[i], right.marginal[i]));
}

void replay() {
    for (auto mode : {StudyMemory::none, StudyMemory::constant, StudyMemory::adaptive,
                      StudyMemory::track, StudyMemory::pulse}) {
        StudyOptions opt;
        opt.memory = mode;
        opt.tilt = opt.diagnostics = true;
        StudyDecoder d(cycle, o, prior, PriorFormat::llr, opt);
        SchedulePlan mixed(d.graph(), {{0, 2}, {1, 3}}, StudyOrder::random);
        SchedulePlan swapped(d.graph(), {{2, 0}, {3, 1}}, StudyOrder::random);
        SchedulePlan serial(d.graph(), {{0}, {1}, {2}, {3}}, StudyOrder::alternating);
        SchedulePlan flood(d.graph(), {});

        d.reset(odd, 107);
        d.run(mixed, 60);
        const auto before_pulse = d.snapshot();
        d.run(serial, 3);
        d.run(mixed, 66);
        const auto reference = d.snapshot();
        REQUIRE(reference.depth == 2 * 126 + 4 * 3);
        d.reset(odd, 205);
        d.run(flood, 20);
        d.restore(before_pulse);
        d.run(serial, 3);
        std::array<std::uint8_t, 4> any{}, all{1, 1, 1, 1};
        for (int t = 64; t <= 129; ++t) {
            d.run(swapped, 1);
            if (t >= 66) {
                for (int i = 0; i < 4; ++i) {
                    any[i] |= d.state().hard[i];
                    all[i] &= d.state().hard[i];
                }
            }
        }
        compare(reference, d.state());
        for (int i = 0; i < 4; ++i) REQUIRE(d.state().active[i] == (any[i] != all[i]));
        d.reset(odd, 107);
        d.run(swapped, 60);
        compare(before_pulse, d.state());
    }
}

void strength_and_tilt() {
    constexpr std::uint64_t offsets[]{0, 2};
    constexpr std::uint32_t ids[]{0, 1};
    const CsrMatrixView pair{1, 2, offsets, ids, 2};
    constexpr double equal[]{1, 1};
    constexpr std::uint8_t target[]{1};
    // This pair has R1=R2=0, h2=-1. At t=3 the window mean is 3/4
    // and the exponential mean is 9/16. R4 = gamma(3)/2 exactly.
    for (auto mode : {StudyMemory::adaptive, StudyMemory::track, StudyMemory::pulse}) {
        StudyOptions opt;
        opt.memory = mode;
        if (mode == StudyMemory::adaptive) opt.parameters.memory.prior_coefficient = 7. / 32;
        if (mode == StudyMemory::track) opt.parameters.memory.prior_coefficient = 25. / 64;
        StudyDecoder d(pair, pair, equal, PriorFormat::llr, opt);
        SchedulePlan flood(d.graph(), {});
        d.reset(target, 0);
        d.run(flood, 3);
        REQUIRE(d.state().marginal[0] == 0);
        d.run(flood, 1);
        REQUIRE(d.state().marginal[0] == (mode == StudyMemory::track ? 0.125 : 0.0625));
    }
    // Force a negative pulse of half the positive V2C extremum (=1).
    StudyOptions tilt;
    tilt.tilt = true;
    tilt.parameters.offset.phases.front().positive_probability = 0;
    tilt.parameters.offset.phases.front().negative_scale = 0.5;
    StudyDecoder d(pair, pair, equal, PriorFormat::llr, tilt);
    SchedulePlan single(d.graph(), {{0}});
    d.reset(target, 0);
    d.run(single, 60);
    REQUIRE(d.state().marginal[0] == 0);
    d.run(single, 1);
    REQUIRE(d.state().marginal[0] == -0.5);
    d.run(single, 1);
    REQUIRE(d.state().marginal[0] == 0);
}

}  // namespace

int main() {
    return mero_test::run([] {
        small_checks();
        exclusion_oracle();
        replay();
        strength_and_tilt();
    });
}
