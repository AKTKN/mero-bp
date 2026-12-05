#include "kernel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

using namespace sliding;

namespace {

#define REQUIRE(expression) check(bool(expression), #expression, __LINE__)

void check(bool passed, const char* expression, int line) {
    if (!passed) {
        throw std::logic_error("line " + std::to_string(line) + ": " + expression);
    }
}

std::uint64_t bits(double x) {
    std::uint64_t value;
    std::memcpy(&value, &x, sizeof(value));
    return value;
}

bool exact(double x, double y) { return bits(x) == bits(y); }

bool exact(const std::vector<double>& a, const std::vector<double>& b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(),
                                             [](double x, double y) { return exact(x, y); });
}

Graph make_graph(std::initializer_list<std::initializer_list<std::uint32_t>> rows,
                 std::vector<double> priors) {
    Graph graph;
    graph.prior = std::move(priors);
    graph.row_ptr.push_back(0);
    graph.var_ptr.resize(graph.prior.size() + 1, 0);
    for (const auto& cols : rows) {
        graph.edge_var.insert(graph.edge_var.end(), cols.begin(), cols.end());
        graph.row_ptr.push_back(graph.edge_var.size());
        graph.global_checks.push_back(graph.global_checks.size());
        for (auto i : cols) {
            ++graph.var_ptr.at(i + 1);
        }
    }
    for (std::size_t i = 0; i < graph.prior.size(); ++i) {
        graph.var_ptr[i + 1] += graph.var_ptr[i];
        graph.global_vars.push_back(i);
    }
    auto position = graph.var_ptr;
    graph.var_edges.resize(graph.edge_var.size());
    for (std::size_t e = 0; e < graph.edge_var.size(); ++e) {
        graph.var_edges[position[graph.edge_var[e]]++] = e;
    }
    return graph;
}

Graph trace_graph() {
    return make_graph({{0, 1, 2}, {1, 2, 3}, {0, 2}, {}}, {1.25, 1.25, 1.25, 1.875});
}
const std::vector<std::uint8_t> trace_syndrome{1, 0, 0, 1};

double tape(DrawEvent, std::uint64_t ordinal, std::uint32_t global_var, void*) {
    return static_cast<double>((ordinal * 41 + global_var * 13) % 100) / 100.0;
}

void same_state(const KernelState& a, const KernelState& b) {
    REQUIRE(a.clock == b.clock);
    REQUIRE(exact(a.v, b.v));
    REQUIRE(exact(a.c, b.c));
    REQUIRE(exact(a.marginal, b.marginal));
    REQUIRE(a.hard == b.hard);
    REQUIRE(a.node.size() == b.node.size());
    for (std::size_t i = 0; i < a.node.size(); ++i) {
        const auto& p = a.node[i];
        const auto& q = b.node[i];
        REQUIRE(exact(p.offset, q.offset) && exact(p.gamma, q.gamma) && p.filled == q.filled);
        for (std::size_t j = 0; j < p.slots.size(); ++j) {
            const auto& u = p.slots[j];
            const auto& v = q.slots[j];
            REQUIRE(exact(u.posterior, v.posterior));
            REQUIRE(exact(u.min_message, v.min_message));
            REQUIRE(exact(u.max_message, v.max_message));
            REQUIRE(u.real == v.real);
        }
    }
    REQUIRE(a.counters.sweeps == b.counters.sweeps);
    REQUIRE(a.counters.relay_resets == b.counters.relay_resets);
    REQUIRE(a.counters.prior_pulses == b.counters.prior_pulses);
    REQUIRE(a.counters.real_history == b.counters.real_history);
    REQUIRE(a.counters.padded_history == b.counters.padded_history);
}

void test_hand_sweep() {
    const double p = std::log(9.0);
    const double q = std::log(4.0);
    auto graph = make_graph({{0, 1}}, {p, q});
    KernelState s;
    initialize(s, graph, Family::min_sum, 0, {});
    sweep(s, graph, Family::min_sum, {1}, {});
    REQUIRE(exact(s.c, {-q, -p}));
    REQUIRE(exact(s.v, {p, q}));
    REQUIRE(exact(s.marginal, {p - q, q - p}));
    REQUIRE(s.hard == (std::vector<std::uint8_t>{0, 1}));
    REQUIRE((s.hard[0] ^ s.hard[1]) == 1);
    REQUIRE(s.clock == 1 && s.counters.c2v == 2 && s.counters.v2c == 2);
    REQUIRE(s.counters.marginal_updates == 2);

    const auto sparse = make_graph({{}, {1}}, {1, 2, 3});
    initialize(s, sparse, Family::min_sum, 0, {});
    sweep(s, sparse, Family::min_sum, {1, 1}, {});
    REQUIRE(exact(s.c, {-std::numeric_limits<double>::max()}));
    REQUIRE(exact(s.v, {2}));
    REQUIRE(exact(s.marginal[0], 1) && exact(s.marginal[2], 3));
    REQUIRE(s.hard == (std::vector<std::uint8_t>{0, 1, 0}));
    REQUIRE(hard_bit(Family::relay, 0.0) && hard_bit(Family::relay, -0.0));
}

void test_check_exclusion_and_sign() {
    const auto graph = make_graph({{0, 1, 2, 3, 4}}, {1, 2, 3, 4, 5});
    const std::array examples{
        std::vector<double>{2, 2, -3, -9, 4},
        std::vector<double>{-0.0, 0.0, 7, -7, 8},
        std::vector<double>{0.0, 2, -3, 4, 5}
    };
    for (const auto family : {Family::min_sum, Family::prior_tilt, Family::relay}) {
        for (auto v : examples) {
            for (auto syndrome : {0, 1}) {
                KernelState state;
                initialize(state, graph, family, 0, {});
                state.v = v;
                sweep(state, graph, family, {static_cast<std::uint8_t>(syndrome)}, {});
                for (std::size_t omitted = 0; omitted < v.size(); ++omitted) {
                    auto minimum = std::numeric_limits<double>::max();
                    double sign = syndrome ? -1.0 : 1.0;
                    for (std::size_t e = 0; e < v.size(); ++e) {
                        if (e == omitted) {
                            continue;
                        }
                        minimum = std::min(minimum, std::abs(v[e]));
                        if (family == Family::relay ? std::signbit(v[e]) : v[e] <= 0.0) {
                            sign *= -1.0;
                        }
                    }
                    REQUIRE(exact(state.c[omitted], std::copysign(minimum, sign)));
                }
            }
        }
    }
}

void test_padding_and_pending_interventions() {
    const auto graph = trace_graph();
    REQUIRE(prior_tilt_elapsed(54) == 0 && prior_tilt_elapsed(55) == 1);
    REQUIRE(prior_tilt_elapsed(60) == 6 && prior_tilt_elapsed(61) == 1);
    REQUIRE(prior_tilt_elapsed(66) == 6 && prior_tilt_elapsed(67) == 1);
    KernelState state;
    initialize(state, graph, Family::prior_tilt, 63, {});
    for (std::size_t i = 0; i < state.node.size(); ++i) {
        const auto& node = state.node[i];
        REQUIRE(node.filled == 3 && node.offset == 0.0);
        for (std::size_t j = 0; j < node.slots.size(); ++j) {
            REQUIRE(!node.slots[j].real);
            const auto expected = j < 3 ? graph.prior[i] : 0.0;
            REQUIRE(exact(node.slots[j].posterior, expected));
            REQUIRE(exact(node.slots[j].min_message, expected));
            REQUIRE(exact(node.slots[j].max_message, expected));
        }
    }
    sweep(state, graph, Family::prior_tilt, trace_syndrome, {});
    REQUIRE(state.clock == 64 && state.node[1].filled == 4);
    REQUIRE(state.node[1].slots[3].real && !state.node[1].slots[4].real);
    REQUIRE(state.counters.real_history == graph.prior.size());

    for (const auto t : {60u, 66u}) {
        initialize(state, graph, Family::prior_tilt, t, {});
        state.counters = {};
        sweep(state, graph, Family::prior_tilt, trace_syndrome, {});
        REQUIRE(state.counters.prior_pulses == 1 && state.node[0].filled == 1);
        for (const auto& node : state.node) {
            REQUIRE(exact(node.offset, 0.0));  // all six slots filled with positive prior
        }
    }
}

void test_pause_and_active() {
    const auto graph = trace_graph();
    const DrawKey key{2026120604, 57, 0, true, tape};
    for (const auto family : {Family::min_sum, Family::prior_tilt, Family::relay}) {
        KernelState dense;
        KernelState active;
        KernelState restored;
        bool resume = false;
        initialize(dense, graph, family, 0, key);
        initialize(active, graph, family, 0, key);
        for (unsigned t = 1; t <= 6065; ++t) {
            auto target = trace_syndrome;
            if (t == 175 || t == 176) {
                target[1] ^= 1;
            }
            sweep(dense, graph, family, target, key);
            sweep(active, graph, family, target, key, true);
            same_state(dense, active);
            if (resume) {
                sweep(restored, graph, family, target, key);
                same_state(dense, restored);
                REQUIRE(dense.counters.c2v == restored.counters.c2v);
                REQUIRE(dense.counters.v2c == restored.counters.v2c);
            }
            if (t == 60 || t == 63 || t == 66 || t == 80 || t == 140 || t == 780) {
                // Restore only the semantic fields in an unrelated workspace.
                restored = KernelState{dense.v, dense.c, dense.marginal, dense.hard,
                                       dense.node, dense.clock, dense.counters, {}};
                resume = true;
            }
        }
        REQUIRE(dense.counters.c2v == dense.clock * graph.edge_var.size());
        REQUIRE(dense.counters.v2c == dense.clock * graph.edge_var.size());
        REQUIRE(active.counters.c2v <= dense.counters.c2v);
        REQUIRE(active.counters.v2c <= dense.counters.v2c);
        const auto stable = make_graph({{0, 1}, {}}, {1.25, 1.875});
        const std::vector<std::uint8_t> stable_syndrome{0, 1};
        dense = KernelState{};
        active = KernelState{};
        initialize(dense, stable, family, 0, key);
        initialize(active, stable, family, 0, key);
        for (int t = 0; t < 300; ++t) {
            sweep(dense, stable, family, stable_syndrome, key);
            sweep(active, stable, family, stable_syndrome, key, true);
            same_state(dense, active);
        }
        REQUIRE(active.counters.c2v < dense.counters.c2v);
        REQUIRE(active.counters.v2c < dense.counters.v2c);
        REQUIRE(active.counters.marginal_updates < dense.counters.marginal_updates);
        if (family != Family::relay) {
            // Each edge's first output is required. Thereafter one positive
            // degree-two check is exactly stable and the other has no edges.
            REQUIRE(active.counters.c2v == 2 && active.counters.v2c == 2);
            REQUIRE(active.counters.marginal_updates == 2);
            REQUIRE(active.counters.sweeps == 300);
        }
        if (family == Family::prior_tilt) {
            REQUIRE(active.counters.real_history == (300 - 54) * 2);
            REQUIRE(active.counters.prior_pulses == 40);
        }
    }
}

void test_relay_resets_and_native_fallback() {
    const auto graph = trace_graph();
    const DrawKey key{2026120604, 42, 7, true, tape};
    KernelState state;
    initialize(state, graph, Family::relay, 0, key);
    for (int t = 0; t < 80; ++t) {
        sweep(state, graph, Family::relay, trace_syndrome, key);
    }
    const auto initial_stop = state;
    REQUIRE(state.counters.relay_resets == 0 && exact(state.node[0].gamma, 0.125));
    // Genuine reset should remove stale edge values but keep relay's R input.
    auto stale = state;
    std::fill(stale.v.begin(), stale.v.end(), 919.0);
    std::fill(stale.c.begin(), stale.c.end(), -273.0);
    sweep(state, graph, Family::relay, trace_syndrome, key);
    sweep(stale, graph, Family::relay, trace_syndrome, key);
    same_state(state, stale);
    REQUIRE(state.counters.relay_resets == 1);
    REQUIRE(!exact(state.node[0].gamma, 0.125));
    while (state.clock < 140) {
        sweep(state, graph, Family::relay, trace_syndrome, key);
    }
    REQUIRE(state.counters.relay_resets == 1);
    sweep(state, graph, Family::relay, trace_syndrome, key);
    REQUIRE(state.counters.relay_resets == 2 && state.clock == 141);
    while (state.clock < 200) {
        sweep(state, graph, Family::relay, trace_syndrome, key);
    }
    const auto native = decode_native_relay(graph, trace_syndrome, key, 2);
    REQUIRE(!native.converged && native.executed_sweeps == 200);
    REQUIRE(native.hard == initial_stop.hard && exact(native.posterior, initial_stop.marginal));
    REQUIRE(!exact(native.posterior, state.marginal));

    const auto solvable = make_graph({{0, 1}}, {3, 1});
    const auto success = decode_native_relay(solvable, {1}, key, 2);
    REQUIRE(success.converged && success.executed_sweeps == 1);
    REQUIRE(success.hard == (std::vector<std::uint8_t>{0, 1}));
}

void test_key_identity() {
    DrawKey key{2026120604, 42, 6, true};
    const auto original = uniform_draw(key, DrawEvent::prior_tilt, 3, 13);
    REQUIRE(exact(original, 0x1.40aa9bbcec464p-2));
    REQUIRE(exact(uniform_draw(key, DrawEvent::relay, 3, 13), 0x1.3384b774dbaa2p-2));
    key.window_index = 82;
    REQUIRE(exact(uniform_draw(key, DrawEvent::prior_tilt, 3, 13), original));
    REQUIRE(!exact(uniform_draw(key, DrawEvent::prior_tilt, 3, 14), original));
    REQUIRE(!exact(uniform_draw(key, DrawEvent::prior_tilt, 4, 13), original));
    REQUIRE(!exact(uniform_draw(key, DrawEvent::relay, 3, 13), original));
    key.persistent = false;
    const auto locally_keyed = uniform_draw(key, DrawEvent::prior_tilt, 3, 13);
    REQUIRE(!exact(locally_keyed, original));
    key.window_index = 6;
    REQUIRE(exact(uniform_draw(key, DrawEvent::prior_tilt, 3, 13), 0x1.648fe8a222b28p-3));
    REQUIRE(!exact(uniform_draw(key, DrawEvent::prior_tilt, 3, 13), locally_keyed));
}

void test_source_trace(const char* path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("could not read pinned source trace");
    }
    const auto graph = trace_graph();
    const DrawKey key{2026120604, 42, 7, true, tape};
    KernelState state;
    std::string previous;
    std::string name;
    std::uint64_t clock;
    unsigned comparisons = 0;
    unsigned tilt_states = 0;
    unsigned relay_states = 0;
    unsigned endpoints = 0;
    while (input >> name >> clock) {
        if (name == "relay_native" || name == "prior_tilt_success" || name == "relay_success") {
            const auto solvable = make_graph({{0, 1}}, {3, 1});
            NativeRelayResult native;
            if (name == "relay_native") {
                native = decode_native_relay(graph, trace_syndrome, key, 2);
            } else if (name == "relay_success") {
                native = decode_native_relay(solvable, {1}, key, 2);
            } else {
                KernelState solved;
                initialize(solved, solvable, Family::prior_tilt, 0, key);
                sweep(solved, solvable, Family::prior_tilt, {1}, key);
                native = {solved.hard, solved.marginal, solved.clock,
                          bool(solved.hard[0] ^ solved.hard[1])};
            }
            REQUIRE(native.executed_sweeps == clock);
            for (double actual : native.posterior) {
                std::uint64_t expected;
                input >> expected;
                REQUIRE(bits(actual) == expected);
            }
            for (auto actual : native.hard) {
                unsigned expected;
                input >> expected;
                REQUIRE(actual == expected);
            }
            unsigned converged;
            input >> converged;
            REQUIRE(native.converged == bool(converged));
            ++comparisons;
            ++endpoints;
            continue;
        }
        const auto family = name == "prior_tilt" ? Family::prior_tilt : Family::relay;
        REQUIRE(name == "prior_tilt" || name == "relay");
        tilt_states += family == Family::prior_tilt;
        relay_states += family == Family::relay;
        if (name != previous) {
            initialize(state, graph, family, 0, key);
            previous = name;
        }
        REQUIRE(clock >= state.clock);
        while (state.clock < clock) {
            sweep(state, graph, family, trace_syndrome, key);
        }
        for (const auto* values : {&state.v, &state.c, &state.marginal}) {
            for (std::size_t i = 0; i < values->size(); ++i) {
                std::uint64_t expected;
                input >> expected;
                if (bits((*values)[i]) != expected) {
                    throw std::logic_error("pinned source mismatch at " + name + " iteration " +
                                           std::to_string(clock) + " field " +
                                           std::to_string(i));
                }
            }
        }
        for (const auto& node : state.node) {
            std::uint64_t expected;
            input >> expected;
            REQUIRE(bits(family == Family::prior_tilt ? node.offset : node.gamma) == expected);
        }
        for (auto h : state.hard) {
            unsigned expected;
            input >> expected;
            REQUIRE(h == expected);
        }
        REQUIRE(input.good());
        ++comparisons;
    }
    REQUIRE(input.eof() && tilt_states == 24 && relay_states == 16 && endpoints == 3);
    std::cout << "Pinned Rust source trajectory/result comparisons: " << comparisons << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    try {
        test_hand_sweep();
        test_check_exclusion_and_sign();
        test_padding_and_pending_interventions();
        test_pause_and_active();
        test_relay_resets_and_native_fallback();
        test_key_identity();
        if (argc > 1) {
            test_source_trace(argv[1]);
        }
        std::cout << "Kernel tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
