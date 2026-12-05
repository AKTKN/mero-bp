#include "window.hpp"

#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

using namespace sliding;

void check(bool condition) {
    if (!condition) throw std::logic_error("native plan, correction, causality or accounting mismatch");
}

int main() {
    using Id = std::uint32_t;
    auto top = std::make_shared<Topology>(
        std::vector<Id>{0,2,4,6,8}, std::vector<Id>{0,1,1,2,2,3,3,4},
        std::vector<Id>{10,12,14,17}, std::vector<Id>{0,1,2,3},
        std::vector<double>(5, 1.0), std::vector<std::uint64_t>{0,1,0,0,1}, 1);
    auto plan = std::make_shared<WindowPlan>(top, 3, 1);
    check(plan->windows.size() == 2);
    check(plan->windows[0].commit_blocks == 1 && plan->windows[1].commit_blocks == 3);
    const Decoder cold(plan, Family::min_sum, Mode::cold, 2, 1);
    std::vector<std::uint8_t> syndrome{1,1,1,1};
    auto state = cold.start(5, true);
    cold.prepare_candidate(state, syndrome.data());
    std::vector<std::uint8_t> first{0,1,0,1};
    check(cold.commit_candidate(state, first.data(), first.size()) == 0);
    check(state.predicted == 1 && state.residual == std::vector<std::uint8_t>({0,0,1}));
    cold.prepare_candidate(state, syndrome.data());
    check(state.residual == std::vector<std::uint8_t>({0,1,1}));
    std::vector<std::uint8_t> last{0,1,0};
    check(cold.commit_candidate(state, last.data(), last.size()) == 0);
    check(state.predicted == 1 && state.correction == std::vector<std::uint8_t>({0,1,0,1,0}));
    check(state.invalid_checks == 0 && state.next_window == 2);

    for (auto family : {Family::min_sum, Family::prior_tilt, Family::relay}) {
        const Decoder decoder(plan, family, Mode::full_state, 2, 1);
        auto full = decoder.start(5, true), altered = full;
        auto future = syndrome;
        future[3] = 255;
        const auto a = decoder.advance(full, syndrome.data());
        const auto b = decoder.advance(altered, future.data());
        check(a.iterations == b.iterations && a.invalid_checks == b.invalid_checks);
        check(full.kernel.v == altered.kernel.v && full.residual == altered.residual);
        const auto work_before = full.kernel.counters.c2v;
        check(work_before == a.iterations * plan->windows[0].graph.edge_var.size());
        auto copy = full;
        const auto tail = decoder.advance(full, syndrome.data());
        const auto duplicate = decoder.advance(copy, syndrome.data());
        check(tail.iterations == duplicate.iterations && full.correction == copy.correction);
        check(full.kernel.counters.v2c == full.kernel.counters.c2v &&
              full.kernel.counters.c2v == work_before + tail.iterations * plan->windows[1].graph.edge_var.size());
    }
    std::cout << "Native causal access, mock commit and full-sweep counters passed\n";
}
