#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace sliding {

enum class Family : std::uint8_t { min_sum, prior_tilt, relay };
enum class DrawEvent : std::uint8_t { prior_tilt, relay };

struct Graph {
    std::vector<std::uint32_t> row_ptr;
    std::vector<std::uint32_t> edge_var;
    std::vector<std::uint32_t> var_ptr;
    std::vector<std::uint32_t> var_edges;
    std::vector<std::uint32_t> global_checks;
    std::vector<std::uint32_t> global_vars;
    std::vector<double> prior;
};

using ReplayDraw = double (*)(DrawEvent, std::uint64_t ordinal, std::uint32_t global_var,
                              void* context);

struct DrawKey {
    std::uint64_t seed = 0;
    std::uint64_t shot_id = 0;
    std::uint64_t window_index = 0;
    bool persistent = false;
    ReplayDraw replay = nullptr;
    void* replay_context = nullptr;
};

struct HistorySlot {
    double posterior = 0.0;
    double min_message = 0.0;
    double max_message = 0.0;
    bool real = false;
};

struct NodeState {
    double offset = 0.0;
    double gamma = 0.0;
    std::array<HistorySlot, 6> slots{};
    std::uint8_t filled = 0;
};

// Actual evaluated output units, alongside the virtual completed sweeps.
struct KernelCounters {
    std::uint64_t sweeps = 0;
    std::uint64_t c2v = 0;
    std::uint64_t v2c = 0;
    std::uint64_t marginal_updates = 0;
    std::uint64_t prior_pulses = 0;
    std::uint64_t relay_resets = 0;
    std::uint64_t real_history = 0;
    std::uint64_t padded_history = 0;
};

struct SignatureCache {
    std::vector<double> previous_v;
    std::vector<double> previous_c;
    std::vector<double> field;
    std::vector<std::uint8_t> target;
    bool valid = false;
};

struct KernelState {
    std::vector<double> v;
    std::vector<double> c;
    std::vector<double> marginal;
    std::vector<std::uint8_t> hard;
    std::vector<NodeState> node;
    std::uint64_t clock = 0;  // number of completed sweeps in this schedule
    KernelCounters counters;
    SignatureCache cache;
};

bool hard_bit(Family family, double marginal) noexcept;

// Initialize newly admitted/reset history at the completed clock. The caller
// can copy surviving edge and node fields after this call, then count padding
// only for nodes whose initialized history was actually retained.
void initialize(KernelState& state, const Graph& graph, Family family,
                std::uint64_t completed, const DrawKey& random);
void invalidate_cache(KernelState& state) noexcept;

// One coherent flooding sweep. Does not test parity or stop on convergence.
void sweep(KernelState& state, const Graph& graph, Family family,
           const std::vector<std::uint8_t>& syndrome, const DrawKey& random,
           bool active = false);

double uniform_draw(const DrawKey& key, DrawEvent event, std::uint64_t ordinal,
                    std::uint32_t global_var);
std::uint8_t prior_tilt_elapsed(std::uint64_t completed) noexcept;

struct NativeRelayResult {
    std::vector<std::uint8_t> hard;
    std::vector<double> posterior;
    std::uint64_t executed_sweeps = 0;
    bool converged = false;
};

// Fixed-graph whole-shot compatibility for source conformance only.
NativeRelayResult decode_native_relay(const Graph& graph, const std::vector<std::uint8_t>& syndrome,
                                      const DrawKey& random, std::uint64_t max_legs);

}  // namespace sliding
