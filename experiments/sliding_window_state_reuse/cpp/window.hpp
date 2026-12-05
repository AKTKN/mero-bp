#pragma once

#include "kernel.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace sliding {

enum class Mode : std::uint8_t {
    cold, messages, messages_global_clock, full_state, marginal_seed,
    boundary_reset, active
};

struct Topology {
    std::vector<std::uint32_t> row_ptr;
    std::vector<std::uint32_t> edge_var;
    std::vector<std::uint32_t> checks;  // full physical detector IDs
    std::vector<std::uint32_t> block;
    std::vector<double> prior;
    std::vector<std::uint64_t> observable;
    std::uint32_t observables;

    Topology(std::vector<std::uint32_t> offsets, std::vector<std::uint32_t> columns,
             std::vector<std::uint32_t> full_checks, std::vector<std::uint32_t> blocks,
             std::vector<double> llr, std::vector<std::uint64_t> logical, std::uint32_t nobs);
};

struct Window {
    Graph graph;
    std::vector<std::uint32_t> selected_rows;
    std::vector<std::uint32_t> edge_row;
    std::vector<std::uint32_t> commit_vars;
    std::vector<std::int64_t> old_rows, old_vars, old_edges;
    std::vector<std::uint8_t> structural_boundary;
    std::uint32_t retiring_checks = 0;
    std::uint32_t start = 0, right = 0, commit_blocks = 0;
};

class WindowPlan {
public:
    const std::shared_ptr<const Topology> topology;
    const std::uint32_t width, stride;
    const std::vector<Window> windows;
    WindowPlan(std::shared_ptr<const Topology> model, std::uint32_t width, std::uint32_t stride);

private:
    static std::vector<Window> prepare(const Topology& topology, std::uint32_t width, std::uint32_t stride);
};

struct WindowResult {
    std::uint32_t iterations, invalid_checks;
    bool full_success;
};

struct StreamState {
    std::shared_ptr<const WindowPlan> plan;
    Family family;
    Mode mode;
    std::uint32_t cap;
    std::uint64_t seed, shot_id;
    std::size_t next_window = 0;
    bool candidate_pending = false;
    std::vector<std::uint8_t> residual, changed_residual, correction;
    std::vector<bool> reset_history;
    KernelState kernel, spare;
    std::uint64_t predicted = 0;
    std::uint64_t invalid_commits = 0, invalid_checks = 0, copied_bytes = 0;
    std::uint32_t max_window_iterations = 0;
};

class Decoder {
public:
    const std::shared_ptr<const WindowPlan> plan;
    const Family family;
    const Mode mode;
    const std::uint32_t cap;
    const std::uint64_t seed;

    Decoder(std::shared_ptr<const WindowPlan> windows, Family family, Mode mode,
            std::uint32_t cap, std::uint64_t seed);
    StreamState start(std::uint64_t shot_id, bool correction = false) const;
    void restart(StreamState& state, std::uint64_t shot_id) const;
    WindowResult advance(StreamState& state, const std::uint8_t* detectors) const;
    void prepare_candidate(StreamState& state, const std::uint8_t* detectors) const;
    std::uint32_t commit_candidate(StreamState& state, const std::uint8_t* bits, std::size_t n) const;

private:
    void validate(const StreamState& state) const;
    std::uint32_t commit(StreamState& state, const Window& window) const;
    void open(StreamState& state, const Window& window, const std::uint8_t* detectors,
              const DrawKey& key) const;
};

// All bit and scalar fields use exact-width integer columns in the binding.
constexpr std::size_t shot_fields = 15;
constexpr std::size_t window_fields = 3;
void write_result(const StreamState& state, std::uint64_t* output);
std::size_t owned_work_bytes(const StreamState& state) noexcept;
std::size_t prepared_work_bytes(const WindowPlan& plan) noexcept;

} // namespace sliding
