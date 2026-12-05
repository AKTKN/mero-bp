#include "window.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace sliding {
namespace {

using Id = std::uint32_t;
constexpr auto absent = std::numeric_limits<Id>::max();

void require(bool valid, const char* message) {
    if (!valid) throw std::invalid_argument(message);
}

bool persistent(Mode mode) {
    return mode == Mode::messages_global_clock || mode == Mode::full_state ||
           mode == Mode::boundary_reset || mode == Mode::active;
}

bool retain_history(Mode mode) {
    return mode == Mode::full_state || mode == Mode::boundary_reset || mode == Mode::active;
}

bool parity(const Graph& graph, const std::vector<std::uint8_t>& hard, std::size_t row) {
    std::uint8_t bit = 0;
    for (auto e = graph.row_ptr[row]; e < graph.row_ptr[row + 1]; ++e) bit ^= hard[graph.edge_var[e]];
    return bit != 0;
}

bool matches(const Graph& graph, const KernelState& kernel, const std::vector<std::uint8_t>& target) {
    for (std::size_t row = 0; row < target.size(); ++row)
        if (parity(graph, kernel.hard, row) != (target[row] != 0)) return false;
    return true;
}

template <class T>
std::size_t bytes(const std::vector<T>& value) noexcept {
    return value.capacity() * sizeof(T);
}

std::size_t bytes(const std::vector<bool>& value) noexcept {
    return (value.capacity() + 7) / 8;
}

std::size_t kernel_bytes(const KernelState& s) noexcept {
    return bytes(s.v) + bytes(s.c) + bytes(s.marginal) + bytes(s.hard) + bytes(s.node) +
           bytes(s.cache.previous_v) + bytes(s.cache.previous_c) + bytes(s.cache.field) +
           bytes(s.cache.target);
}

} // namespace

Topology::Topology(std::vector<Id> offsets, std::vector<Id> columns,
                   std::vector<Id> full_checks, std::vector<Id> blocks,
                   std::vector<double> llr, std::vector<std::uint64_t> logical, Id nobs)
    : row_ptr(std::move(offsets)), edge_var(std::move(columns)), checks(std::move(full_checks)),
      block(std::move(blocks)), prior(std::move(llr)), observable(std::move(logical)),
      observables(nobs) {
    require(!block.empty() && row_ptr.size() == block.size() + 1 && checks.size() == block.size() &&
            row_ptr.front() == 0 && row_ptr.back() == edge_var.size(), "invalid detector CSR dimensions");
    require(observable.size() == prior.size() && nobs > 0 && nobs <= 64, "invalid observable dimensions");
    require(block.front() == 0 && block.back() < block.size(), "invalid semantic block range");
    require(std::is_sorted(checks.begin(), checks.end()) &&
            std::adjacent_find(checks.begin(), checks.end()) == checks.end(), "unordered detector identities");
    for (std::size_t r = 0; r < block.size(); ++r) {
        require(!r || (block[r] >= block[r - 1] && block[r] - block[r - 1] <= 1),
                "detector block metadata is not contiguous");
        require(row_ptr[r] <= row_ptr[r + 1] && row_ptr[r + 1] <= edge_var.size(), "invalid CSR offsets");
        for (auto e = row_ptr[r]; e < row_ptr[r + 1]; ++e)
            require(edge_var[e] < prior.size() && (e == row_ptr[r] || edge_var[e - 1] < edge_var[e]),
                    "detector row columns must be unique ordered IDs");
    }
    for (std::size_t i = 0; i < prior.size(); ++i)
        require(std::isfinite(prior[i]) && (nobs == 64 || observable[i] >> nobs == 0),
                "nonfinite prior or observable out of range");
}

WindowPlan::WindowPlan(std::shared_ptr<const Topology> model, Id w, Id f)
    : topology(std::move(model)), width(w), stride(f),
      windows(topology ? prepare(*topology, width, stride) : throw std::invalid_argument("missing topology")) {}

std::vector<Window> WindowPlan::prepare(const Topology& t, Id width, Id stride) {
    require(width && stride && stride <= width, "expected 1 <= stride <= width");
    const Id blocks = t.block.back() + 1;
    std::vector<Id> owner(t.prior.size(), absent), last(t.prior.size(), 0);
    for (std::size_t r = 0; r < t.block.size(); ++r) {
        for (auto e = t.row_ptr[r]; e < t.row_ptr[r + 1]; ++e) {
            auto v = t.edge_var[e];
            owner[v] = std::min(owner[v], t.block[r]);
            last[v] = t.block[r];
        }
    }
    if (width < blocks) {
        for (std::size_t v = 0; v < owner.size(); ++v)
            if (owner[v] != absent)
                require(width - stride >= last[v] - owner[v], "insufficient window observation buffer");
    }

    std::vector<Window> windows;
    std::vector<Id> previous_row(t.block.size(), absent), previous_var(t.prior.size(), absent),
                    previous_edge(t.edge_var.size(), absent);
    std::vector<std::uint8_t> committed(t.prior.size(), 0);
    std::vector<Id> local_var(t.prior.size(), absent);
    for (Id start = 0; start < blocks; start += stride) {
        const Id right = start + std::min(width, blocks - start) - 1;
        const bool terminal = right == blocks - 1;
        const Id finish = terminal ? blocks : start + stride;
        Window window;
        window.start = start;
        window.right = right;
        window.commit_blocks = finish - start;
        Graph& g = window.graph;
        std::fill(local_var.begin(), local_var.end(), absent);
        std::vector<Id> next_row(t.block.size(), absent), next_var(t.prior.size(), absent),
                        next_edge(t.edge_var.size(), absent);
        for (std::size_t v = 0; v < owner.size(); ++v) {
            if (owner[v] < start || owner[v] > right) continue;
            const Id local = static_cast<Id>(g.prior.size());
            g.global_vars.push_back(static_cast<Id>(v));
            g.prior.push_back(t.prior[v]);
            local_var[v] = next_var[v] = local;
            if (owner[v] < finish) {
                require(last[v] <= right && committed[v]++ == 0, "bad variable commit plan");
                window.commit_vars.push_back(local);
            }
            window.old_vars.push_back(previous_var[v] == absent ? -1 : static_cast<std::int64_t>(previous_var[v]));
        }
        std::vector<Id> degree(g.prior.size(), 0);
        g.row_ptr.push_back(0);
        for (std::size_t r = 0; r < t.block.size(); ++r) {
            if (t.block[r] < start || t.block[r] > right) continue;
            const Id row = static_cast<Id>(g.global_checks.size());
            g.global_checks.push_back(t.checks[r]);
            window.selected_rows.push_back(static_cast<Id>(r));
            window.old_rows.push_back(previous_row[r] == absent ? -1 : static_cast<std::int64_t>(previous_row[r]));
            next_row[r] = row;
            const bool retiring = t.block[r] < finish;
            window.retiring_checks += retiring;
            for (auto e = t.row_ptr[r]; e < t.row_ptr[r + 1]; ++e) {
                const Id global = t.edge_var[e];
                const Id var = local_var[global];
                if (var == absent) {
                    require(owner[global] < start, "window omitted a newly visible owner");
                    continue;
                }
                if (retiring) require(owner[global] < finish, "retiring check has uncommitted neighbors");
                next_edge[e] = static_cast<Id>(g.edge_var.size());
                g.edge_var.push_back(var);
                window.edge_row.push_back(row);
                window.old_edges.push_back(previous_edge[e] == absent ? -1 : static_cast<std::int64_t>(previous_edge[e]));
                ++degree[var];
            }
            g.row_ptr.push_back(static_cast<Id>(g.edge_var.size()));
        }
        g.var_ptr.push_back(0);
        for (const Id count : degree) g.var_ptr.push_back(g.var_ptr.back() + count);
        auto cursor = g.var_ptr;
        g.var_edges.resize(g.edge_var.size());
        for (Id e = 0; e < g.edge_var.size(); ++e) g.var_edges[cursor[g.edge_var[e]]++] = e;

        window.structural_boundary.assign(g.prior.size(), 0);
        if (!windows.empty()) {
            const Graph& old = windows.back().graph;
            for (std::size_t v = 0; v < g.prior.size(); ++v) {
                const auto old_v = window.old_vars[v];
                window.structural_boundary[v] = old_v < 0 ||
                    g.var_ptr[v + 1] - g.var_ptr[v] != old.var_ptr[old_v + 1] - old.var_ptr[old_v];
            }
            for (std::size_t r = 0; r < g.global_checks.size(); ++r) {
                const auto old_r = window.old_rows[r];
                const bool changed = old_r < 0 ||
                    g.row_ptr[r + 1] - g.row_ptr[r] != old.row_ptr[old_r + 1] - old.row_ptr[old_r];
                for (auto e = g.row_ptr[r]; e < g.row_ptr[r + 1]; ++e)
                    if (changed || window.old_edges[e] < 0) window.structural_boundary[g.edge_var[e]] = 1;
            }
        }
        windows.push_back(std::move(window));
        previous_row.swap(next_row);
        previous_var.swap(next_var);
        previous_edge.swap(next_edge);
        if (terminal) break;
    }
    for (std::size_t v = 0; v < owner.size(); ++v)
        require(committed[v] == (owner[v] != absent), "variable commit coverage is not exact");
    return windows;
}

Decoder::Decoder(std::shared_ptr<const WindowPlan> windows, Family f, Mode m, Id max, std::uint64_t salt)
    : plan(std::move(windows)), family(f), mode(m), cap(max), seed(salt) {
    require(plan && cap, "window plan and positive cap required");
}

StreamState Decoder::start(std::uint64_t shot_id, bool correction) const {
    StreamState state{};
    state.plan = plan;
    state.family = family;
    state.mode = mode;
    state.cap = cap;
    state.seed = seed;
    if (correction) state.correction.resize(plan->topology->prior.size());
    restart(state, shot_id);
    return state;
}

void Decoder::restart(StreamState& s, std::uint64_t shot_id) const {
    s.shot_id = shot_id;
    s.next_window = 0;
    s.candidate_pending = false;
    s.kernel.counters = {};
    s.invalid_commits = s.invalid_checks = s.copied_bytes = s.predicted = 0;
    s.max_window_iterations = 0;
    std::fill(s.correction.begin(), s.correction.end(), 0);
    // Empty detector columns are fixed to the physical prior mode.
    const auto& t = *plan->topology;
    for (const auto v : t.prior) if (v < 0) {
        std::vector<std::uint8_t> informed(t.prior.size(), 0);
        for (auto j : t.edge_var) informed[j] = 1;
        for (std::size_t i = 0; i < informed.size(); ++i) {
            if (!informed[i] && t.prior[i] < 0) {
                s.predicted ^= t.observable[i];
                if (!s.correction.empty()) s.correction[i] = 1;
            }
        }
        break;
    }
}

void Decoder::open(StreamState& s, const Window& w, const std::uint8_t* detectors, const DrawKey& key) const {
    const auto& g = w.graph;
    const bool shifted = s.next_window != 0;
    const auto clock = shifted && key.persistent ? s.kernel.clock : 0;
    s.spare.counters = s.kernel.counters;
    initialize(s.spare, g, family, clock, key);
    if (shifted && mode != Mode::cold && mode != Mode::marginal_seed) {
        for (std::size_t e = 0; e < w.old_edges.size(); ++e) {
            const auto old = w.old_edges[e];
            if (old < 0) continue;
            s.spare.v[e] = s.kernel.v[old];
            s.spare.c[e] = s.kernel.c[old];
            s.copied_bytes += 2 * sizeof(double);
        }
    }
    if (shifted && mode == Mode::marginal_seed) {
        for (std::size_t e = 0; e < g.edge_var.size(); ++e) {
            const auto old = w.old_vars[g.edge_var[e]];
            if (old >= 0) {
                s.spare.v[e] = s.kernel.marginal[old];
                s.copied_bytes += sizeof(double);
            }
        }
    }
    if (shifted && mode == Mode::boundary_reset && family != Family::min_sum) {
        s.reset_history.assign(w.structural_boundary.begin(), w.structural_boundary.end());
        for (std::size_t r = 0; r < w.old_rows.size(); ++r) {
            const auto old = w.old_rows[r];
            if (old < 0 || !s.changed_residual[old]) continue;
            for (auto e = g.row_ptr[r]; e < g.row_ptr[r + 1]; ++e) s.reset_history[g.edge_var[e]] = true;
        }
    }
    if (family != Family::min_sum && !s.spare.node.empty()) {
        for (std::size_t v = 0; v < g.prior.size(); ++v) {
            const auto old = w.old_vars[v];
            if (shifted && retain_history(mode) && old >= 0 &&
                (mode != Mode::boundary_reset || !s.reset_history[v])) {
                s.spare.marginal[v] = s.kernel.marginal[old];
                s.spare.node[v] = s.kernel.node[old];
                s.copied_bytes += sizeof(double) + sizeof(NodeState);
            } else if (family == Family::prior_tilt) {
                s.spare.counters.padded_history += s.spare.node[v].filled;
            }
        }
    }
    // All committed supports were observed in the previous window. No commit
    // can have changed a newly admitted raw bit. Retained rows are a suffix.
    std::size_t r = 0;
    if (shifted) {
        for (; r < w.old_rows.size() && w.old_rows[r] >= 0; ++r) {
            require(static_cast<std::size_t>(w.old_rows[r]) >= r, "invalid overlap row mapping");
            s.residual[r] = s.residual[w.old_rows[r]];
        }
    }
    s.residual.resize(w.selected_rows.size());
    for (; r < w.selected_rows.size(); ++r) {
        const auto bit = detectors[w.selected_rows[r]];
        require(bit <= 1, "detector input must be binary");
        s.residual[r] = bit;
    }
    s.kernel.v.swap(s.spare.v);
    s.kernel.c.swap(s.spare.c);
    s.kernel.marginal.swap(s.spare.marginal);
    s.kernel.hard.swap(s.spare.hard);
    s.kernel.node.swap(s.spare.node);
    s.kernel.clock = s.spare.clock;
    s.kernel.counters = s.spare.counters;
    invalidate_cache(s.kernel);
}

void Decoder::validate(const StreamState& s) const {
    require(s.plan == plan && s.family == family && s.mode == mode && s.seed == seed &&
            s.cap == cap && s.next_window < plan->windows.size(), "invalid or completed stream snapshot");
}

void Decoder::prepare_candidate(StreamState& s, const std::uint8_t* detectors) const {
    validate(s);
    require(mode == Mode::cold && !s.candidate_pending, "candidate oracle requires a new cold window");
    const DrawKey key{seed, s.shot_id, s.next_window, false};
    open(s, plan->windows[s.next_window], detectors, key);
    s.candidate_pending = true;
}

std::uint32_t Decoder::commit_candidate(StreamState& s, const std::uint8_t* bits, std::size_t n) const {
    validate(s);
    require(s.candidate_pending && n == s.kernel.hard.size(), "invalid pending candidate");
    require(!n || std::all_of(bits, bits + n, [](auto b) { return b <= 1; }), "candidate must be binary");
    if (n) std::copy_n(bits, n, s.kernel.hard.begin());
    s.candidate_pending = false;
    return commit(s, plan->windows[s.next_window]);
}

WindowResult Decoder::advance(StreamState& s, const std::uint8_t* detectors) const {
    validate(s);
    require(!s.candidate_pending, "a candidate oracle window is active");
    const auto& w = plan->windows[s.next_window];
    const DrawKey key{seed, s.shot_id, s.next_window, family != Family::min_sum && persistent(mode)};
    open(s, w, detectors, key);
    std::uint32_t count = 0;
    bool success = false;
    do {
        sweep(s.kernel, w.graph, family, s.residual, key, mode == Mode::active);
        ++count;
        success = matches(w.graph, s.kernel, s.residual);
    } while (!success && count < cap);
    s.max_window_iterations = std::max(s.max_window_iterations, count);
    return {count, commit(s, w), success};
}

std::uint32_t Decoder::commit(StreamState& s, const Window& w) const {
    s.changed_residual.assign(w.graph.global_checks.size(), 0);
    for (const auto v : w.commit_vars) {
        if (!s.kernel.hard[v]) continue;
        const auto global = w.graph.global_vars[v];
        if (!s.correction.empty()) s.correction[global] = 1;
        s.predicted ^= plan->topology->observable[global];
        for (auto j = w.graph.var_ptr[v]; j < w.graph.var_ptr[v + 1]; ++j) {
            const auto row = w.edge_row[w.graph.var_edges[j]];
            s.residual[row] ^= 1;
            s.changed_residual[row] ^= 1;
        }
    }
    std::uint32_t invalid = 0;
    for (Id r = 0; r < w.retiring_checks; ++r) invalid += s.residual[r];
    s.invalid_checks += invalid;
    s.invalid_commits += invalid != 0;
    ++s.next_window;
    return invalid;
}

void write_result(const StreamState& s, std::uint64_t* out) {
    const auto& c = s.kernel.counters;
    const std::array<std::uint64_t, shot_fields> values{
        s.predicted, s.invalid_commits, s.invalid_checks, c.sweeps, s.max_window_iterations,
        c.c2v, c.v2c, c.prior_pulses, c.relay_resets, c.real_history, c.padded_history,
        c.marginal_updates, s.copied_bytes, s.next_window, s.plan->topology->block.size()
    };
    std::copy(values.begin(), values.end(), out);
}

std::size_t owned_work_bytes(const StreamState& s) noexcept {
    return bytes(s.residual) + bytes(s.changed_residual) + bytes(s.reset_history) +
           bytes(s.correction) + kernel_bytes(s.kernel) + kernel_bytes(s.spare);
}

std::size_t prepared_work_bytes(const WindowPlan& p) noexcept {
    const auto& t = *p.topology;
    auto total = bytes(t.row_ptr) + bytes(t.edge_var) + bytes(t.checks) + bytes(t.block) +
                 bytes(t.prior) + bytes(t.observable) + bytes(p.windows);
    for (const auto& w : p.windows) {
        const auto& g = w.graph;
        total += bytes(g.row_ptr) + bytes(g.edge_var) + bytes(g.var_ptr) + bytes(g.var_edges) +
                 bytes(g.global_checks) + bytes(g.global_vars) + bytes(g.prior) + bytes(w.selected_rows) +
                 bytes(w.edge_row) + bytes(w.commit_vars) + bytes(w.old_rows) + bytes(w.old_vars) +
                 bytes(w.old_edges) + bytes(w.structural_boundary);
    }
    return total;
}

} // namespace sliding
