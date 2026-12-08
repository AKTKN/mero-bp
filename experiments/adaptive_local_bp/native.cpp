#include "mero/check_update.hpp"
#include "mero/graph.hpp"
#include "mero/hard_decision.hpp"
#include "mero/rng.hpp"

#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <vector>

namespace py = pybind11;

namespace {

using Bit = std::uint8_t;
using Check = std::uint32_t;
using Count = std::uint64_t;
template <class T>
using Array = py::array_t<T, py::array::c_style>;

constexpr unsigned warmup = 60;
constexpr unsigned stage_length = 20;
constexpr unsigned hybrid_switch = 120;
constexpr unsigned maximum = 600;
constexpr unsigned window = 6;
constexpr int arm_count = 13;
constexpr double degree_one_message = 128.0;
constexpr double maximum_gamma = 0.66;
constexpr std::size_t no_color = std::numeric_limits<std::size_t>::max();
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);

enum class Schedule { flooding, global_layered, global_serial, local_layered, local_serial };

Schedule schedule_for(int arm, unsigned sweep) {
    if (sweep <= warmup) return Schedule::flooding;
    if (arm == 12 || arm % 6 == 5)
        return sweep <= hybrid_switch ? Schedule::local_layered : Schedule::local_serial;
    constexpr std::array ordinary{Schedule::flooding, Schedule::global_layered, Schedule::global_serial,
                                  Schedule::local_layered, Schedule::local_serial};
    return ordinary[arm % 6];
}

bool local(Schedule schedule) {
    return schedule == Schedule::local_layered || schedule == Schedule::local_serial;
}

template <class T>
std::vector<T> as_vector(const Array<T>& value) {
    if (value.ndim() != 1) throw std::invalid_argument("expected a one-dimensional array");
    if (value.size() == 0) return {};
    return {value.data(), value.data() + value.size()};
}

template <class T>
std::size_t capacity_bytes(const std::vector<T>& buffer) {
    return buffer.capacity() * sizeof(T);
}

std::size_t layer_bytes(const std::vector<std::vector<Check>>& layers) {
    auto bytes = capacity_bytes(layers);
    for (const auto& layer : layers) bytes += capacity_bytes(layer);
    return bytes;
}

mero::Graph make_graph(const Array<std::int64_t>& rows, const Array<std::int64_t>& columns,
                       std::size_t variables) {
    const auto supplied_rows = as_vector(rows);
    const auto supplied_columns = as_vector(columns);
    if (supplied_rows.size() < 2 || variables == 0 ||
        variables >= std::numeric_limits<Check>::max() ||
        supplied_rows.size() > std::numeric_limits<Check>::max()) {
        throw std::invalid_argument("expected canonical CSR with a nonempty variable and check set");
    }
    std::vector<Count> offsets;
    offsets.reserve(supplied_rows.size());
    for (const auto offset : supplied_rows) {
        if (offset < 0) throw std::invalid_argument("negative CSR row offset");
        offsets.push_back(static_cast<Count>(offset));
    }
    std::vector<Check> indices;
    indices.reserve(supplied_columns.size());
    for (const auto column : supplied_columns) {
        if (column < 0 || static_cast<Count>(column) >= variables)
            throw std::invalid_argument("CSR column out of bounds");
        indices.push_back(static_cast<Check>(column));
    }
    const Count empty = 0;
    return mero::Graph({offsets.size() - 1, variables, offsets.data(), indices.data(), indices.size()},
                       {0, variables, &empty, nullptr, 0});
}

std::vector<std::vector<Check>> color_checks(const mero::Graph& graph) {
    const auto& rows = graph.check_offsets();
    const auto& columns = graph.edge_variables();
    const auto& starts = graph.variable_offsets();
    const auto& edges = graph.variable_edges();
    std::vector<Check> edge_check(graph.num_edges());
    for (Check row = 0; row < graph.num_checks(); ++row)
        std::fill(edge_check.begin() + rows[row], edge_check.begin() + rows[row + 1], row);

    std::vector<std::vector<Check>> result;
    std::vector<std::size_t> colors(graph.num_checks(), no_color);
    std::vector<Check> busy(graph.num_checks(), std::numeric_limits<Check>::max());
    for (Check row = 0; row < graph.num_checks(); ++row) {
        for (auto edge = rows[row]; edge < rows[row + 1]; ++edge) {
            const auto var = columns[edge];
            for (auto position = starts[var]; position < starts[var + 1]; ++position) {
                const auto neighbor = edge_check[edges[position]];
                if (colors[neighbor] != no_color) busy[colors[neighbor]] = row;
            }
        }
        std::size_t color = 0;
        while (busy[color] == row) ++color;
        if (color == result.size()) result.emplace_back();
        colors[row] = color;
        result[color].push_back(row);
    }
    return result;
}

std::size_t max_check_degree(const mero::Graph& graph) {
    std::size_t degree = 0;
    const auto& rows = graph.check_offsets();
    for (std::size_t i = 1; i < rows.size(); ++i)
        degree = std::max(degree, static_cast<std::size_t>(rows[i] - rows[i - 1]));
    return degree;
}

Count cpu_now_ns() {
#ifdef CLOCK_THREAD_CPUTIME_ID
    timespec value{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &value) != 0)
        throw std::runtime_error("thread CPU clock failed");
    return static_cast<Count>(value.tv_sec) * 1000000000 + static_cast<Count>(value.tv_nsec);
#else
    return static_cast<Count>(std::clock() * (1000000000.0 / CLOCKS_PER_SEC));
#endif
}

void shuffle(std::vector<Check>& values, Count seed, unsigned sweep) {
    // One unbiased Fisher–Yates stream per shot, order type, and sweep.
    auto state = mero::mix(seed ^ mero::mix(sweep));
    for (std::size_t i = values.size(); i > 1; --i) {
        const auto bound = static_cast<Count>(i);
        const auto reject_below = (Count{0} - bound) % bound;
        Count sample;
        do {
            state += UINT64_C(0x9e3779b97f4a7c15);
            sample = mero::mix(state);
        } while (sample < reject_below);
        std::swap(values[i - 1], values[sample % bound]);
    }
}

struct Seeds {
    Count memory, layer, serial;
};

struct State {
    std::vector<double> c2v, q, r, bias, gamma, history;
    std::vector<Bit> ever, correction;
    unsigned sweeps = 0;
    Count depth = 0;
    std::size_t error_prone_variables = 0;
    bool converged = false;

    State(std::size_t variables, std::size_t edges)
        : c2v(edges), q(variables), r(variables), bias(variables), gamma(variables),
          history(window * variables), ever(variables), correction(variables) {}

    std::size_t memory_bytes() const {
        return capacity_bytes(c2v) + capacity_bytes(q) + capacity_bytes(r) + capacity_bytes(bias)
             + capacity_bytes(gamma) + capacity_bytes(history) + capacity_bytes(ever)
             + capacity_bytes(correction);
    }
};

struct Stage {
    unsigned sweep;
    std::size_t error_prone_variables, active_checks, new_error_prone_variables, new_active_checks;
    std::size_t nonempty_layers, max_checks_per_layer;
};

struct Observation {
    bool stages = false;
    bool timed = false;
    Count schedule_cpu_ns = 0;
    std::vector<Stage> boundaries;
};

struct TraceSweep {
    unsigned sweep = 0;
    std::vector<double> c2v, q, r, bias, gamma;
    std::vector<Bit> ever;
    std::vector<Check> active;
    std::vector<std::vector<Check>> groups;
    Count depth = 0;
    bool converged = false;
};

struct Result {
    std::vector<Bit> correction;
    bool converged;
    unsigned sweeps;
    Count depth;
    Observation observed;
};

class Decoder {
public:
    Decoder(const Array<std::int64_t>& row_ptr, const Array<std::int64_t>& col_idx,
            const Array<double>& priors, unsigned max_sweeps)
        : prior_(as_vector(priors)), graph_(make_graph(row_ptr, col_idx, prior_.size())),
          limit_(max_sweeps), layers_(color_checks(graph_)), all_checks_(graph_.num_checks()),
          all_colors_(layers_.size()), live_(prior_.size(), graph_.num_edges()),
          prefix_(prior_.size(), graph_.num_edges()), next_c2v_(graph_.num_edges()),
          cavity_(max_check_degree(graph_)), active_mask_(graph_.num_checks()),
          local_layers_(layers_.size()) {
        if (limit_ == 0 || limit_ > maximum) throw std::invalid_argument("max_sweeps must lie in [1, 600]");
        for (const auto prior : prior_) {
            if (!std::isfinite(prior) || prior <= 0)
                throw std::invalid_argument("priors must be finite and positive LLRs");
        }
        std::iota(all_checks_.begin(), all_checks_.end(), Check{0});
        std::iota(all_colors_.begin(), all_colors_.end(), Check{0});
        order_.reserve(graph_.num_checks());
        active_.reserve(graph_.num_checks());
        inactive_.reserve(graph_.num_checks());
        nonempty_colors_.reserve(layers_.size());
        for (std::size_t i = 0; i < layers_.size(); ++i) local_layers_[i].reserve(layers_[i].size());
    }

    py::tuple decode(const Array<Bit>& syndrome, Count memory_seed, Count layer_seed,
                     Count serial_seed, int arm, bool diagnostics, bool timing);
    py::list decode_group(const Array<Bit>& syndrome, Count memory_seed, Count layer_seed,
                          Count serial_seed, bool diagnostics);
    py::list trace(const Array<Bit>& syndrome, Count memory_seed, Count layer_seed,
                   Count serial_seed, int arm, unsigned sweeps,
                   const std::optional<std::vector<double>>& gamma_override);

    std::size_t workspace_bytes() const {
        return graph_.memory_bytes() + capacity_bytes(prior_) + layer_bytes(layers_)
             + capacity_bytes(all_checks_) + capacity_bytes(all_colors_)
             + live_.memory_bytes() + prefix_.memory_bytes() + capacity_bytes(next_c2v_)
             + capacity_bytes(cavity_) + capacity_bytes(active_mask_) + capacity_bytes(active_)
             + capacity_bytes(inactive_) + capacity_bytes(order_) + capacity_bytes(nonempty_colors_)
             + layer_bytes(local_layers_);
    }

    const std::vector<std::vector<Check>>& check_layers() const { return layers_; }

private:
    const Bit* validate_syndrome(const Array<Bit>& syndrome) const;
    static void validate_arm(int arm) {
        if (arm < 0 || arm >= arm_count) throw std::invalid_argument("arm must lie in [0, 12]");
    }
    void reset(State& state, bool memory, Count seed,
               const std::vector<double>* gamma_override = nullptr);
    void run(State& state, const Bit* syndrome, Seeds seeds, int arm, unsigned stop,
             Observation& observed, std::vector<TraceSweep>* traces = nullptr);
    void begin_stage(const State& state, Schedule schedule, unsigned sweep, Observation& observed);
    void update_memory(State& state, int arm, unsigned sweep);
    void observe_belief(State& state, unsigned sweep);
    void converge(State& state, const Bit* syndrome);
    void calculate_check(const State& state, const Bit* syndrome, Check row);
    void commit_check(State& state, Check row);
    void flood(State& state, const Bit* syndrome);
    void flood_subset(State& state, const Bit* syndrome);
    void update_checks(State& state, const Bit* syndrome, Schedule schedule, Seeds seeds,
                       unsigned sweep, Observation& observed, TraceSweep* trace_sweep);
    void permute(const std::vector<Check>& input, Count seed, unsigned sweep, Observation& observed);

    const std::vector<double> prior_;
    const mero::Graph graph_;
    const unsigned limit_;
    const std::vector<std::vector<Check>> layers_;
    std::vector<Check> all_checks_, all_colors_;
    State live_, prefix_;
    std::vector<double> next_c2v_, cavity_;
    std::vector<Bit> active_mask_;
    std::vector<Check> active_, inactive_, order_, nonempty_colors_;
    std::vector<std::vector<Check>> local_layers_;
    std::mutex mutex_;
};

const Bit* Decoder::validate_syndrome(const Array<Bit>& syndrome) const {
    if (syndrome.ndim() != 1 || static_cast<std::size_t>(syndrome.size()) != graph_.num_checks())
        throw std::invalid_argument("syndrome length does not match H");
    const auto* data = syndrome.data();
    for (std::size_t row = 0; row < graph_.num_checks(); ++row) {
        if (data[row] > 1) throw std::invalid_argument("syndrome must be binary");
    }
    return data;
}

void Decoder::reset(State& state, bool memory, Count seed, const std::vector<double>* gamma_override) {
    std::fill(state.c2v.begin(), state.c2v.end(), 0.0);
    std::fill(state.q.begin(), state.q.end(), 0.0);
    std::fill(state.bias.begin(), state.bias.end(), 0.0);
    std::fill(state.ever.begin(), state.ever.end(), Bit{0});
    state.r = prior_;
    state.sweeps = 0;
    state.depth = 0;
    state.error_prone_variables = 0;
    state.converged = false;
    if (gamma_override) {
        state.gamma = *gamma_override;
    } else if (memory) {
        const auto shot_key = mero::mix(seed ^ UINT64_C(0x50444d2d47414d4d));
        for (std::size_t i = 0; i < prior_.size(); ++i) {
            state.gamma[i] = maximum_gamma * mero::keyed_uniform(
                mero::make_node_key(shot_key, static_cast<Check>(i)), 0);
        }
    } else {
        std::fill(state.gamma.begin(), state.gamma.end(), 0.0);
    }
}

void Decoder::update_memory(State& state, int arm, unsigned sweep) {
    const bool memory = arm >= 6 && (arm != 12 || sweep <= warmup);
    if (arm == 12 && sweep == warmup + 1) {
        std::fill(state.gamma.begin(), state.gamma.end(), 0.0);
    }
    for (std::size_t i = 0; i < prior_.size(); ++i) {
        const auto bias = memory && state.gamma[i] != 0 ? state.gamma[i] * (state.r[i] - prior_[i]) : 0.0;
        state.bias[i] = bias;
        state.r[i] = (prior_[i] + state.q[i]) + bias;
        if (!std::isfinite(state.r[i]) || !std::isfinite(bias))
            throw std::overflow_error("nonfinite adaptive-local memory update");
    }
}

void Decoder::observe_belief(State& state, unsigned sweep) {
    const auto n = prior_.size();
    const unsigned slot = (sweep - 1) % window;
    auto* history = state.history.data();
    auto* latest = history + slot * n;
    if (sweep < window) {
        for (std::size_t i = 0; i < n; ++i) latest[i] = prior_[i] + state.q[i];
        return;
    }
    // Re-sum six stored values in chronological order. This avoids subtraction
    // drift in the mean near the irreversible error-prone threshold.
    std::array<const double*, window - 1> previous{};
    for (std::size_t offset = 0; offset < previous.size(); ++offset)
        previous[offset] = history + ((slot + 1 + offset) % window) * n;
    for (std::size_t i = 0; i < n; ++i) {
        const auto base = prior_[i] + state.q[i];
        latest[i] = base;
        if (state.ever[i]) continue;
        double total = 0.0;
        for (const auto* old : previous) total += old[i];
        total += base;
        if (total / window < 0.5 * prior_[i]) {
            state.ever[i] = 1;
            ++state.error_prone_variables;
        }
    }
}

void Decoder::converge(State& state, const Bit* syndrome) {
    // Match the prior BB144 experiment's strict hard decision at zero.
    for (std::size_t i = 0; i < prior_.size(); ++i) state.correction[i] = state.r[i] < 0.0;
    state.converged = mero::syndrome_matches(graph_, state.correction.data(), syndrome);
}

void Decoder::begin_stage(const State& state, Schedule schedule, unsigned sweep, Observation& observed) {
    const auto begin = observed.timed ? cpu_now_ns() : 0;
    active_.clear();
    inactive_.clear();
    nonempty_colors_.clear();
    const auto& rows = graph_.check_offsets();
    const auto& columns = graph_.edge_variables();
    for (Check row = 0; row < graph_.num_checks(); ++row) {
        const auto first = columns.begin() + rows[row];
        const auto last = columns.begin() + rows[row + 1];
        const bool active = std::any_of(first, last, [&](Check column) { return state.ever[column] != 0; });
        active_mask_[row] = active;
        (active ? active_ : inactive_).push_back(row);
    }

    std::size_t maximum_layer_size = 0;
    if (schedule == Schedule::local_layered || observed.stages) {
        for (Check color : all_colors_) {
            auto& selected = local_layers_[color];
            selected.clear();
            for (const auto row : layers_[color])
                if (active_mask_[row]) selected.push_back(row);
            if (!selected.empty()) nonempty_colors_.push_back(color);
            maximum_layer_size = std::max(maximum_layer_size, selected.size());
        }
    }
    if (observed.timed) observed.schedule_cpu_ns += cpu_now_ns() - begin;
    if (observed.stages) {
        const auto& previous = observed.boundaries;
        const auto previous_variables = previous.empty() ? 0 : previous.back().error_prone_variables;
        const auto previous_checks = previous.empty() ? 0 : previous.back().active_checks;
        observed.boundaries.push_back({sweep, state.error_prone_variables, active_.size(),
                                      state.error_prone_variables - previous_variables,
                                      active_.size() - previous_checks, nonempty_colors_.size(),
                                      maximum_layer_size});
    }
}

void Decoder::calculate_check(const State& state, const Bit* syndrome, Check row) {
    const auto& rows = graph_.check_offsets();
    const auto& columns = graph_.edge_variables();
    const auto start = rows[row], end = rows[row + 1];
    for (auto edge = start; edge < end; ++edge) {
        const auto message = state.r[columns[edge]] - state.c2v[edge];
        if (!std::isfinite(message)) throw std::overflow_error("nonfinite adaptive-local cavity");
        cavity_[edge - start] = message;
    }
    if (start != end) {
        mero::check_update_row(cavity_.data(), end - start, syndrome[row],
                               degree_one_message, next_c2v_.data() + start);
    }
}

void Decoder::commit_check(State& state, Check row) {
    const auto& rows = graph_.check_offsets();
    const auto& columns = graph_.edge_variables();
    for (auto edge = rows[row]; edge < rows[row + 1]; ++edge) {
        const auto var = columns[edge];
        const auto message = next_c2v_[edge];
        const auto delta = message - state.c2v[edge];
        state.q[var] += delta;
        state.r[var] += delta;
        if (!std::isfinite(state.q[var]) || !std::isfinite(state.r[var]))
            throw std::overflow_error("nonfinite adaptive-local message update");
        state.c2v[edge] = message;
    }
}

void Decoder::flood(State& state, const Bit* syndrome) {
    for (const auto row : all_checks_) calculate_check(state, syndrome, row);
    state.c2v.swap(next_c2v_);
    const auto& starts = graph_.variable_offsets();
    const auto& edges = graph_.variable_edges();
    for (std::size_t i = 0; i < prior_.size(); ++i) {
        double incoming = 0;
        for (auto position = starts[i]; position < starts[i + 1]; ++position)
            incoming += state.c2v[edges[position]];
        state.q[i] = incoming;
        state.r[i] = (prior_[i] + incoming) + state.bias[i];
        if (!std::isfinite(state.r[i])) throw std::overflow_error("nonfinite adaptive-local flooding update");
    }
}

void Decoder::flood_subset(State& state, const Bit* syndrome) {
    if (inactive_.size() == all_checks_.size()) {
        flood(state, syndrome);
    } else {
        for (const auto row : inactive_) calculate_check(state, syndrome, row);
        for (const auto row : inactive_) commit_check(state, row);
    }
}

void Decoder::permute(const std::vector<Check>& input, Count seed, unsigned sweep, Observation& observed) {
    const auto begin = observed.timed ? cpu_now_ns() : 0;
    order_ = input;
    shuffle(order_, seed, sweep);
    if (observed.timed) observed.schedule_cpu_ns += cpu_now_ns() - begin;
}

void Decoder::update_checks(State& state, const Bit* syndrome, Schedule schedule, Seeds seeds,
                            unsigned sweep, Observation& observed, TraceSweep* trace_sweep) {
    if (schedule == Schedule::flooding) {
        flood(state, syndrome);
        ++state.depth;
        if (trace_sweep) trace_sweep->groups.push_back(all_checks_);
        return;
    }

    const bool use_local = local(schedule);
    const bool layered = schedule == Schedule::global_layered || schedule == Schedule::local_layered;
    if (use_local && !inactive_.empty()) {
        flood_subset(state, syndrome);
        ++state.depth;
        if (trace_sweep) trace_sweep->groups.push_back(inactive_);
    }

    if (layered) {
        permute(use_local ? nonempty_colors_ : all_colors_, seeds.layer, sweep, observed);
        for (const auto color : order_) {
            const auto& checks = use_local ? local_layers_[color] : layers_[color];
            // These checks share no variable; sequential commits give the same
            // result as computing all checks from the layer's starting state.
            for (const auto row : checks) {
                calculate_check(state, syndrome, row);
                commit_check(state, row);
            }
            if (trace_sweep) trace_sweep->groups.push_back(checks);
        }
    } else {
        permute(use_local ? active_ : all_checks_, seeds.serial, sweep, observed);
        for (const auto row : order_) {
            calculate_check(state, syndrome, row);
            commit_check(state, row);
            if (trace_sweep) trace_sweep->groups.push_back({row});
        }
    }
    state.depth += order_.size();
}

void Decoder::run(State& state, const Bit* syndrome, Seeds seeds, int arm, unsigned stop,
                  Observation& observed, std::vector<TraceSweep>* traces) {
    for (unsigned sweep = state.sweeps + 1; sweep <= stop; ++sweep) {
        const auto schedule = schedule_for(arm, sweep);
        if (local(schedule) && (sweep - warmup - 1) % stage_length == 0)
            begin_stage(state, schedule, sweep, observed);
        TraceSweep* snapshot = nullptr;
        if (traces) {
            traces->emplace_back();
            snapshot = &traces->back();
        }

        update_memory(state, arm, sweep);
        update_checks(state, syndrome, schedule, seeds, sweep, observed, snapshot);
        observe_belief(state, sweep);
        converge(state, syndrome);
        state.sweeps = sweep;
        if (snapshot) {
            snapshot->sweep = sweep;
            snapshot->c2v = state.c2v;
            snapshot->q = state.q;
            snapshot->r = state.r;
            snapshot->bias = state.bias;
            snapshot->gamma = state.gamma;
            snapshot->ever = state.ever;
            if (local(schedule)) snapshot->active = active_;
            snapshot->depth = state.depth;
            snapshot->converged = state.converged;
        } else if (state.converged) {
            break;
        }
    }
}

Result collect(const State& state, Observation observed) {
    return {state.correction, state.converged, state.sweeps, state.depth, std::move(observed)};
}

py::tuple result_tuple(Result result) {
    py::array_t<Bit> correction(result.correction.size());
    std::copy(result.correction.begin(), result.correction.end(), correction.mutable_data());
    correction.attr("setflags")(false);
    py::dict info;
    if (result.observed.stages) {
        py::list boundaries;
        for (const auto& stage : result.observed.boundaries) {
            py::dict values;
            values["sweep"] = stage.sweep;
            values["error_prone_variables"] = stage.error_prone_variables;
            values["active_checks"] = stage.active_checks;
            values["new_error_prone_variables"] = stage.new_error_prone_variables;
            values["new_active_checks"] = stage.new_active_checks;
            values["nonempty_layers"] = stage.nonempty_layers;
            values["max_checks_per_layer"] = stage.max_checks_per_layer;
            boundaries.append(std::move(values));
        }
        info["stages"] = std::move(boundaries);
    }
    if (result.observed.timed) info["schedule_cpu_ns"] = result.observed.schedule_cpu_ns;
    return py::make_tuple(std::move(correction), result.converged, result.sweeps, result.depth,
                          std::move(info));
}

py::tuple Decoder::decode(const Array<Bit>& syndrome, Count memory_seed, Count layer_seed,
                          Count serial_seed, int arm, bool diagnostics, bool timing) {
    const auto* target = validate_syndrome(syndrome);
    validate_arm(arm);
    Result result;
    {
        const py::gil_scoped_release release;
        const std::lock_guard lock(mutex_);
        reset(live_, arm >= 6, memory_seed);
        Observation observed;
        observed.stages = diagnostics;
        observed.timed = timing;
        run(live_, target, {memory_seed, layer_seed, serial_seed}, arm, limit_, observed);
        result = collect(live_, std::move(observed));
    }
    return result_tuple(std::move(result));
}

py::list Decoder::decode_group(const Array<Bit>& syndrome, Count memory_seed, Count layer_seed,
                               Count serial_seed, bool diagnostics) {
    const auto* target = validate_syndrome(syndrome);
    const Seeds seeds{memory_seed, layer_seed, serial_seed};
    constexpr std::array<int, 3> family_offsets{0, 6, arm_count};
    std::vector<Result> results;
    results.reserve(arm_count);
    std::array<std::size_t, arm_count> indexes{};
    {
        const py::gil_scoped_release release;
        const std::lock_guard lock(mutex_);
        for (std::size_t family = 0; family + 1 < family_offsets.size(); ++family) {
            const auto first = family_offsets[family], last = family_offsets[family + 1];
            reset(prefix_, first >= 6, memory_seed);
            Observation prefix_observed;
            prefix_observed.stages = diagnostics;
            run(prefix_, target, seeds, first, std::min(limit_, warmup), prefix_observed);
            if (prefix_.converged || limit_ <= warmup) {
                const auto index = results.size();
                results.push_back(collect(prefix_, std::move(prefix_observed)));
                for (auto arm = first; arm < last; ++arm) indexes[arm] = index;
                continue;
            }
            for (auto arm = first; arm < last; ++arm) {
                live_ = prefix_;
                Observation observed;
                observed.stages = diagnostics;
                run(live_, target, seeds, arm, limit_, observed);
                indexes[arm] = results.size();
                results.push_back(collect(live_, std::move(observed)));
            }
        }
    }
    std::vector<py::tuple> converted;
    converted.reserve(results.size());
    for (auto& result : results) converted.push_back(result_tuple(std::move(result)));
    py::list output;
    for (const auto index : indexes) output.append(converted[index]);
    return output;
}

py::list Decoder::trace(const Array<Bit>& syndrome, Count memory_seed, Count layer_seed,
                        Count serial_seed, int arm, unsigned sweeps,
                        const std::optional<std::vector<double>>& gamma_override) {
    const auto* target = validate_syndrome(syndrome);
    validate_arm(arm);
    if (sweeps == 0 || sweeps > limit_) throw std::invalid_argument("invalid trace sweep count");
    constexpr std::size_t trace_budget = 64 * 1024 * 1024;
    const auto trace_bytes_per_sweep = (graph_.num_edges() + 4 * prior_.size()) * sizeof(double)
        + 48 * graph_.num_checks() + prior_.size();
    if (trace_bytes_per_sweep > trace_budget / sweeps)
        throw std::invalid_argument("trace exceeds the test-only storage bound");
    if (gamma_override) {
        if (arm < 6 || gamma_override->size() != prior_.size() ||
            !std::all_of(gamma_override->begin(), gamma_override->end(), [](double gamma) {
                return std::isfinite(gamma) && gamma >= 0.0 && gamma < maximum_gamma;
            })) {
            throw std::invalid_argument("gamma_override requires a PDM arm and N values in [0, 0.66)");
        }
    }

    std::vector<TraceSweep> observed;
    observed.reserve(sweeps);
    {
        const py::gil_scoped_release release;
        const std::lock_guard lock(mutex_);
        reset(live_, arm >= 6, memory_seed, gamma_override ? &*gamma_override : nullptr);
        Observation unused;
        run(live_, target, {memory_seed, layer_seed, serial_seed}, arm, sweeps, unused, &observed);
    }
    py::list output;
    for (const auto& state : observed) {
        py::dict row;
        row["sweep"] = state.sweep;
        row["c2v"] = py::cast(state.c2v);
        row["q"] = py::cast(state.q);
        row["r"] = py::cast(state.r);
        row["bias"] = py::cast(state.bias);
        row["gamma"] = py::cast(state.gamma);
        row["ever_error_prone"] = py::cast(state.ever);
        row["active_checks"] = py::cast(state.active);
        row["groups"] = py::cast(state.groups);
        row["depth"] = state.depth;
        row["converged"] = state.converged;
        output.append(std::move(row));
    }
    return output;
}

}  // namespace

PYBIND11_MODULE(_adaptive_local_bp, module) {
    module.doc() = "Adaptive local layered and serial BP with shared per-shot flooding prefixes";
    py::class_<Decoder>(module, "Decoder")
        .def(py::init<const Array<std::int64_t>&, const Array<std::int64_t>&,
                      const Array<double>&, unsigned>(), py::arg("row_ptr"), py::arg("col_idx"),
             py::arg("priors"), py::arg("max_sweeps") = maximum)
        .def("decode", &Decoder::decode, py::arg("syndrome"), py::arg("memory_seed"),
             py::arg("layer_seed"), py::arg("serial_seed"), py::arg("arm"),
             py::arg("diagnostics") = false, py::arg("timing") = false)
        .def("decode_group", &Decoder::decode_group, py::arg("syndrome"), py::arg("memory_seed"),
             py::arg("layer_seed"), py::arg("serial_seed"), py::arg("diagnostics") = false)
        .def("trace", &Decoder::trace, py::arg("syndrome"), py::arg("memory_seed"),
             py::arg("layer_seed"), py::arg("serial_seed"), py::arg("arm"), py::arg("sweeps"),
             py::arg("gamma_override") = std::nullopt)
        .def_property_readonly("workspace_bytes", &Decoder::workspace_bytes)
        .def_property_readonly("check_layers", &Decoder::check_layers);
}
