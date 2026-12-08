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
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace py = pybind11;

namespace {
using Bit = std::uint8_t;
using Index = std::uint32_t;
using Count = std::uint64_t;
template <class T>
using Array = py::array_t<T, py::array::c_style>;

constexpr unsigned initial = 60;
constexpr unsigned leg_length = 20;
constexpr unsigned max_budget = 18080;
constexpr unsigned history = 6;
constexpr double competition_threshold = 0.2;
constexpr double gap_epsilon = 1e-12;
constexpr double degree_one_message = 128.0;
constexpr Index missing = std::numeric_limits<Index>::max();
constexpr double inf = std::numeric_limits<double>::infinity();
constexpr std::array<double, 17> bias_edges{
    0, .125, .25, .5, .75, 1, 1.5, 2, 4, 8, 16, 32, 64, 128, 256, 512, inf,
};
constexpr std::array<double, 10> gap_edges{0, .025, .05, .10, .15, .20, .30, .50, .75, 1};
constexpr std::array<double, 17> run_edges{
    1, 2, 3, 5, 10, 20, 40, 80, 160, 320, 640, 1280, 2560, 5120, 10240, 18080, inf,
};
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);

enum class Selection { dense, prone, competitive };

Selection selection_from_name(const std::string& name) {
    if (name == "dense") return Selection::dense;
    if (name == "prone") return Selection::prone;
    if (name == "comp") return Selection::competitive;
    throw std::invalid_argument("selection must be dense, prone, or comp");
}

template <class T>
std::vector<T> as_vector(const Array<T>& buffer) {
    if (buffer.ndim() != 1) throw std::invalid_argument("expected a one-dimensional array");
    if (buffer.size() == 0) return {};
    return {buffer.data(), buffer.data() + buffer.size()};
}

mero::Graph make_graph(const Array<std::int64_t>& rows, const Array<std::int64_t>& columns,
                       std::size_t variables) {
    const auto supplied_offsets = as_vector(rows);
    const auto supplied_columns = as_vector(columns);
    if (supplied_offsets.empty() || variables == 0 || variables >= missing) {
        throw std::invalid_argument("expected CSR offsets and a nonempty positive prior");
    }
    std::vector<Count> offsets;
    offsets.reserve(supplied_offsets.size());
    for (const auto offset : supplied_offsets) {
        if (offset < 0) throw std::invalid_argument("negative CSR row offset");
        offsets.push_back(static_cast<Count>(offset));
    }
    std::vector<Index> indices;
    indices.reserve(supplied_columns.size());
    for (const auto column : supplied_columns) {
        if (column < 0 || static_cast<Count>(column) >= variables) {
            throw std::invalid_argument("CSR column out of bounds");
        }
        indices.push_back(static_cast<Index>(column));
    }
    const Count empty = 0;
    return mero::Graph({offsets.size() - 1, variables, offsets.data(), indices.data(), indices.size()},
                       {0, variables, &empty, nullptr, 0});
}

std::vector<double> active_edges(std::size_t variables) {
    std::vector<double> edges{0};
    for (std::size_t bound = 1; bound < variables && bound <= 128; bound *= 2)
        edges.push_back(static_cast<double>(bound));
    for (std::size_t fraction = 1; fraction <= 20; ++fraction)
        edges.push_back(static_cast<double>((fraction * variables + 19) / 20));
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
    return edges;
}

template <class Bins, class Edges>
void increment(Bins& bins, const Edges& edges, double value) {
    const auto bound = std::lower_bound(edges.begin(), edges.end(), value);
    const auto bucket = static_cast<std::size_t>(bound - edges.begin());
    ++bins[std::min(bucket, bins.size() - 1)];
}

template <class Bins, class Edges>
void store_histogram(py::dict& out, const std::string& name, const Bins& bins, const Edges& edges) {
    out[py::str(name)] = py::cast(bins);
    py::list limits;
    for (const auto bound : edges) {
        if (std::isfinite(bound)) limits.append(bound);
        else limits.append(py::none());
    }
    out[py::str(name + "_edges")] = std::move(limits);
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

struct Diagnostics {
    Count legs = 0, empty_legs = 0, active_variables = 0, nonzero_memory_variables = 0;
    Count possible_active_variables = 0, boundaries = 0, overlap_boundaries = 0;
    Count active_overlap = 0, active_union = 0, activated = 0, deactivated = 0;
    Count competitive_checks = 0, possible_competitive_checks = 0, checks_resolved = 0;
    Count checks_resolution_denominator = 0, candidate_changes = 0, candidate_comparisons = 0;
    Count active_updates = 0, active_hard_decision_changes = 0;
    Count cap_hits = 0, negative_bias = 0, positive_bias = 0;
    Count zero_effective_prior = 0, negative_effective_prior = 0, large_bias_runs = 0;
    Count gap_observations = 0, cpu_ns = 0, selection_cpu_ns = 0, variable_update_cpu_ns = 0;
    double raw_bias_ratio_sum = 0, applied_bias_ratio_sum = 0, gap_sum = 0;
    std::vector<Count> active_size_hist;
    std::array<Count, bias_edges.size()> raw_bias_ratio_hist{}, applied_bias_ratio_hist{};
    std::array<Count, gap_edges.size()> gap_hist{};
    std::array<Count, run_edges.size()> large_bias_run_hist{};

    py::dict result(const std::vector<double>& sizes, bool observed, bool timed) const {
        py::dict out;
#define ADD(field) out[#field] = field
        if (observed) {
            ADD(legs); ADD(empty_legs); ADD(active_variables); ADD(nonzero_memory_variables);
            ADD(possible_active_variables); ADD(boundaries); ADD(overlap_boundaries);
            ADD(active_overlap); ADD(active_union); ADD(activated); ADD(deactivated);
            ADD(competitive_checks); ADD(possible_competitive_checks); ADD(checks_resolved);
            ADD(checks_resolution_denominator); ADD(candidate_changes); ADD(candidate_comparisons);
            ADD(active_updates); ADD(active_hard_decision_changes); ADD(cap_hits); ADD(negative_bias);
            ADD(positive_bias); ADD(zero_effective_prior); ADD(negative_effective_prior);
            ADD(large_bias_runs); ADD(gap_observations); ADD(gap_sum);
            const auto finite_or_none = [&](const char* name, double total) {
                if (std::isfinite(total)) out[name] = total;
                else out[name] = py::none();
            };
            finite_or_none("raw_bias_ratio_sum", raw_bias_ratio_sum);
            finite_or_none("applied_bias_ratio_sum", applied_bias_ratio_sum);
            store_histogram(out, "active_size_hist", active_size_hist, sizes);
            store_histogram(out, "raw_bias_ratio_hist", raw_bias_ratio_hist, bias_edges);
            store_histogram(out, "applied_bias_ratio_hist", applied_bias_ratio_hist, bias_edges);
            store_histogram(out, "gap_hist", gap_hist, gap_edges);
            store_histogram(out, "large_bias_run_hist", large_bias_run_hist, run_edges);
        }
        if (timed) {
            ADD(cpu_ns); ADD(selection_cpu_ns); ADD(variable_update_cpu_ns);
        }
#undef ADD
        return out;
    }
};

struct Candidate {
    Index first = missing;
    Index second = missing;
};

struct Snapshot {
    unsigned iteration;
    std::vector<double> marginal, v2c, c2v, gamma;
    std::vector<Bit> active;
};

class Decoder {
public:
    Decoder(const Array<std::int64_t>& row_ptr, const Array<std::int64_t>& col_idx,
            const Array<double>& priors, const std::string& selection, bool bounded,
            unsigned max_iterations)
        : prior_(as_vector(priors)), graph_(make_graph(row_ptr, col_idx, prior_.size())),
          selection_(selection_from_name(selection)), bounded_(bounded), limit_(max_iterations),
          v2c_(graph_.num_edges()), c2v_(graph_.num_edges()), marginal_(prior_.size()),
          hard_(prior_.size()), gamma_(prior_.size()), active_(prior_.size()),
          next_active_(selection_ == Selection::competitive ? prior_.size() : 0),
          prone_sum_(selection_ == Selection::prone ? prior_.size() : 0),
          comp_history_(selection_ == Selection::competitive ? graph_.num_checks() : 0),
          comp_previous_(comp_history_.size()), large_run_(prior_.size()),
          active_edges_(active_edges(prior_.size())) {
        if (limit_ == 0 || limit_ > max_budget)
            throw std::invalid_argument("max_iterations must be within [1, 18080]");
        for (double prior : prior_) {
            if (!std::isfinite(prior) || prior <= 0)
                throw std::invalid_argument("priors must be finite and positive LLRs");
        }
        for (std::size_t row = 0; row < graph_.num_checks(); ++row)
            comp_check_count_ += graph_.check_offsets()[row + 1] - graph_.check_offsets()[row] >= 2;
    }

    py::tuple decode(const Array<Bit>& syndrome, Count seed, bool diagnostics, bool timing,
                     const std::vector<unsigned>& trace_iterations);

    std::size_t selection_bytes() const {
        return bytes(gamma_) + bytes(active_) + bytes(next_active_) + bytes(prone_sum_) +
               bytes(comp_history_) + bytes(comp_previous_);
    }

    std::size_t workspace_bytes() const {
        return graph_.memory_bytes() + bytes(prior_) + bytes(v2c_) + bytes(c2v_) +
               bytes(marginal_) + bytes(hard_) + selection_bytes() + bytes(large_run_) +
               bytes(active_edges_);
    }

private:
    template <class T>
    static std::size_t bytes(const std::vector<T>& values) {
        return sizeof(T) * values.capacity();
    }

    void reset(bool diagnostics);
    void observe_checks(const Bit* syndrome, unsigned slot, Diagnostics* stats);
    void observe_competition(bool select, bool have_preceding_leg, Diagnostics* stats);
    void begin_leg(Count seed, unsigned leg, Diagnostics* stats);
    template <bool UseMemory, bool Bounded, bool ObserveBias, bool TrackProne>
    void update_variables(Diagnostics* stats);
    void finish_large_run(unsigned& run, Diagnostics& stats);

    const std::vector<double> prior_;
    const mero::Graph graph_;
    const Selection selection_;
    const bool bounded_;
    const unsigned limit_;
    std::vector<double> v2c_, c2v_, marginal_;
    std::vector<Bit> hard_;
    std::vector<double> gamma_;
    std::vector<Bit> active_, next_active_;
    std::vector<double> prone_sum_;
    std::vector<std::array<Candidate, history>> comp_history_;
    std::vector<Bit> comp_previous_;
    std::vector<unsigned> large_run_;
    const std::vector<double> active_edges_;
    std::size_t comp_check_count_ = 0;
    std::mutex mutex_;
};

void Decoder::reset(bool diagnostics) {
    const auto& columns = graph_.edge_variables();
    for (std::size_t edge = 0; edge < columns.size(); ++edge) v2c_[edge] = prior_[columns[edge]];
    marginal_ = prior_;
    std::fill(hard_.begin(), hard_.end(), 0);
    std::fill(gamma_.begin(), gamma_.end(), 0.0);
    std::fill(active_.begin(), active_.end(), 0);
    std::fill(prone_sum_.begin(), prone_sum_.end(), 0.0);
    std::fill(comp_previous_.begin(), comp_previous_.end(), 0);
    if (diagnostics) std::fill(large_run_.begin(), large_run_.end(), 0u);
}

void Decoder::observe_checks(const Bit* syndrome, unsigned slot, Diagnostics* stats) {
    // Observe the V2C from completed pass t-1 while computing C2V for
    // pass t. Unobserved passes call the package's check kernel directly.
    const auto& rows = graph_.check_offsets();
    const auto& columns = graph_.edge_variables();
    for (std::size_t row = 0; row < graph_.num_checks(); ++row) {
        const auto start = rows[row], end = rows[row + 1];
        auto& events = comp_history_[row];
        events[slot] = {};
        if (end - start < 2) {
            if (start != end)
                mero::check_update_row(v2c_.data() + start, 1, syndrome[row],
                                       degree_one_message, c2v_.data() + start);
            continue;
        }

        double first = inf, second = inf;
        Index first_edge = missing, second_edge = missing;
        bool sign = syndrome[row] != 0;
        bool negative_zero_parity = false;
        for (auto edge = start; edge < end; ++edge) {
            const double incoming = v2c_[edge];
            const double magnitude = std::abs(incoming);
            const bool negative = std::signbit(incoming);
            sign ^= negative;
            negative_zero_parity ^= negative && magnitude == 0;
            // Strict comparisons rank equal costs by ascending CSR column.
            if (magnitude < first) {
                second = first;
                second_edge = first_edge;
                first = magnitude;
                first_edge = static_cast<Index>(edge);
            } else if (magnitude < second) {
                second = magnitude;
                second_edge = static_cast<Index>(edge);
            }
        }
        if (sign != negative_zero_parity) {
            const double gap = (second - first) / (second + gap_epsilon);
            if (gap <= competition_threshold) {
                events[slot] = {columns[first_edge], columns[second_edge]};
                if (stats && slot != 0 && events[slot - 1].first != missing) {
                    ++stats->candidate_comparisons;
                    stats->candidate_changes += events[slot - 1].first != events[slot].first;
                }
            }
            if (stats) {
                ++stats->gap_observations;
                stats->gap_sum += gap;
                increment(stats->gap_hist, gap_edges, gap);
            }
        }
        for (auto edge = start; edge < end; ++edge) {
            const bool outgoing_negative = sign != std::signbit(v2c_[edge]);
            c2v_[edge] = std::copysign(edge == first_edge ? second : first,
                                      outgoing_negative ? -1.0 : 1.0);
        }
    }
}

void Decoder::observe_competition(bool select, bool have_preceding_leg, Diagnostics* stats) {
    if (select) std::fill(next_active_.begin(), next_active_.end(), 0);
    for (std::size_t row = 0; row < comp_history_.size(); ++row) {
        const auto& events = comp_history_[row];
        const auto count = std::count_if(events.begin(), events.end(),
                                        [](Candidate item) { return item.first != missing; });
        const bool persists = count >= 2;
        if (stats) {
            if (select) stats->competitive_checks += persists;
            if (have_preceding_leg && comp_previous_[row]) {
                ++stats->checks_resolution_denominator;
                stats->checks_resolved += !persists;
            }
            comp_previous_[row] = persists;
        }
        if (select && persists) {
            for (const auto& event : events) {
                if (event.first != missing) {
                    next_active_[event.first] = 1;
                    next_active_[event.second] = 1;
                }
            }
        }
    }
    if (stats && select) stats->possible_competitive_checks += comp_check_count_;
}

void Decoder::begin_leg(Count seed, unsigned leg, Diagnostics* stats) {
    if (selection_ == Selection::competitive) observe_competition(true, leg > 1, stats);
    Count selected = 0, nonzero = 0;
    const auto shot_key = mero::mix(seed ^ UINT64_C(0x53454c4d454d4250));
    for (std::size_t i = 0; i < prior_.size(); ++i) {
        // Materialize the unconditional field value before applying any mask.
        const auto node_key = mero::make_node_key(shot_key, static_cast<Index>(i));
        const auto field = -0.24 + (0.66 - (-0.24)) * mero::keyed_uniform(node_key, leg);
        bool next;
        if (selection_ == Selection::dense) next = true;
        else if (selection_ == Selection::prone) next = prone_sum_[i] / history < 0.5 * prior_[i];
        else next = next_active_[i] != 0;
        if (stats) {
            selected += next;
            nonzero += next && field != 0.0;
            stats->activated += next && !active_[i];
            stats->deactivated += !next && active_[i];
            if (leg > 1) {
                stats->active_overlap += next && active_[i];
                stats->active_union += next || active_[i];
            }
        }
        active_[i] = next;
        gamma_[i] = next ? field : 0.0;
    }
    if (stats) {
        ++stats->legs;
        ++stats->boundaries;
        stats->overlap_boundaries += leg > 1;
        stats->empty_legs += selected == 0;
        stats->active_variables += selected;
        stats->nonzero_memory_variables += nonzero;
        stats->possible_active_variables += prior_.size();
        increment(stats->active_size_hist, active_edges_, static_cast<double>(selected));
    }
}

void Decoder::finish_large_run(unsigned& run, Diagnostics& stats) {
    if (run == 0) return;
    ++stats.large_bias_runs;
    increment(stats.large_bias_run_hist, run_edges, run);
    run = 0;
}

template <bool UseMemory, bool Bounded, bool ObserveBias, bool TrackProne>
void Decoder::update_variables(Diagnostics* stats) {
    const auto& starts = graph_.variable_offsets();
    const auto& edges = graph_.variable_edges();
    for (std::size_t i = 0; i < prior_.size(); ++i) {
        double incoming = 0.0;
        const auto start = starts[i], end = starts[i + 1];
        for (auto k = start; k < end; ++k) incoming += c2v_[edges[k]];
        const auto base = prior_[i] + incoming;
        double raw = 0.0, applied = 0.0;
        if constexpr (UseMemory) {
            // Inactive memory has an exact +0 direct bias.
            if (gamma_[i] != 0.0) raw = gamma_[i] * (marginal_[i] - prior_[i]);
            if constexpr (Bounded) applied = std::clamp(raw, -prior_[i], prior_[i]);
            else applied = raw;
        }
        const auto marginal = base + applied;
        if (!std::isfinite(raw) || !std::isfinite(marginal))
            throw std::overflow_error("nonfinite selective-memory variable update");
        marginal_[i] = marginal;
        const bool hard = marginal < 0.0;
        for (auto k = start; k < end; ++k) {
            const auto edge = edges[k];
            const auto message = marginal - c2v_[edge];
            if (!std::isfinite(message))
                throw std::overflow_error("nonfinite selective-memory outgoing message");
            v2c_[edge] = message;
        }
        if constexpr (TrackProne) prone_sum_[i] += base;
        if constexpr (ObserveBias && UseMemory) {
            unsigned& run = large_run_[i];
            if (active_[i]) {
                ++stats->active_updates;
                stats->active_hard_decision_changes += hard != hard_[i];
                const auto raw_ratio = std::abs(raw) / prior_[i];
                const auto applied_ratio = std::abs(applied) / prior_[i];
                stats->raw_bias_ratio_sum += raw_ratio;
                stats->applied_bias_ratio_sum += applied_ratio;
                stats->negative_bias += applied < 0.0;
                stats->positive_bias += applied > 0.0;
                stats->zero_effective_prior += applied == -prior_[i];
                stats->negative_effective_prior += applied < -prior_[i];
                if constexpr (Bounded) stats->cap_hits += std::abs(raw) >= prior_[i];
                increment(stats->raw_bias_ratio_hist, bias_edges, raw_ratio);
                increment(stats->applied_bias_ratio_hist, bias_edges, applied_ratio);
                if (applied_ratio >= 1.0) ++run;
                else finish_large_run(run, *stats);
            } else {
                finish_large_run(run, *stats);
            }
        }
        hard_[i] = hard;
    }
}

unsigned enclosing_leg_end(unsigned iteration) {
    if (iteration <= initial) return initial;
    return initial + ((iteration - initial + leg_length - 1) / leg_length) * leg_length;
}

py::tuple Decoder::decode(const Array<Bit>& syndrome, Count seed, bool diagnostics, bool timing,
                          const std::vector<unsigned>& trace_iterations) {
    if (syndrome.ndim() != 1 || static_cast<std::size_t>(syndrome.size()) != graph_.num_checks())
        throw std::invalid_argument("syndrome length does not match H");
    if (trace_iterations.size() > 128 ||
        !std::is_sorted(trace_iterations.begin(), trace_iterations.end()) ||
        std::adjacent_find(trace_iterations.begin(), trace_iterations.end()) != trace_iterations.end() ||
        (!trace_iterations.empty() && (trace_iterations.front() == 0 || trace_iterations.back() > limit_))) {
        throw std::invalid_argument("trace_iterations must be sorted, unique and within the budget (maximum 128)");
    }
    const auto* target = syndrome.data();
    for (std::size_t row = 0; row < graph_.num_checks(); ++row) {
        if (target[row] > 1) throw std::invalid_argument("syndrome must be binary");
    }

    py::array_t<Bit> corrections(prior_.size());
    auto* output = corrections.mutable_data();
    std::vector<Snapshot> trace;
    trace.reserve(trace_iterations.size());
    Diagnostics stats;
    if (diagnostics) stats.active_size_hist.resize(active_edges_.size());
    Diagnostics* observed = diagnostics ? &stats : nullptr;
    bool valid = false;
    unsigned iterations = 0;

    {
        const py::gil_scoped_release release;
        const std::lock_guard lock(mutex_);
        const auto start = timing ? cpu_now_ns() : 0;
        reset(diagnostics);
        for (unsigned t = 1; t <= limit_; ++t) {
            const unsigned previous = t - 1;
            const unsigned previous_end = enclosing_leg_end(previous);
            if (selection_ == Selection::competitive && previous > previous_end - history) {
                observe_checks(target, previous + history - 1 - previous_end, observed);
            } else {
                mero::check_update(graph_, target, v2c_.data(), degree_one_message, c2v_.data());
            }

            if (t > initial && previous == previous_end) {
                const auto before_selection = timing ? cpu_now_ns() : 0;
                begin_leg(seed, (previous - initial) / leg_length + 1, observed);
                if (timing) stats.selection_cpu_ns += cpu_now_ns() - before_selection;
            }

            const unsigned end = enclosing_leg_end(t);
            const bool track_prone = selection_ == Selection::prone && t > end - history;
            const auto before_variable = timing ? cpu_now_ns() : 0;
            if (track_prone && t == end - history + 1)
                std::fill(prone_sum_.begin(), prone_sum_.end(), 0.0);

            if (t <= initial) {
                if (track_prone) update_variables<false, false, false, true>(nullptr);
                else update_variables<false, false, false, false>(nullptr);
            } else {
                // Resolve configuration choices outside the per-variable loop.
                const auto run = [&](auto bounded, auto observe, auto prone) {
                    update_variables<true, decltype(bounded)::value, decltype(observe)::value,
                                     decltype(prone)::value>(observed);
                };
                const auto with_prone = [&](auto bounded, auto observe) {
                    if (track_prone) run(bounded, observe, std::true_type{});
                    else run(bounded, observe, std::false_type{});
                };
                const auto with_diagnostics = [&](auto bounded) {
                    if (diagnostics) with_prone(bounded, std::true_type{});
                    else with_prone(bounded, std::false_type{});
                };
                if (bounded_) with_diagnostics(std::true_type{});
                else with_diagnostics(std::false_type{});
            }
            if (timing) stats.variable_update_cpu_ns += cpu_now_ns() - before_variable;

            valid = mero::syndrome_matches(graph_, hard_.data(), target);
            iterations = t;
            if (trace.size() < trace_iterations.size() && t == trace_iterations[trace.size()])
                trace.push_back({t, marginal_, v2c_, c2v_, gamma_, active_});

            if (valid || t == limit_) {
                if (diagnostics && selection_ == Selection::competitive &&
                    t > initial && t == end) {
                    // The final completed leg has no next min-sum pass to
                    // consume its last state. Observe it for diagnostics only.
                    observe_checks(target, history - 1, observed);
                    observe_competition(false, true, observed);
                }
                break;
            }
        }
        if (timing) stats.cpu_ns = cpu_now_ns() - start;
        if (diagnostics) {
            for (auto& run : large_run_) finish_large_run(run, stats);
        }
        std::copy(hard_.begin(), hard_.end(), output);
    }

    auto info = stats.result(active_edges_, diagnostics, timing);
    if (!trace_iterations.empty()) {
        py::list snapshots;
        for (const auto& shot : trace) {
            py::dict state;
            state["iteration"] = shot.iteration;
            state["R"] = py::cast(shot.marginal);
            state["v2c"] = py::cast(shot.v2c);
            state["c2v"] = py::cast(shot.c2v);
            state["gamma"] = py::cast(shot.gamma);
            state["active"] = py::cast(shot.active);
            snapshots.append(std::move(state));
        }
        info["trace"] = std::move(snapshots);
    }
    return py::make_tuple(std::move(corrections), valid, iterations, std::move(info));
}
}  // namespace

PYBIND11_MODULE(_selective_memory, module) {
    module.doc() = "Selective bounded disordered memory on original binary detector matrices";
    py::class_<Decoder>(module, "Decoder")
        .def(py::init<const Array<std::int64_t>&, const Array<std::int64_t>&,
                      const Array<double>&, const std::string&, bool, unsigned>(),
             py::arg("row_ptr").noconvert(), py::arg("col_idx").noconvert(),
             py::arg("priors").noconvert(), py::arg("selection"), py::arg("bounded"),
             py::arg("max_iterations") = max_budget)
        .def("decode", &Decoder::decode, py::arg("syndrome").noconvert(), py::arg("seed"),
             py::arg("diagnostics") = false, py::arg("timing") = false,
             py::arg("trace_iterations") = std::vector<unsigned>{})
        .def_property_readonly("selection_bytes", &Decoder::selection_bytes)
        .def_property_readonly("workspace_bytes", &Decoder::workspace_bytes);
}
