#include "mero/check_update.hpp"
#include "mero/graph.hpp"
#include "mero/hard_decision.hpp"
#include "relay_rng.hpp"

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
#include <vector>

namespace py = pybind11;

namespace {

using Bit = std::uint8_t;
using Check = std::uint32_t;
using Count = std::uint64_t;

constexpr unsigned maximum_leg = 80;
constexpr unsigned maximum_relay_legs = 300;
constexpr unsigned gamma_fraction_bits = 6;
constexpr double gamma_scale = double(1U << gamma_fraction_bits);
constexpr double degree_one_message = std::numeric_limits<double>::max();
constexpr std::array<unsigned, 6> intervals{1, 3, 6, 20, 0, 1};

template <class T>
using Array = py::array_t<T, py::array::c_style>;

template <class T>
std::vector<T> as_vector(const Array<T>& value) {
    if (value.ndim() != 1) throw std::invalid_argument("Expected a contiguous vector");
    if (value.size() == 0) return {};
    return {value.data(), value.data() + value.size()};
}

template <class T>
std::size_t capacity_bytes(const std::vector<T>& values) {
    return values.capacity() * sizeof(T);
}

mero::Graph make_graph(const Array<std::int64_t>& rows, const Array<std::int64_t>& columns,
                       std::size_t variables) {
    const auto supplied_rows = as_vector(rows);
    const auto supplied_columns = as_vector(columns);
    if (supplied_rows.size() < 2 || variables == 0 ||
        variables >= std::numeric_limits<Check>::max()) {
        throw std::invalid_argument("Expected canonical CSR with a nonempty variable and check set");
    }
    std::vector<Count> offsets;
    offsets.reserve(supplied_rows.size());
    for (const auto offset : supplied_rows) {
        if (offset < 0) throw std::invalid_argument("Negative CSR row offset");
        offsets.push_back(static_cast<Count>(offset));
    }
    std::vector<Check> indices;
    indices.reserve(supplied_columns.size());
    for (const auto column : supplied_columns) {
        if (column < 0 || static_cast<Count>(column) >= variables) {
            throw std::invalid_argument("CSR column out of range");
        }
        indices.push_back(static_cast<Check>(column));
    }
    const Count empty = 0;
    return mero::Graph(
        {offsets.size() - 1, variables, offsets.data(), indices.data(), indices.size()},
        {0, variables, &empty, nullptr, 0});
}

std::vector<double> validated_prior(const Array<double>& priors) {
    auto result = as_vector(priors);
    if (std::any_of(result.begin(), result.end(), [](auto prior) {
            return !std::isfinite(prior) || prior <= 0.0;
        })) {
        throw std::invalid_argument("This benchmark requires finite positive original priors");
    }
    return result;
}

unsigned checked_leg(unsigned size) {
    if (size == 0 || size > maximum_leg) throw std::invalid_argument("Invalid Relay leg length");
    return size;
}

Count thread_cpu_ns() {
    timespec time{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &time) != 0) {
        throw std::runtime_error("Cannot read thread CPU clock");
    }
    return Count(time.tv_sec) * 1000000000 + Count(time.tv_nsec);
}

struct BiasMetrics {
    Count bias_values = 0;
    Count bias_sign_changes = 0;
    Count bias_sign_comparisons = 0;
    Count marginal_sign_changes = 0;
    Count marginal_sign_comparisons = 0;
    double sum_abs_bias = 0.0;
    double max_abs_bias = 0.0;
    double sum_normalized_bias = 0.0;
    double max_normalized_bias = 0.0;

    void record(double bias, double inv_prior, double old_bias, bool compare_bias,
                bool old_decision, bool new_decision) {
        const auto abs_bias = std::abs(bias);
        const auto normalized = abs_bias * inv_prior;
        ++bias_values;
        sum_abs_bias += abs_bias;
        max_abs_bias = std::max(max_abs_bias, abs_bias);
        sum_normalized_bias += normalized;
        max_normalized_bias = std::max(max_normalized_bias, normalized);
        if (compare_bias) {
            bias_sign_changes += (bias < 0.0) != (old_bias < 0.0);
            ++bias_sign_comparisons;
        }
        marginal_sign_changes += old_decision != new_decision;
        ++marginal_sign_comparisons;
    }

    void add(const BiasMetrics& other) {
        bias_values += other.bias_values;
        bias_sign_changes += other.bias_sign_changes;
        bias_sign_comparisons += other.bias_sign_comparisons;
        marginal_sign_changes += other.marginal_sign_changes;
        marginal_sign_comparisons += other.marginal_sign_comparisons;
        sum_abs_bias += other.sum_abs_bias;
        max_abs_bias = std::max(max_abs_bias, other.max_abs_bias);
        sum_normalized_bias += other.sum_normalized_bias;
        max_normalized_bias = std::max(max_normalized_bias, other.max_normalized_bias);
    }

    py::dict to_dict() const {
        py::dict result;
        result["bias_values"] = bias_values;
        result["bias_sign_changes"] = bias_sign_changes;
        result["bias_sign_comparisons"] = bias_sign_comparisons;
        result["marginal_sign_changes"] = marginal_sign_changes;
        result["marginal_sign_comparisons"] = marginal_sign_comparisons;
        result["sum_abs_bias"] = sum_abs_bias;
        result["max_abs_bias"] = max_abs_bias;
        result["sum_normalized_bias"] = sum_normalized_bias;
        result["max_normalized_bias"] = max_normalized_bias;
        return result;
    }
};

struct Sweep {
    unsigned iteration;
    unsigned leg;
    unsigned iteration_in_leg;
    bool refreshed;
    bool converged;
    BiasMetrics bias;
};

struct TinySweep {
    Sweep info;
    std::vector<double> effective_prior;
    std::vector<double> marginal;
    std::vector<double> c2v;
    std::vector<double> v2c;
    std::vector<double> gamma;
};

struct Result {
    bool converged = false;
    unsigned iterations = 0;
    unsigned leg = 0;
    unsigned updates = 0;
    BiasMetrics bias;
};

enum class Refresh { every, scheduled, held };

class Decoder {
public:
    Decoder(const Array<std::int64_t>& rows, const Array<std::int64_t>& columns,
            const Array<double>& priors, unsigned initial, unsigned relay, unsigned relay_legs)
        : prior_(validated_prior(priors)), graph_(make_graph(rows, columns, prior_.size())),
          initial_(checked_leg(initial)), relay_(checked_leg(relay)), relay_legs_(relay_legs),
          gamma_(bench_relay::make_gamma_tape(prior_.size(), relay_legs_)),
          c2v_(graph_.num_edges()), v2c_(graph_.num_edges()), marginal_(prior_.size()),
          effective_prior_(prior_.size()), inverse_prior_(prior_.size()), last_bias_(prior_.size()),
          quantized_leg_(prior_.size()),
          hard_(prior_.size()), initial_hard_(prior_.size()) {
        std::transform(prior_.begin(), prior_.end(), inverse_prior_.begin(),
                       [](double prior) { return 1.0 / prior; });
    }

    py::tuple decode(const Array<Bit>& syndrome, unsigned arm, bool diagnostics, bool timing) {
        const auto* target = validate(syndrome, arm);
        auto correction = py::array_t<Bit>(prior_.size());
        auto* output = correction.mutable_data();
        Result result;
        Count elapsed = 0;
        {
            py::gil_scoped_release release;
            const std::lock_guard<std::mutex> guard(mutex_);
            const auto start = timing ? thread_cpu_ns() : 0;
            result = run(target, arm, budget(), diagnostics, nullptr, nullptr);
            if (timing) elapsed = thread_cpu_ns() - start;
            const auto& value = result.converged ? hard_ : initial_hard_;
            std::copy(value.begin(), value.end(), output);
        }
        correction.attr("setflags")(false);
        auto info = diagnostics ? result.bias.to_dict() : py::dict();
        info["bias_updates"] = result.updates;
        info["convergence_leg"] = result.converged ? result.leg : 0;
        if (timing) info["cpu_ns"] = elapsed;
        return py::make_tuple(std::move(correction), result.converged, result.iterations, std::move(info));
    }

    py::list trajectory(const Array<Bit>& syndrome, unsigned arm, unsigned max_iterations) {
        const auto* target = validate(syndrome, arm);
        if (max_iterations == 0 || max_iterations > 320) {
            throw std::invalid_argument("Trajectory is limited to 320 sweeps");
        }
        std::vector<Sweep> sweeps;
        {
            py::gil_scoped_release release;
            const std::lock_guard<std::mutex> guard(mutex_);
            run(target, arm, std::min(budget(), max_iterations), true, &sweeps, nullptr);
        }
        py::list output;
        for (const auto& item : sweeps) output.append(sweep_dict(item));
        return output;
    }

    py::list test_trace(const Array<Bit>& syndrome, unsigned arm, unsigned sweeps) {
        const auto* target = validate(syndrome, arm);
        if (sweeps == 0 || sweeps > std::min(320U, budget()) ||
            graph_.num_variables() > 128 || graph_.num_edges() > 1024) {
            throw std::invalid_argument("Forced state trajectories are limited to tiny graphs");
        }
        std::vector<TinySweep> trace;
        {
            py::gil_scoped_release release;
            const std::lock_guard<std::mutex> guard(mutex_);
            run(target, arm, sweeps, true, nullptr, &trace);
        }
        py::list output;
        for (const auto& item : trace) {
            auto current = sweep_dict(item.info);
            current["effective_prior"] = item.effective_prior;
            current["marginal"] = item.marginal;
            current["c2v"] = item.c2v;
            current["v2c"] = item.v2c;
            current["gamma"] = item.gamma;
            output.append(std::move(current));
        }
        return output;
    }

    std::size_t workspace_bytes() const {
        return graph_.memory_bytes() + capacity_bytes(prior_) + capacity_bytes(gamma_) +
               capacity_bytes(c2v_) + capacity_bytes(v2c_) + capacity_bytes(marginal_) +
               capacity_bytes(effective_prior_) + capacity_bytes(inverse_prior_) +
               capacity_bytes(last_bias_) + capacity_bytes(quantized_leg_) +
               capacity_bytes(hard_) + capacity_bytes(initial_hard_);
    }

private:
    const Bit* validate(const Array<Bit>& syndrome, unsigned arm) const {
        if (arm >= intervals.size()) throw std::invalid_argument("Unknown Relay arm");
        if (syndrome.ndim() != 1 || static_cast<std::size_t>(syndrome.size()) != graph_.num_checks()) {
            throw std::invalid_argument("Expected binary syndrome on original checks");
        }
        const auto* data = syndrome.data();
        if (std::any_of(data, data + syndrome.size(), [](Bit bit) { return bit > 1; })) {
            throw std::invalid_argument("Expected binary syndrome");
        }
        return data;
    }

    unsigned budget() const { return initial_ + relay_ * relay_legs_; }

    static py::dict sweep_dict(const Sweep& sweep) {
        auto output = sweep.bias.to_dict();
        output["iteration"] = sweep.iteration;
        output["leg"] = sweep.leg;
        output["iteration_in_leg"] = sweep.iteration_in_leg;
        output["bias_refreshed"] = sweep.refreshed;
        output["converged"] = sweep.converged;
        return output;
    }

    template <Refresh rule, bool observe>
    void variables(const double* gamma, unsigned iteration, BiasMetrics& metrics) {
        const auto& offsets = graph_.variable_offsets();
        const auto& edges = graph_.variable_edges();
        for (std::size_t i = 0; i < prior_.size(); ++i) {
            const auto previous = marginal_[i];
            const auto prior = prior_[i];
            double offset;
            if constexpr (rule == Refresh::held) {
                offset = effective_prior_[i];
            } else {
                const auto memory = gamma[i];
                // This is L + gamma*(R_previous-L) in the exact binary64
                // operation order of the original Relay implementation.
                offset = prior * (1.0 - memory) + previous * memory;
                if constexpr (rule == Refresh::scheduled || observe) effective_prior_[i] = offset;
            }
            const auto begin = offsets[i], end = offsets[i + 1];
            double prefix = offset;
            for (auto k = begin; k < end; ++k) {
                const auto edge = edges[k];
                v2c_[edge] = prefix;
                prefix += c2v_[edge];
            }
            marginal_[i] = prefix;
            const auto decision = mero::hard_bit(prefix);
            hard_[i] = decision;
            double suffix = 0.0;
            for (auto k = end; k != begin;) {
                const auto edge = edges[--k];
                v2c_[edge] += suffix;
                suffix += c2v_[edge];
            }
            if constexpr (observe) {
                const auto bias = offset - prior;
                metrics.record(bias, inverse_prior_[i], last_bias_[i], iteration > 1,
                               mero::hard_bit(previous), decision);
                last_bias_[i] = bias;
            }
        }
    }

    template <bool observe>
    void advance(unsigned arm, bool refresh, const double* gamma, unsigned iteration,
                 BiasMetrics& metrics) {
        if (arm == 0 || arm == 5) variables<Refresh::every, observe>(gamma, iteration, metrics);
        else if (refresh) variables<Refresh::scheduled, observe>(gamma, iteration, metrics);
        else variables<Refresh::held, observe>(gamma, iteration, metrics);
    }

    Result run(const Bit* target, unsigned arm, unsigned limit, bool diagnostics,
               std::vector<Sweep>* trajectory, std::vector<TinySweep>* trace) {
        marginal_ = prior_;
        if (diagnostics) std::fill(last_bias_.begin(), last_bias_.end(), 0.0);
        Result result;
        const auto& columns = graph_.edge_variables();
        const auto interval = intervals[arm];
        for (unsigned leg = 0; leg <= relay_legs_ && result.iterations < limit; ++leg) {
            const auto* gamma = gamma_.data() + prior_.size() * leg;
            if (arm == 5) {
                std::transform(gamma, gamma + prior_.size(), quantized_leg_.begin(), [](double value) {
                    return std::round(value * gamma_scale) / gamma_scale;
                });
                gamma = quantized_leg_.data();
            }
            for (std::size_t e = 0; e < columns.size(); ++e) v2c_[e] = prior_[columns[e]];
            std::fill(c2v_.begin(), c2v_.end(), 0.0);
            const auto leg_sweeps = leg == 0 ? initial_ : relay_;
            for (unsigned local = 1; local <= leg_sweeps && result.iterations < limit; ++local) {
                ++result.iterations;
                const bool refresh = interval == 0 ? local == 1 : (local - 1) % interval == 0;
                result.updates += refresh;
                mero::check_update(graph_, target, v2c_.data(), degree_one_message, c2v_.data());
                BiasMetrics metrics;
                if (diagnostics) {
                    advance<true>(arm, refresh, gamma, result.iterations, metrics);
                    result.bias.add(metrics);
                } else {
                    advance<false>(arm, refresh, gamma, result.iterations, metrics);
                }
                result.converged = mero::syndrome_matches(graph_, hard_.data(), target);
                result.leg = leg + 1;
                if (trajectory || trace) {
                    const Sweep sweep{result.iterations, result.leg, local, refresh, result.converged, metrics};
                    if (trajectory) trajectory->push_back(sweep);
                    if (trace) {
                        std::vector<double> gamma_values(gamma, gamma + prior_.size());
                        trace->push_back({sweep, effective_prior_, marginal_, c2v_, v2c_, std::move(gamma_values)});
                    }
                }
                if (result.converged && !trace) return result;
            }
            if (leg == 0) initial_hard_ = hard_;
        }
        // The first Relay leg's candidate is the original decoder's returned
        // correction on failure. Logical evaluation still marks any
        // inconsistent syndrome as a decoding failure.
        return result;
    }

    const std::vector<double> prior_;
    const mero::Graph graph_;
    const unsigned initial_, relay_, relay_legs_;
    const std::vector<double> gamma_;
    std::vector<double> c2v_, v2c_, marginal_, effective_prior_, inverse_prior_, last_bias_;
    std::vector<double> quantized_leg_;
    std::vector<Bit> hard_, initial_hard_;
    std::mutex mutex_;
};

}  // namespace

PYBIND11_MODULE(_hold_relay, module) {
    module.doc() = "Strict binary64 Relay with intra-leg sample-and-hold memory";
    py::class_<Decoder>(module, "Decoder")
        .def(py::init<const Array<std::int64_t>&, const Array<std::int64_t>&, const Array<double>&,
                      unsigned, unsigned, unsigned>(),
             py::arg("h_indptr").noconvert(), py::arg("h_indices").noconvert(), py::arg("llr").noconvert(),
             py::arg("initial_iterations") = 80, py::arg("subsequent_iterations") = 60,
             py::arg("subsequent_legs") = 300)
        .def("decode", &Decoder::decode, py::arg("syndrome").noconvert(), py::arg("arm"),
             py::arg("diagnostics") = false, py::arg("timing") = false)
        .def("trajectory", &Decoder::trajectory, py::arg("syndrome").noconvert(), py::arg("arm"),
             py::arg("max_iterations") = 240)
        .def("test_trace", &Decoder::test_trace, py::arg("syndrome").noconvert(), py::arg("arm"),
             py::arg("sweeps"))
        .def_property_readonly("workspace_bytes", &Decoder::workspace_bytes);
}
