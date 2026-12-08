#include "integer_relay_bp/decoder.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <limits>

namespace ir = integer_relay_bp;
namespace py = pybind11;

namespace {
template <class T>
using Array = py::array_t<T, py::array::c_style | py::array::forcecast>;

template <class T>
std::vector<T> vector_from(const Array<T>& array) {
    if (array.ndim() != 1) {
        throw py::value_error("Expected a one-dimensional input array.");
    }
    if (array.size() == 0) {
        return {};
    }
    return {array.data(), array.data() + array.size()};
}

template <class T>
void read_option(const py::dict& source, const char* key, T& target) {
    if (source.contains(key)) {
        target = source[key].cast<T>();
    }
}

ir::Options parse_options(const py::dict& source) {
    ir::Options options;
    const std::vector<std::string> keys{
        "arithmetic", "magnitude_bits", "llr_scale", "memory_product", "memory_sampling",
        "beta_alphabet", "memory_scale", "initial_leg_iterations", "subsequent_leg_iterations",
        "maximum_subsequent_legs", "seed", "zero_syndrome_shortcut"};
    for (const auto& pair : source) {
        const auto key = py::cast<std::string>(pair.first);
        if (std::find(keys.begin(), keys.end(), key) == keys.end()) {
            throw py::value_error("Unknown decoder option: " + key);
        }
    }
    std::string arithmetic = "integer", product = "reduced", sampling = "discrete";
    read_option(source, "arithmetic", arithmetic);
    read_option(source, "memory_product", product);
    read_option(source, "memory_sampling", sampling);
    if (arithmetic == "float") {
        options.arithmetic = ir::Arithmetic::floating;
    } else if (arithmetic != "integer") {
        throw py::value_error("arithmetic must be integer or float.");
    }
    if (product == "exact") {
        options.memory_product = ir::MemoryProduct::exact;
    } else if (product != "reduced") {
        throw py::value_error("memory_product must be reduced or exact.");
    }
    if (sampling == "rounded_continuous") {
        options.memory_sampling = ir::MemorySampling::rounded_continuous;
    } else if (sampling == "continuous") {
        options.memory_sampling = ir::MemorySampling::continuous;
    } else if (sampling != "discrete") {
        throw py::value_error("Invalid memory_sampling.");
    }
    read_option(source, "magnitude_bits", options.magnitude_bits);
    read_option(source, "llr_scale", options.llr_scale);
    read_option(source, "beta_alphabet", options.beta_alphabet);
    read_option(source, "memory_scale", options.memory_scale);
    read_option(source, "initial_leg_iterations", options.initial_leg_iterations);
    read_option(source, "subsequent_leg_iterations", options.subsequent_leg_iterations);
    read_option(source, "maximum_subsequent_legs", options.maximum_subsequent_legs);
    read_option(source, "seed", options.seed);
    read_option(source, "zero_syndrome_shortcut", options.zero_syndrome_shortcut);
    return options;
}

py::tuple batch(const ir::Decoder& decoder, const Array<std::uint8_t>& syndromes,
                const Array<std::uint64_t>& shot_ids, bool timed, bool skip_cycles = true) {
    if (syndromes.ndim() != 2 || syndromes.shape(1) != py::ssize_t(decoder.checks()) ||
        shot_ids.ndim() != 1 || shot_ids.shape(0) != syndromes.shape(0)) {
        throw py::value_error("Syndromes or shot IDs have the wrong shape.");
    }
    const auto count = syndromes.shape(0);
    const auto columns = py::ssize_t(decoder.variables());
    if (columns != 0 && count > std::numeric_limits<py::ssize_t>::max() / columns) {
        throw py::value_error("Correction array is too large.");
    }
    py::array_t<std::uint8_t> corrections({count, columns});
    py::array_t<int> iterations(count), legs(count), unsatisfied(count);
    py::array_t<std::uint64_t> nanos(timed ? count : 0);
    py::array_t<int> executed(timed ? count : 0);
    {
        py::gil_scoped_release release;
        decoder.decode_batch(syndromes.data(), shot_ids.data(), count, corrections.mutable_data(),
                             iterations.mutable_data(), legs.mutable_data(), unsatisfied.mutable_data(),
                             timed ? nanos.mutable_data() : nullptr,
                             timed ? executed.mutable_data() : nullptr, skip_cycles);
    }
    if (timed) {
        return py::make_tuple(corrections, iterations, legs, unsatisfied, nanos, executed);
    }
    return py::make_tuple(corrections, iterations, legs, unsatisfied);
}

py::dict diagnose(const ir::Decoder& decoder, const Array<std::uint8_t>& syndrome,
                  std::uint64_t shot_id, unsigned cap, bool include_states, bool force, bool include_trajectory) {
    if (syndrome.ndim() != 1 || syndrome.size() != py::ssize_t(decoder.checks())) {
        throw py::value_error("Syndrome has the wrong shape.");
    }
    ir::Diagnostics d;
    {
        py::gil_scoped_release release;
        d = decoder.diagnose(syndrome.data(), shot_id, cap, include_states, force, include_trajectory);
    }
    using namespace py::literals;
    py::list trajectory;
    for (const auto& record : d.trajectory) {
        py::dict item(
            "iteration"_a=record.result.iterations, "relay_leg"_a=record.result.leg,
            "local_iteration"_a=record.local_iteration,
            "number_of_unsatisfied_checks"_a=record.result.unsatisfied,
            "hard_decision_weight"_a=record.hard_weight, "hard_decision_changes"_a=record.hard_changes,
            "number_of_zero_messages"_a=record.zero_messages,
            "number_of_saturated_messages"_a=record.saturated_messages,
            "number_of_saturated_marginals"_a=record.saturated_marginals,
            "number_of_zero_memory_contributions"_a=record.zero_memory_contributions);
        if (include_states) {
            item["correction"] = py::cast(record.correction);
            item["c2v"] = py::cast(record.c2v);
            item["v2c"] = py::cast(record.v2c);
            item["marginal"] = py::cast(record.marginal);
            item["full_marginal"] = py::cast(record.full_marginal);
            item["effective_prior"] = py::cast(record.effective_prior);
            item["beta"] = py::cast(record.beta);
            item["gamma"] = py::cast(record.gamma);
            item["unsatisfied_check_support"] = py::cast(record.unsatisfied_check_support);
        }
        trajectory.append(item);
    }
    py::dict diagnostics(
        "qmax"_a=d.qmax, "variable_updates"_a=d.variable_updates, "edge_updates"_a=d.edge_updates,
        "marginal_saturated"_a=d.marginal_saturated, "effective_prior_saturated"_a=d.effective_prior_saturated,
        "effective_prior_clipped"_a=d.effective_prior_clipped,
        "marginal_zero"_a=d.marginal_zero, "max_abs_accumulator"_a=d.max_abs_accumulator,
        "effective_prior_abs_sum"_a=d.effective_prior_abs_sum,
        "max_abs_effective_prior"_a=d.max_abs_effective_prior, "memory_cancellations"_a=d.memory_cancellations,
        "memory_product_truncations"_a=d.memory_product_truncations,
        "memory_product_abs_error_sum"_a=d.memory_product_abs_error_sum,
        "c2v_occupancy"_a=d.c2v_occupancy, "v2c_occupancy"_a=d.v2c_occupancy, "beta_counts"_a=d.beta_counts,
        "beta_counts_initial"_a=d.beta_counts_initial, "beta_counts_subsequent"_a=d.beta_counts_subsequent);
    return py::dict("correction"_a=d.correction, "iterations"_a=d.result.iterations, "leg"_a=d.result.leg,
                    "unsatisfied"_a=d.result.unsatisfied, "trajectory"_a=trajectory, "diagnostics"_a=diagnostics,
                    "unsatisfied_check_support"_a=d.unsatisfied_check_support,
                    "variable_support"_a=d.variable_support);
}
}  // namespace

PYBIND11_MODULE(_integer_relay_bp, m) {
    m.doc() = "Independent C++17 IBM-style Relay-BP and floating-point controls";
    py::class_<ir::Decoder>(m, "Decoder")
        .def(py::init([](const Array<std::uint64_t>& indptr, const Array<std::uint32_t>& indices,
                        const Array<double>& priors, const py::dict& options) {
            return ir::Decoder(vector_from(indptr), vector_from(indices), vector_from(priors),
                               parse_options(options));
        }), py::arg("indptr"), py::arg("indices"), py::arg("priors"), py::arg("options") = py::dict{})
        .def("decode_batch", [](const ir::Decoder& d, const Array<std::uint8_t>& syndromes,
                               const Array<std::uint64_t>& shots) {
            return batch(d, syndromes, shots, false);
        }, py::arg("syndromes"), py::arg("shot_ids"))
        .def("decode_batch_timed", [](const ir::Decoder& d, const Array<std::uint8_t>& syndromes,
                                     const Array<std::uint64_t>& shots, bool skip_cycles) {
            return batch(d, syndromes, shots, true, skip_cycles);
        }, py::arg("syndromes"), py::arg("shot_ids"), py::arg("skip_cycles") = true)
        .def("diagnose", diagnose, py::arg("syndrome"), py::arg("shot_id"), py::arg("cap") = 0,
             py::arg("include_states") = false, py::arg("force") = false,
             py::arg("include_trajectory") = true);
}
