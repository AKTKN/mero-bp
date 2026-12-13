#include "mero/capacity.hpp"
#include "mero/decoder.hpp"
#include "mero/hard_decision.hpp"
#include "mero/study_policy.hpp"

#include <algorithm>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace {

using namespace pybind11::literals;

py::dict parameters_dict(const mero::Parameters& parameters) {
    const auto& memory = parameters.memory;
    const auto& offset = parameters.offset;
    py::list phases;
    for (const auto& phase : offset.phases) {
        phases.append(py::dict("through_iteration"_a = phase.through_iteration,
                               "threshold"_a = phase.threshold,
                               "positive_probability"_a = phase.positive_probability,
                               "positive_scale"_a = phase.positive_scale,
                               "negative_scale"_a = phase.negative_scale));
    }
    return py::dict("schema_version"_a = parameters.schema_version,
                    "max_iterations"_a = parameters.max_iterations,
                    "llr_clip"_a = parameters.llr_clip,
                    "memory"_a = py::dict(
                        "warmup_iterations"_a = memory.warmup_iterations,
                        "mean_window"_a = memory.mean_window,
                        "absolute_window"_a = memory.absolute_window,
                        "recompute_interval"_a = memory.recompute_interval,
                        "prior_coefficient"_a = memory.prior_coefficient,
                        "oscillation_coefficient"_a = memory.oscillation_coefficient,
                        "destination_history_weight"_a = memory.destination_history_weight),
                    "offset"_a = py::dict("enabled"_a = offset.enabled,
                                         "first_iteration"_a = offset.first_iteration,
                                         "period"_a = offset.period,
                                         "window"_a = offset.window,
                                         "phases"_a = phases),
                    "rng_seed"_a = parameters.rng_seed);
}

mero::Parameters parse_parameters(const py::dict& data) {
    const auto memory = data["memory"].cast<py::dict>();
    const auto offset = data["offset"].cast<py::dict>();
    const auto phase_data = offset["phases"].cast<py::sequence>();
    std::vector<mero::OffsetPhase> phases;
    phases.reserve(py::len(phase_data));
    for (const auto item : phase_data) {
        const auto phase = item.cast<py::dict>();
        phases.push_back({phase["through_iteration"].cast<std::optional<std::uint32_t>>(),
                          phase["threshold"].cast<double>(),
                          phase["positive_probability"].cast<double>(),
                          phase["positive_scale"].cast<double>(),
                          phase["negative_scale"].cast<double>()});
    }
    return {
        data["schema_version"].cast<std::uint32_t>(),
        data["max_iterations"].cast<std::uint32_t>(),
        data["llr_clip"].cast<double>(),
        {memory["warmup_iterations"].cast<std::uint32_t>(),
         memory["mean_window"].cast<std::uint32_t>(),
         memory["absolute_window"].cast<std::uint32_t>(),
         memory["recompute_interval"].cast<std::uint32_t>(),
         memory["prior_coefficient"].cast<double>(),
         memory["oscillation_coefficient"].cast<double>(),
         memory["destination_history_weight"].cast<double>()},
        {offset["enabled"].cast<bool>(),
         offset["first_iteration"].cast<std::uint32_t>(),
         offset["period"].cast<std::uint32_t>(),
         offset["window"].cast<std::uint32_t>(),
         std::move(phases)},
        data["rng_seed"].cast<std::uint64_t>(),
    };
}

void require_layout(const py::array& array, int ndim, const char* name) {
    if (array.ndim() != ndim || !(array.flags() & py::array::c_style)) {
        throw py::value_error(std::string(name) + " must have " + std::to_string(ndim) +
                              " dimensions and be C-contiguous");
    }
}

template <class T>
const T* vector_data(const py::array& array, const char* name) {
    require_layout(array, 1, name);
    if (!array.dtype().equal(py::dtype::of<T>())) {
        throw py::type_error(std::string(name) + " must have the expected native-endian dtype");
    }
    const auto* data = array.data();
    if (array.size() && reinterpret_cast<std::uintptr_t>(data) % alignof(T)) {
        throw py::value_error(std::string(name) + " must be aligned");
    }
    return static_cast<const T*>(data);
}

mero::CsrMatrixView matrix_view(const py::array& offsets, const py::array& indices,
                                std::uint64_t variables, const char* offsets_name,
                                const char* indices_name) {
    const auto* offset_data = vector_data<std::uint64_t>(offsets, offsets_name);
    const auto* index_data = vector_data<std::uint32_t>(indices, indices_name);
    if (!offsets.size()) {
        throw py::value_error(std::string(offsets_name) + " must contain the initial zero offset");
    }
    return {static_cast<std::uint64_t>(offsets.size() - 1), variables, offset_data, index_data,
            static_cast<std::uint64_t>(indices.size())};
}

std::unique_ptr<mero::Decoder> new_decoder(const py::array& check_offsets,
                                           const py::array& check_indices,
                                           const py::array& observable_offsets,
                                           const py::array& observable_indices,
                                           const py::array& prior, const py::dict& data,
                                           const std::string& prior_format,
                                           std::optional<std::size_t> max_workspace_bytes) {
    mero::PriorFormat format;
    if (prior_format == "probability") {
        format = mero::PriorFormat::probability;
    } else if (prior_format == "llr") {
        format = mero::PriorFormat::llr;
    } else {
        throw py::value_error("prior_format must be 'probability' or 'llr'");
    }

    const auto* prior_data = vector_data<double>(prior, "prior");
    const auto variables = static_cast<std::uint64_t>(prior.size());
    const auto checks = matrix_view(check_offsets, check_indices, variables,
                                    "check_offsets", "check_indices");
    const auto observables = matrix_view(observable_offsets, observable_indices, variables,
                                         "observable_offsets", "observable_indices");
    return std::make_unique<mero::Decoder>(checks, observables, prior_data, format,
                                            parse_parameters(data), max_workspace_bytes);
}

template <class T>
std::size_t array_bytes(std::size_t rows, std::size_t width = 1) {
    return mero::planned_bytes<T>(mero::checked_product(rows, width));
}

const std::uint8_t* syndrome_data(const py::array& syndromes, int ndim, bool bit_packed) {
    require_layout(syndromes, ndim, "syndrome input");
    const auto dtype = syndromes.dtype();
    if (!dtype.equal(py::dtype::of<std::uint8_t>()) &&
        (bit_packed || !dtype.equal(py::dtype::of<bool>()))) {
        throw py::type_error(bit_packed ? "packed syndromes must have dtype uint8"
                                       : "unpacked syndromes must have dtype bool or uint8");
    }
    return static_cast<const std::uint8_t*>(syndromes.data());
}

py::tuple decode(mero::Decoder& decoder, const py::array& syndrome, std::uint64_t shot_id,
                 bool get_detail) {
    const auto* input = syndrome_data(syndrome, 1, false);
    const auto& graph = decoder.graph();
    if (static_cast<std::size_t>(syndrome.shape(0)) != graph.num_checks()) {
        throw py::value_error("syndrome length does not match the decoder's check matrix");
    }
    const auto variables = graph.num_variables();
    const auto observables = graph.num_observables();
    const auto bytes = mero::checked_add(array_bytes<std::uint8_t>(observables),
                                         get_detail ? array_bytes<double>(variables) : 0);
    if (bytes > static_cast<std::size_t>(std::numeric_limits<py::ssize_t>::max())) {
        throw std::length_error("MERO-BP result byte count exceeds the NumPy size limit");
    }

    py::array_t<bool> estimated(static_cast<py::ssize_t>(observables));
    auto* estimated_data = reinterpret_cast<std::uint8_t*>(estimated.mutable_data());
    py::object marginals = py::none();
    double* marginal_data = nullptr;
    if (get_detail) {
        py::array_t<double> owned(static_cast<py::ssize_t>(variables));
        marginal_data = owned.mutable_data();
        marginals = std::move(owned);
    }
    mero::ShotStatus status;
    {
        py::gil_scoped_release release;
        status = decoder.decode(input, shot_id, estimated_data, marginal_data);
    }
    estimated.attr("setflags")(false);
    if (get_detail) {
        marginals.attr("setflags")(false);
    }
    return py::make_tuple(std::move(estimated), status.correction_weight, status.iterations,
                          status.converged, std::move(marginals));
}

py::tuple decode_batch(mero::Decoder& decoder, const py::array& syndromes,
                       const py::array& shot_ids, bool bit_packed, bool output_bit_packed,
                       bool get_detail) {
    const auto* input = syndrome_data(syndromes, 2, bit_packed);
    const auto byte_dtype = py::dtype::of<std::uint8_t>();
    const auto bool_dtype = py::dtype::of<bool>();
    const auto& graph = decoder.graph();
    const auto checks = graph.num_checks();
    const auto input_width = bit_packed ? mero::packed_width(checks) : checks;
    if (static_cast<std::size_t>(syndromes.shape(1)) != input_width) {
        throw py::value_error("syndrome width does not match the decoder's check matrix");
    }
    const auto* ids = vector_data<std::uint64_t>(shot_ids, "shot_ids");
    const auto shots = syndromes.shape(0);
    if (shot_ids.size() != shots) {
        throw py::value_error("shot_ids must contain one ID per syndrome");
    }

    const auto nshots = static_cast<std::size_t>(shots);
    const auto output_width = output_bit_packed ? mero::packed_width(graph.num_observables())
                                                : graph.num_observables();
    const auto variables = graph.num_variables();
    auto output_bytes = array_bytes<std::uint8_t>(nshots, output_width);
    output_bytes = mero::checked_add(output_bytes, array_bytes<double>(nshots));
    output_bytes = mero::checked_add(output_bytes, array_bytes<std::uint32_t>(nshots));
    output_bytes = mero::checked_add(output_bytes, array_bytes<std::uint8_t>(nshots));
    if (get_detail) {
        output_bytes = mero::checked_add(output_bytes, array_bytes<double>(nshots, variables));
    }
    if (output_bytes > static_cast<std::size_t>(std::numeric_limits<py::ssize_t>::max())) {
        throw std::length_error("MERO-BP result byte count exceeds the NumPy size limit");
    }

    py::array estimated(output_bit_packed ? byte_dtype : bool_dtype,
                        py::array::ShapeContainer{shots, static_cast<py::ssize_t>(output_width)});
    py::array_t<double> weights(shots);
    py::array_t<std::uint32_t> iterations(shots);
    py::array_t<bool> converged(shots);
    py::object marginals = py::none();
    double* marginal_data = nullptr;
    if (get_detail) {
        const py::array::ShapeContainer shape{shots, static_cast<py::ssize_t>(variables)};
        py::array_t<double> owned(shape);
        marginal_data = owned.mutable_data();
        marginals = std::move(owned);
    }
    auto* estimated_data = static_cast<std::uint8_t*>(estimated.mutable_data());
    auto* weight_data = weights.mutable_data();
    auto* iteration_data = iterations.mutable_data();
    auto* converged_data = reinterpret_cast<std::uint8_t*>(converged.mutable_data());
    static_assert(sizeof(bool) == sizeof(std::uint8_t), "NumPy bool buffers use one byte");
    {
        py::gil_scoped_release release;
        decoder.decode_batch(nshots, input, ids, bit_packed, output_bit_packed, estimated_data,
                             weight_data, iteration_data, converged_data, marginal_data);
    }
    estimated.attr("setflags")(false);
    weights.attr("setflags")(false);
    iterations.attr("setflags")(false);
    converged.attr("setflags")(false);
    if (get_detail) {
        marginals.attr("setflags")(false);
    }
    return py::make_tuple(std::move(estimated), std::move(weights), std::move(iterations),
                          std::move(converged), std::move(marginals));
}

template <class T>
py::array_t<T> owned_vector(const std::vector<T>& values) {
    py::array_t<T> out(values.size());
    std::copy(values.begin(), values.end(), out.mutable_data());
    out.attr("setflags")(false);
    return out;
}

std::unique_ptr<mero::StudyDecoder> new_study(
    const py::array& hptr, const py::array& hcol, const py::array& optr,
    const py::array& ocol, const py::array& prior, const py::dict& data,
    mero::StudyMemory memory, double constant, bool tilt, bool ramp, bool diagnostics) {
    auto options = mero::StudyOptions{memory, constant, tilt, ramp, diagnostics,
                                      parse_parameters(data)};
    const auto n = static_cast<std::uint64_t>(prior.size());
    const auto checks = matrix_view(hptr, hcol, n, "check_offsets", "check_indices");
    const auto observables = matrix_view(optr, ocol, n, "observable_offsets", "observable_indices");
    return std::make_unique<mero::StudyDecoder>(checks, observables,
        vector_data<double>(prior, "prior"), mero::PriorFormat::probability, options);
}

void bind_study(py::module_& module) {
    using namespace mero;
    py::enum_<StudyMemory>(module, "StudyMemory")
        .value("none", StudyMemory::none)
        .value("constant", StudyMemory::constant)
        .value("adaptive", StudyMemory::adaptive)
        .value("track", StudyMemory::track)
        .value("pulse", StudyMemory::pulse);
    py::enum_<StudyOrder>(module, "StudyOrder")
        .value("fixed", StudyOrder::fixed)
        .value("alternating", StudyOrder::alternating)
        .value("random", StudyOrder::random);
    py::class_<SchedulePlan>(module, "SchedulePlan")
        .def_property_readonly("depth", &SchedulePlan::depth);
    py::class_<DecoderStateSnapshot>(module, "DecoderStateSnapshot");
    // Study calls retain the GIL to serialize each state access. Independent
    // worker processes parallelize blocks and never share a mutable decoder.
    py::class_<StudyDecoder>(module, "StudyDecoder")
        .def(py::init(&new_study))
        .def("plan", [](const StudyDecoder& d,
                       std::vector<std::vector<std::uint32_t>> layers, StudyOrder order) {
            return SchedulePlan(d.graph(), std::move(layers), order);
        }, py::keep_alive<0, 1>())
        .def("reset", [](StudyDecoder& d, const py::array& syndrome, std::uint64_t id) {
            const auto* data = syndrome_data(syndrome, 1, false);
            if (static_cast<std::size_t>(syndrome.size()) != d.graph().num_checks()) {
                throw py::value_error("wrong syndrome width");
            }
            d.reset(data, id);
        }, "syndrome"_a.noconvert(), "shot_id"_a)
        .def("run", &StudyDecoder::run, "plan"_a, "sweeps"_a, "stop_on_valid"_a = true)
        .def("snapshot", &StudyDecoder::snapshot, py::keep_alive<0, 1>())
        .def("restore", &StudyDecoder::restore)
        .def("continue_valid", [](StudyDecoder& d, const SchedulePlan& plan,
                                  std::uint32_t budget, bool adaptive) {
            const auto work = continue_valid(d, plan, budget, adaptive);
            return py::make_tuple(work.iterations, work.depth);
        })
        .def("metrics", [](const StudyDecoder& d) {
            const auto& s = d.state();
            return py::make_tuple(s.converged, s.iterations, s.depth, s.cost, s.min_abs, s.hist);
        })
        .def("candidate", [](const StudyDecoder& d) {
            const auto& s = d.state();
            return py::make_tuple(owned_vector(s.hard), owned_vector(s.observables));
        })
        .def("diagnostics", [](const StudyDecoder& d) {
            const auto& s = d.state();
            return py::make_tuple(owned_vector(s.active), owned_vector(s.run));
        })
        .def("marginal", [](const StudyDecoder& d) {
            return owned_vector(d.state().marginal);
        });
}

}  // namespace

PYBIND11_MODULE(_core, module) {
    bind_study(module);
    module.def("default_parameters", [] { return parameters_dict(mero::Parameters{}); });
    module.def("validate_parameters",
               [](const py::dict& data) { parse_parameters(data).validate(); },
               py::arg("parameters"));
    py::class_<mero::Decoder>(module, "Decoder")
        .def(py::init(&new_decoder), py::arg("check_offsets").noconvert(),
             py::arg("check_indices").noconvert(), py::arg("observable_offsets").noconvert(),
             py::arg("observable_indices").noconvert(), py::arg("prior").noconvert(),
             py::arg("parameters"), py::arg("prior_format"),
             py::arg("max_workspace_bytes") = py::none())
        .def("decode", &decode, py::arg("syndrome").noconvert(), py::arg("shot_id"),
             py::arg("get_detail"))
        .def("decode_batch", &decode_batch, py::arg("syndromes").noconvert(),
             py::arg("shot_ids").noconvert(), py::arg("bit_packed"), py::arg("output_bit_packed"),
             py::arg("get_detail"))
        .def("working_memory_bytes", &mero::Decoder::working_memory_bytes)
        .def("memory_breakdown", [](const mero::Decoder& decoder) {
            py::dict result;
            for (const auto& [name, bytes] : decoder.memory_breakdown()) {
                result[name] = bytes;
            }
            return result;
        });
}
