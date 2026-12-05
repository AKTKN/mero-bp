#include "window.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;
using namespace sliding;
using namespace pybind11::literals;

namespace {

template <class T>
using Contiguous = py::array_t<T, py::array::c_style>;

template <class T>
std::vector<T> vector_of(const Contiguous<T>& a) {
    if (a.ndim() != 1) throw py::value_error("expected a one-dimensional contiguous array");
    return a.size() ? std::vector<T>(a.data(), a.data() + a.size()) : std::vector<T>();
}

py::tuple decode_batch(const Decoder& decoder, const Contiguous<std::uint8_t>& syndrome,
                       const Contiguous<std::uint64_t>& ids) {
    const auto checks = decoder.plan->topology->block.size();
    const auto windows = static_cast<py::ssize_t>(decoder.plan->windows.size());
    if (syndrome.ndim() != 2 || ids.ndim() != 1 || syndrome.shape(0) != ids.size() ||
        syndrome.shape(1) != static_cast<py::ssize_t>(checks) || ids.size() > 256) {
        throw py::value_error("expected aligned detector and shot-ID rows in a batch of at most 256");
    }
    const auto n = ids.size();
    py::array_t<std::uint64_t> endpoint({n, static_cast<py::ssize_t>(shot_fields)});
    py::array_t<std::uint32_t> window({n, windows, static_cast<py::ssize_t>(window_fields)});
    auto* end = endpoint.mutable_data();
    auto* per = window.mutable_data();
    const auto* bits = syndrome.data();
    const auto* keys = ids.data();
    std::size_t work_bytes = 0;
    if (n) {
        py::gil_scoped_release release;
        auto state = decoder.start(keys[0]);
        for (py::ssize_t j = 0; j < n; ++j) {
            if (j) decoder.restart(state, keys[j]);
            for (py::ssize_t i = 0; i < windows; ++i) {
                const auto result = decoder.advance(state, bits + j * checks);
                *per++ = result.iterations;
                *per++ = result.invalid_checks;
                *per++ = result.full_success;
            }
            write_result(state, end + j * shot_fields);
        }
        work_bytes = owned_work_bytes(state);
    }
    return py::make_tuple(std::move(endpoint), std::move(window), work_bytes);
}

py::dict state_data(const StreamState& s, bool detail) {
    std::vector<std::uint64_t> counters(shot_fields);
    write_result(s, counters.data());
    py::dict result("next_window"_a=s.next_window, "clock"_a=s.kernel.clock,
                    "metrics"_a=counters, "correction"_a=s.correction,
                    "residual"_a=s.residual, "state_bytes"_a=owned_work_bytes(s));
    if (detail) {
        result["v"] = s.kernel.v;
        result["c"] = s.kernel.c;
        result["marginal"] = s.kernel.marginal;
        result["hard"] = s.kernel.hard;
        py::list histories;
        for (const auto& n : s.kernel.node) {
            py::list intervals;
            for (std::size_t i = 0; i < n.filled; ++i) {
                const auto& v = n.slots[i];
                intervals.append(py::make_tuple(v.posterior, v.min_message, v.max_message, v.real));
            }
            histories.append(py::make_tuple(n.offset, n.gamma, std::move(intervals)));
        }
        result["history"] = std::move(histories);
    }
    return result;
}

} // namespace

PYBIND11_MODULE(_sliding_native, m) {
    m.attr("SHOT_FIELDS") = py::make_tuple(
        "predicted_mask", "invalid_commits", "invalid_checks", "total_iterations",
        "max_window_iterations", "c2v_outputs", "v2c_outputs", "pulses", "relay_resets",
        "real_history_samples", "padded_history_samples", "marginal_updates", "copied_bytes",
        "total_windows", "retired_checks");
    m.attr("WINDOW_FIELDS") = py::make_tuple("iterations", "invalid_checks", "full_success");
    py::enum_<Family>(m, "Family")
        .value("standard", Family::min_sum).value("prior_tilt", Family::prior_tilt)
        .value("relay", Family::relay);
    py::enum_<Mode>(m, "Mode")
        .value("cold", Mode::cold).value("messages", Mode::messages)
        .value("messages_global_clock", Mode::messages_global_clock).value("full_state", Mode::full_state)
        .value("marginal_seed", Mode::marginal_seed).value("full_state_boundary_reset", Mode::boundary_reset)
        .value("full_state_active", Mode::active);
    py::class_<Topology, std::shared_ptr<Topology>>(m, "Topology")
        .def(py::init([](const Contiguous<std::uint32_t>& offsets, const Contiguous<std::uint32_t>& vars,
                         const Contiguous<std::uint32_t>& full_checks, const Contiguous<std::uint32_t>& block,
                         const Contiguous<double>& prior, const Contiguous<std::uint64_t>& obs,
                         std::uint32_t nobs) {
            return std::make_shared<Topology>(vector_of(offsets), vector_of(vars), vector_of(full_checks),
                vector_of(block), vector_of(prior), vector_of(obs), nobs);
        }), "offsets"_a.noconvert(), "columns"_a.noconvert(), "global_checks"_a.noconvert(),
            "blocks"_a.noconvert(), "llr"_a.noconvert(), "observable_masks"_a.noconvert(), "observables"_a);
    py::class_<WindowPlan, std::shared_ptr<WindowPlan>>(m, "WindowPlan")
        .def(py::init<std::shared_ptr<Topology>, std::uint32_t, std::uint32_t>())
        .def("manifest", [](const WindowPlan& plan) {
            py::list result;
            for (const auto& w : plan.windows) {
                result.append(py::dict("start"_a=w.start, "right"_a=w.right, "commit_blocks"_a=w.commit_blocks,
                                       "retiring_checks"_a=w.retiring_checks, "edges"_a=w.graph.edge_var.size(),
                                       "checks"_a=w.graph.global_checks.size(), "variables"_a=w.graph.global_vars.size()));
            }
            return result;
        })
        .def("window_ids", [](const WindowPlan& plan, std::size_t index) {
            const auto& w = plan.windows.at(index);
            auto commits = w.commit_vars;
            for (auto& i : commits) i = w.graph.global_vars[i];
            return py::dict("checks"_a=w.graph.global_checks, "variables"_a=w.graph.global_vars,
                            "commits"_a=commits, "row_ptr"_a=w.graph.row_ptr, "edge_var"_a=w.graph.edge_var,
                            "prior_llr"_a=w.graph.prior, "old_rows"_a=w.old_rows, "old_edges"_a=w.old_edges);
        })
        .def("prepared_bytes", &prepared_work_bytes);
    py::class_<StreamState>(m, "StreamState")
        .def("snapshot", [](const StreamState& s) { return s; })
        .def("state", &state_data, "detail"_a=false);
    py::class_<Decoder>(m, "SlidingDecoder")
        .def(py::init<std::shared_ptr<WindowPlan>, Family, Mode, std::uint32_t, std::uint64_t>(),
             "plan"_a, "decoder_family"_a, "transfer_mode"_a, "cap"_a, "seed"_a=2026120604)
        .def("decode_batch", &decode_batch, "detectors"_a.noconvert(), "shot_ids"_a.noconvert())
        .def("start", &Decoder::start, "shot_id"_a, "correction"_a=false)
        .def("advance", [](const Decoder& decoder, StreamState& state, const Contiguous<std::uint8_t>& syndrome) {
            if (syndrome.ndim() != 1 ||
                static_cast<std::size_t>(syndrome.size()) != decoder.plan->topology->block.size())
                throw py::value_error("expected one selected detector vector");
            WindowResult res;
            {
                py::gil_scoped_release release;
                res = decoder.advance(state, syndrome.data());
            }
            return py::make_tuple(res.iterations, res.invalid_checks, res.full_success);
        }, "stream"_a, "detectors"_a.noconvert())
        .def("prepare_candidate", [](const Decoder& decoder, StreamState& stream,
                                     const Contiguous<std::uint8_t>& syndrome) {
            if (syndrome.ndim() != 1 ||
                static_cast<std::size_t>(syndrome.size()) != decoder.plan->topology->block.size())
                throw py::value_error("expected one selected detector vector");
            decoder.prepare_candidate(stream, syndrome.data());
            return stream.residual;
        }, "stream"_a, "detectors"_a.noconvert())
        .def("commit_candidate", [](const Decoder& decoder, StreamState& stream,
                                    const Contiguous<std::uint8_t>& candidate) {
            if (candidate.ndim() != 1) throw py::value_error("expected one candidate vector");
            return decoder.commit_candidate(stream, candidate.data(), candidate.size());
        }, "stream"_a, "candidate"_a.noconvert())
        .def("decode", [](const Decoder& decoder, const Contiguous<std::uint8_t>& syndrome,
                          std::uint64_t id, bool correction) {
            if (syndrome.ndim() != 1 ||
                static_cast<std::size_t>(syndrome.size()) != decoder.plan->topology->block.size())
                throw py::value_error("expected one selected detector vector");
            auto state = decoder.start(id, correction);
            {
                py::gil_scoped_release release;
                while (state.next_window < decoder.plan->windows.size())
                    decoder.advance(state, syndrome.data());
            }
            return state_data(state, false);
        }, "detectors"_a.noconvert(), "shot_id"_a, "correction"_a=false);
}
