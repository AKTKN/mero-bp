// Optional shot-level runner only. Each thread owns a separate serial engine.
#include "mero/study.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <omp.h>

#include <algorithm>
#include <exception>
#include <memory>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace py = pybind11;

namespace {

py::tuple batch(const std::vector<mero::StudyDecoder*>& engines,
                const std::vector<const mero::SchedulePlan*>& plans,
                py::array_t<std::uint8_t, py::array::c_style> input,
                py::array_t<std::uint64_t, py::array::c_style> ids,
                std::uint32_t cap) {
    if (engines.empty() || plans.size() != engines.size() ||
        engines.size() > static_cast<std::size_t>(omp_get_num_procs()) ||
        std::unordered_set<mero::StudyDecoder*>(engines.begin(), engines.end()).size() != engines.size())
        throw std::invalid_argument("one independent decoder per available worker is required");
    for (std::size_t i = 0; i < engines.size(); ++i) {
        if (!engines[i] || !plans[i]) throw std::invalid_argument("null decoder or plan");
    }
    const auto& graph = engines.front()->graph();
    const auto m = graph.num_checks(), k = graph.num_observables();
    for (auto* d : engines) {
        if (d->graph().num_checks() != m || d->graph().num_observables() != k)
            throw std::invalid_argument("inconsistent graph dimensions");
    }
    if (!cap || input.ndim() != 2 || static_cast<std::size_t>(input.shape(1)) != m ||
        ids.ndim() != 1 || ids.size() != input.shape(0) ||
        reinterpret_cast<std::uintptr_t>(ids.data()) % alignof(std::uint64_t))
        throw std::invalid_argument("invalid study batch dimensions, alignment or cap");
    const auto n = ids.size();
    if (static_cast<std::size_t>(n) > (256u << 20) / (k + 13))
        throw std::length_error("study output larger than 256 MiB, supply a smaller chunk");
    py::array_t<std::uint8_t> predictions({n, static_cast<py::ssize_t>(k)});
    py::array_t<std::uint32_t> iterations(n);
    py::array_t<bool> valid(n);
    py::array_t<double> cost(n);
    auto* out = predictions.mutable_data();
    auto* steps = iterations.mutable_data();
    auto* ok = valid.mutable_data();
    auto* weights = cost.mutable_data();
    const auto* data = input.data();
    const auto* keys = ids.data();
    const auto count = static_cast<int>(engines.size());
    std::vector<std::exception_ptr> errors(count);
    // Keep the calling thread's GIL. Workers only touch native pointers, and
    // overlapping Python access to an engine would corrupt its trajectory.
#pragma omp parallel for num_threads(count) schedule(dynamic, 1)
    for (py::ssize_t i = 0; i < n; ++i) {
        const int worker = omp_get_thread_num();
        if (errors[worker]) continue;
        try {
            auto& d = *engines[worker];
            d.reset(m ? data + i * m : nullptr, keys[i]);
            d.run(*plans[worker], cap);
            const auto& s = d.state();
            if (k) std::copy(s.observables.begin(), s.observables.end(), out + i * k);
            steps[i] = s.iterations;
            ok[i] = s.converged;
            weights[i] = s.cost;
        } catch (...) {
            errors[worker] = std::current_exception();
        }
    }
    for (const auto& e : errors)
        if (e) std::rethrow_exception(e);
    return py::make_tuple(predictions, iterations, valid, cost);
}

}  // namespace

PYBIND11_MODULE(_study_parallel, m) {
    m.def("study_batch", &batch, py::arg("engines"), py::arg("plans"),
          py::arg("syndromes").noconvert(), py::arg("ids").noconvert(), py::arg("cap"));
}
