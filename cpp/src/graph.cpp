#include "mero/graph.hpp"

#include "mero/capacity.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace mero {
namespace {

template <typename T>
std::size_t array_bytes(std::uint64_t count) {
    if (count > std::numeric_limits<std::size_t>::max()) {
        throw std::length_error("sparse graph buffer exceeds size_t");
    }
    return mero::planned_bytes<T>(static_cast<std::size_t>(count));
}

void validate_csr(CsrMatrixView matrix) {
    if (matrix.offsets == nullptr || (matrix.nonzeros != 0 && matrix.indices == nullptr)) {
        throw std::invalid_argument("CSR offsets and nonempty indices require input buffers");
    }
    if (matrix.offsets[0] != 0 || matrix.offsets[matrix.rows] != matrix.nonzeros) {
        throw std::invalid_argument("invalid CSR first or last offset");
    }
    for (std::uint64_t row = 0; row < matrix.rows; ++row) {
        const auto start = matrix.offsets[row];
        const auto end = matrix.offsets[row + 1];
        if (start > end || end > matrix.nonzeros) {
            throw std::invalid_argument("CSR offsets must be nondecreasing and within the index buffer");
        }
        for (auto edge = start; edge < end; ++edge) {
            if (matrix.indices[edge] >= matrix.columns) {
                throw std::invalid_argument("CSR column index is out of range");
            }
            if (edge > start && matrix.indices[edge - 1] >= matrix.indices[edge]) {
                throw std::invalid_argument("CSR column indices must be sorted and unique within a row");
            }
        }
    }
}

}  // namespace

std::size_t GraphMemory::total() const noexcept {
    return check_offsets + edge_variables + variable_offsets + variable_edges +
           observable_offsets + observable_variables;
}

std::size_t Graph::planned_bytes(CsrMatrixView checks, CsrMatrixView observables) {
    if (checks.columns != observables.columns) {
        throw std::invalid_argument("check and observable matrices must have the same number of columns");
    }
    constexpr auto id_max = std::numeric_limits<std::uint32_t>::max();
    if (checks.rows > id_max || checks.columns > id_max || observables.rows > id_max ||
        checks.nonzeros > id_max) {
        throw std::length_error("matrix dimensions and check edge count must fit in uint32");
    }
    // These products fit uint64 after the dimension checks above.
    if (checks.nonzeros > checks.rows * checks.columns ||
        observables.nonzeros > observables.rows * observables.columns) {
        throw std::invalid_argument("CSR nonzero count exceeds the matrix size");
    }
    std::size_t bytes = array_bytes<std::uint64_t>(checks.rows + 1);
    bytes = checked_add(bytes, array_bytes<std::uint32_t>(checks.nonzeros));
    bytes = checked_add(bytes, array_bytes<std::uint64_t>(checks.columns + 1));
    bytes = checked_add(bytes, array_bytes<std::uint32_t>(checks.nonzeros));
    bytes = checked_add(bytes, array_bytes<std::uint64_t>(observables.rows + 1));
    return checked_add(bytes, array_bytes<std::uint32_t>(observables.nonzeros));
}

Graph::Graph(CsrMatrixView checks, CsrMatrixView observables, std::optional<std::size_t> max_bytes) {
    check_workspace_budget(planned_bytes(checks, observables), max_bytes);
    validate_csr(checks);
    validate_csr(observables);

    std::size_t used = 0;
    const auto allocate = [&](auto& values, std::uint64_t count) {
        using Value = typename std::decay_t<decltype(values)>::value_type;
        check_workspace_budget(checked_add(used, array_bytes<Value>(count)), max_bytes);
        values.resize(static_cast<std::size_t>(count));
        used = checked_add(used, capacity_bytes(values));
        check_workspace_budget(used, max_bytes);
    };
    allocate(check_offsets_, checks.rows + 1);
    allocate(edge_variables_, checks.nonzeros);
    allocate(variable_offsets_, checks.columns + 1);
    allocate(variable_edges_, checks.nonzeros);
    allocate(observable_offsets_, observables.rows + 1);
    allocate(observable_variables_, observables.nonzeros);

    std::copy_n(checks.offsets, check_offsets_.size(), check_offsets_.begin());
    std::copy_n(observables.offsets, observable_offsets_.size(), observable_offsets_.begin());
    if (checks.nonzeros != 0) {
        std::copy_n(checks.indices, edge_variables_.size(), edge_variables_.begin());
    }
    if (observables.nonzeros != 0) {
        std::copy_n(observables.indices, observable_variables_.size(), observable_variables_.begin());
    }

    for (const auto variable : edge_variables_) {
        ++variable_offsets_[static_cast<std::size_t>(variable) + 1];
    }
    for (std::size_t index = 1; index < variable_offsets_.size(); ++index) {
        const auto degree = static_cast<std::size_t>(variable_offsets_[index]);
        max_variable_degree_ = std::max(max_variable_degree_, degree);
        variable_offsets_[index] += variable_offsets_[index - 1];
    }

    // Use each row's start offset as its insertion cursor. Restore the offsets
    // from the end cursors after traversing all edges in check-major order.
    for (std::size_t edge = 0; edge < edge_variables_.size(); ++edge) {
        const auto variable = edge_variables_[edge];
        variable_edges_[variable_offsets_[variable]++] = static_cast<std::uint32_t>(edge);
    }
    for (std::size_t index = variable_offsets_.size() - 1; index > 0; --index) {
        variable_offsets_[index] = variable_offsets_[index - 1];
    }
    variable_offsets_[0] = 0;
}

GraphMemory Graph::memory_breakdown() const noexcept {
    return {capacity_bytes(check_offsets_), capacity_bytes(edge_variables_),
            capacity_bytes(variable_offsets_), capacity_bytes(variable_edges_),
            capacity_bytes(observable_offsets_), capacity_bytes(observable_variables_)};
}

}  // namespace mero
