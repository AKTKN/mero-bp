#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace mero {

// Borrowed canonical CSR topology. Each offset array has rows + 1 entries,
// and the column index array has nonzeros entries. All stored values are one.
struct CsrMatrixView {
    std::uint64_t rows;
    std::uint64_t columns;
    const std::uint64_t* offsets;
    const std::uint32_t* indices;
    std::uint64_t nonzeros;
};

struct GraphMemory {
    std::size_t check_offsets;
    std::size_t edge_variables;
    std::size_t variable_offsets;
    std::size_t variable_edges;
    std::size_t observable_offsets;
    std::size_t observable_variables;

    std::size_t total() const noexcept;
};

class Graph {
public:
    Graph(CsrMatrixView checks, CsrMatrixView observables,
          std::optional<std::size_t> max_bytes = std::nullopt);

    // Validate dimensions and compute requested vector bytes without accessing
    // the caller's offset or index buffers.
    static std::size_t planned_bytes(CsrMatrixView checks, CsrMatrixView observables);

    std::size_t num_checks() const noexcept { return check_offsets_.size() - 1; }
    std::size_t num_variables() const noexcept { return variable_offsets_.size() - 1; }
    std::size_t num_observables() const noexcept { return observable_offsets_.size() - 1; }
    std::size_t num_edges() const noexcept { return edge_variables_.size(); }
    std::size_t max_variable_degree() const noexcept { return max_variable_degree_; }

    const std::vector<std::uint64_t>& check_offsets() const noexcept { return check_offsets_; }
    const std::vector<std::uint32_t>& edge_variables() const noexcept { return edge_variables_; }
    const std::vector<std::uint64_t>& variable_offsets() const noexcept { return variable_offsets_; }
    const std::vector<std::uint32_t>& variable_edges() const noexcept { return variable_edges_; }
    const std::vector<std::uint64_t>& observable_offsets() const noexcept { return observable_offsets_; }
    const std::vector<std::uint32_t>& observable_variables() const noexcept { return observable_variables_; }

    GraphMemory memory_breakdown() const noexcept;
    std::size_t memory_bytes() const noexcept { return memory_breakdown().total(); }

private:
    std::vector<std::uint64_t> check_offsets_;
    std::vector<std::uint32_t> edge_variables_;
    std::vector<std::uint64_t> variable_offsets_;
    std::vector<std::uint32_t> variable_edges_;
    std::vector<std::uint64_t> observable_offsets_;
    std::vector<std::uint32_t> observable_variables_;
    std::size_t max_variable_degree_ = 0;
};

}  // namespace mero
