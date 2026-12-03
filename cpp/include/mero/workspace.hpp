#pragma once

#include "mero/graph.hpp"
#include "mero/memory.hpp"
#include "mero/prior_offset.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace mero {

struct Workspace {
    Workspace(const Graph& graph, const Parameters& parameters,
              std::optional<std::size_t> budget);
    static std::size_t planned_bytes(std::size_t checks, std::size_t variables,
                                     std::size_t edges, std::size_t observables,
                                     std::size_t max_degree, const Parameters& parameters);
    void reset(const Graph& graph, const double* prior);
    void reset_initial(const double* prior);

    std::vector<double> v2c;
    std::vector<double> c2v;
    std::vector<double> edge_history;
    std::vector<double> marginal;
    std::vector<double> prefix;
    std::vector<std::uint8_t> hard;
    std::vector<std::uint8_t> unpacked_syndrome;
    std::vector<std::uint8_t> unpacked_observables;
    MarginalHistory history;
    PriorOffset offsets;

private:
    Workspace(const Graph& graph, const Parameters& parameters, BufferBudget budget);
};

}  // namespace mero
