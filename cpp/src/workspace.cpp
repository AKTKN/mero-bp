#include "mero/workspace.hpp"

#include "mero/capacity.hpp"

#include <algorithm>

namespace mero {

Workspace::Workspace(const Graph& graph, const Parameters& parameters,
                     std::optional<std::size_t> limit)
    : Workspace(graph, parameters, BufferBudget(limit)) {}

Workspace::Workspace(const Graph& graph, const Parameters& parameters, BufferBudget budget)
    : v2c(budget.allocate<double>(graph.num_edges())),
      c2v(budget.allocate<double>(graph.num_edges())),
      edge_history(budget.allocate<double>(graph.num_edges())),
      marginal(budget.allocate<double>(graph.num_variables())),
      prefix(budget.allocate<double>(graph.max_variable_degree())),
      hard(budget.allocate<std::uint8_t>(graph.num_variables())),
      unpacked_syndrome(budget.allocate<std::uint8_t>(graph.num_checks())),
      unpacked_observables(budget.allocate<std::uint8_t>(graph.num_observables())),
      history(graph.num_variables(), parameters.memory, budget.remaining()),
      offsets(graph.num_variables(), parameters.offset,
              (budget.charge(history.memory_bytes()), budget.remaining())) {}

std::size_t Workspace::planned_bytes(std::size_t checks, std::size_t variables,
                                     std::size_t edges, std::size_t observables,
                                     std::size_t max_degree, const Parameters& parameters) {
    const auto edge_bytes = checked_product(3, mero::planned_bytes<double>(edges));
    const auto floating = checked_add(edge_bytes, mero::planned_bytes<double>(variables));
    const auto bits = checked_add(mero::planned_bytes<std::uint8_t>(variables),
                                  checked_add(mero::planned_bytes<std::uint8_t>(checks),
                                              mero::planned_bytes<std::uint8_t>(observables)));
    const auto base = checked_add(checked_add(floating, bits), mero::planned_bytes<double>(max_degree));
    return checked_add(base,
                       checked_add(MarginalHistory::planned_bytes(variables, parameters.memory),
                                   PriorOffset::planned_bytes(variables, parameters.offset)));
}

void Workspace::reset_initial(const double* prior) {
    if (!marginal.empty()) {
        std::copy_n(prior, marginal.size(), marginal.begin());
    }
    std::fill(hard.begin(), hard.end(), 0);
}

void Workspace::reset(const Graph& graph, const double* prior) {
    reset_initial(prior);
    const auto& columns = graph.edge_variables();
    for (std::size_t edge = 0; edge < columns.size(); ++edge) {
        v2c[edge] = prior[columns[edge]];
    }
    std::fill(edge_history.begin(), edge_history.end(), 0.0);
    history.reset(prior);
    offsets.reset();
}

}  // namespace mero
