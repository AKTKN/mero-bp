#include "mero/decoder.hpp"

#include "mero/capacity.hpp"
#include "mero/check_update.hpp"
#include "mero/hard_decision.hpp"
#include "mero/rng.hpp"
#include "mero/variable_update.hpp"

#include <algorithm>
#include <stdexcept>

namespace mero {
namespace {

class BusyGuard {
public:
    explicit BusyGuard(std::atomic_flag& flag) : flag_(flag) {
        if (flag_.test_and_set(std::memory_order_acquire)) {
            throw std::runtime_error("MERO-BP decoder instance is already decoding");
        }
    }

    ~BusyGuard() { flag_.clear(std::memory_order_release); }
    BusyGuard(const BusyGuard&) = delete;
    BusyGuard& operator=(const BusyGuard&) = delete;

private:
    std::atomic_flag& flag_;
};

std::size_t validated_graph_budget(CsrMatrixView checks, CsrMatrixView observables,
                                   const Parameters& parameters, std::optional<std::size_t> cap) {
    parameters.validate();
    const auto graph_bytes = Graph::planned_bytes(checks, observables);
    const auto variables = static_cast<std::size_t>(checks.columns);
    const auto edges = static_cast<std::size_t>(checks.nonzeros);
    const auto base = checked_add(mero::planned_bytes<double>(variables),
                                  mero::planned_bytes<OffsetPhase>(parameters.offset.phases.size()));
    const auto workspace_without_prefix =
        Workspace::planned_bytes(checks.rows, variables, edges, observables.rows, 0, parameters);
    const auto other_bytes = checked_add(base, workspace_without_prefix);
    const auto draft = checked_add(graph_bytes, other_bytes);
    check_workspace_budget(draft, cap);
    const auto upper_degree = std::min<std::size_t>(checks.rows, edges);
    auto peak_degree = upper_degree;
    if (cap && checked_add(draft, mero::planned_bytes<double>(upper_degree)) > *cap) {
        // Refine the exact bound near a limit. These constructor-only counts
        // are released before any of the retained topology arrays are built.
        if (!checks.indices && edges) {
            throw std::invalid_argument("nonempty CSR needs a column index buffer");
        }
        std::vector<std::uint32_t> degree(variables);
        peak_degree = 0;
        for (std::size_t edge = 0; edge < edges; ++edge) {
            const auto column = checks.indices[edge];
            if (column >= variables) {
                throw std::invalid_argument("CSR column index is out of range");
            }
            peak_degree = std::max<std::size_t>(peak_degree, ++degree[column]);
        }
    }
    const auto remaining_bytes = checked_add(other_bytes, mero::planned_bytes<double>(peak_degree));
    check_workspace_budget(checked_add(graph_bytes, remaining_bytes), cap);
    return cap ? *cap - remaining_bytes : graph_bytes;
}

std::optional<std::size_t> remaining_budget(const Graph& graph, const Parameters& parameters,
                                            std::optional<std::size_t> limit,
                                            std::size_t already_allocated = 0) {
    BufferBudget budget(limit);
    budget.charge(graph.memory_bytes());
    budget.charge(capacity_bytes(parameters.offset.phases));
    budget.charge(already_allocated);
    return budget.remaining();
}

template <class T>
T* row_pointer(T* pointer, std::size_t row, std::size_t width) {
    return width && pointer ? pointer + row * width : pointer;
}

}  // namespace

Decoder::Decoder(CsrMatrixView checks, CsrMatrixView observables, const double* prior,
                 PriorFormat format, const Parameters& parameters,
                 std::optional<std::size_t> max_workspace_bytes)
    : graph_(checks, observables, validated_graph_budget(checks, observables, parameters,
                                                         max_workspace_bytes)),
      parameters_(parameters),
      prior_(BufferBudget(remaining_budget(graph_, parameters_, max_workspace_bytes))
                 .allocate<double>(graph_.num_variables())),
      workspace_(graph_, parameters_,
                 remaining_budget(graph_, parameters_, max_workspace_bytes, capacity_bytes(prior_))) {
    if (!prior && !prior_.empty()) {
        throw std::invalid_argument("nonempty MERO-BP graph requires a prior buffer");
    }
    for (std::size_t variable = 0; variable < prior_.size(); ++variable) {
        prior_[variable] = prior_log_odds(prior[variable], format);
    }
    check_workspace_budget(working_memory_bytes(), max_workspace_bytes);
}

ShotStatus Decoder::decode(const std::uint8_t* syndrome, std::uint64_t shot_id,
                           std::uint8_t* observables, double* marginals,
                           const DecodeProbe* probe, void* probe_context) {
    const BusyGuard guard(busy_);
    return decode_shot(syndrome, shot_id, observables, marginals, probe, probe_context);
}

ShotStatus Decoder::decode_shot(const std::uint8_t* syndrome, std::uint64_t shot_id,
                                std::uint8_t* observables, double* marginals,
                                const DecodeProbe* probe, void* probe_context) {
    if (!syndrome && graph_.num_checks()) {
        throw std::invalid_argument("nonempty MERO-BP graph requires a syndrome buffer");
    }
    bool converged = true;
    for (std::size_t check = 0; check < graph_.num_checks(); ++check) {
        if (syndrome[check] > 1) {
            throw std::invalid_argument("syndrome must be binary");
        }
        converged = converged && syndrome[check] == 0;
    }

    auto& state = workspace_;
    std::uint32_t completed = 0;
    if (converged || !parameters_.max_iterations) {
        state.reset_initial(prior_.data());
    } else {
        state.reset(graph_, prior_.data());
        const auto shot_key = make_shot_key(parameters_.rng_seed, shot_id);
        const auto& offsets = graph_.variable_offsets();
        const auto* edges = graph_.variable_edges().data();
        for (std::uint64_t iteration = 1; iteration <= parameters_.max_iterations; ++iteration) {
            state.offsets.begin_iteration(iteration, prior_.data(), shot_key);
            check_update(graph_, syndrome, state.v2c.data(), parameters_.llr_clip, state.c2v.data());
            for (std::size_t variable = 0; variable < graph_.num_variables(); ++variable) {
                const double old_marginal = state.marginal[variable];
                const auto gamma = memory_strength(iteration, prior_[variable],
                                                   state.history.statistics(variable), parameters_.memory);
                const auto degree = offsets[variable + 1] - offsets[variable];
                double positive;
                double negative;
                update_variable(degree ? edges + offsets[variable] : nullptr, degree,
                                state.c2v.data(), state.edge_history.data(), state.v2c.data(),
                                state.prefix.data(), prior_[variable], old_marginal, gamma,
                                state.offsets.value(variable), parameters_.memory.destination_history_weight,
                                parameters_.llr_clip, state.marginal[variable], positive, negative);
                state.history.record(iteration, variable, state.marginal[variable]);
                state.offsets.record(variable, state.marginal[variable], positive, negative);
            }
            hard_decisions(state.marginal.data(), state.marginal.size(), state.hard.data());
            completed = static_cast<std::uint32_t>(iteration);
            if (probe) {
                probe(completed, state.marginal.data(), state.v2c.data(),
                      state.c2v.data(), state.edge_history.data(), state.hard.data(), probe_context);
            }
            converged = syndrome_matches(graph_, state.hard.data(), syndrome);
            if (converged) {
                break;
            }
        }
    }

    if (observables) {
        multiply_gf2(graph_.observable_offsets().data(), graph_.observable_variables().data(),
                     graph_.num_observables(), state.hard.data(), observables);
    }
    if (marginals && !state.marginal.empty()) {
        std::copy(state.marginal.begin(), state.marginal.end(), marginals);
    }
    return {correction_weight(prior_.data(), state.hard.data(), prior_.size()), completed, converged};
}

void Decoder::decode_batch(std::size_t shots, const std::uint8_t* syndromes, const std::uint64_t* shot_ids,
                           bool packed_input, bool packed_output, std::uint8_t* observables,
                           double* weights, std::uint32_t* iterations, std::uint8_t* converged,
                           double* marginals) {
    const BusyGuard guard(busy_);
    if (!shots) {
        return;
    }
    const auto checks = graph_.num_checks();
    const auto predictions = graph_.num_observables();
    const auto input_width = packed_input ? packed_width(checks) : checks;
    const auto output_width = packed_output ? packed_width(predictions) : predictions;
    planned_bytes<std::uint8_t>(checked_product(shots, input_width));
    planned_bytes<std::uint8_t>(checked_product(shots, output_width));
    planned_bytes<std::uint64_t>(shots);
    if (marginals) {
        planned_bytes<double>(checked_product(shots, graph_.num_variables()));
    }
    if ((input_width && !syndromes) || (output_width && !observables) ||
        !weights || !iterations || !converged || !shot_ids) {
        throw std::invalid_argument("MERO-BP batch needs buffers for its input and requested output");
    }
    for (std::size_t shot = 0; shot < shots; ++shot) {
        auto input = row_pointer(syndromes, shot, input_width);
        auto* predicted = row_pointer(observables, shot, output_width);
        auto* unpacked_predicted = packed_output ? workspace_.unpacked_observables.data() : predicted;
        if (packed_input && checks) {
            if (checks % 8 && input[input_width - 1] >> (checks % 8)) {
                throw std::invalid_argument("packed syndrome padding bits must be zero");
            }
            auto& unpacked = workspace_.unpacked_syndrome;
            for (std::size_t bit = 0; bit < checks; ++bit) {
                unpacked[bit] = (input[bit / 8] >> (bit % 8)) & 1;
            }
            input = unpacked.data();
        }
        const auto status = decode_shot(input, shot_ids[shot], unpacked_predicted,
                                        row_pointer(marginals, shot, graph_.num_variables()),
                                        nullptr, nullptr);
        if (packed_output) {
            pack_bits(unpacked_predicted, predictions, predicted);
        }
        weights[shot] = status.correction_weight;
        iterations[shot] = status.iterations;
        converged[shot] = status.converged;
    }
}

std::array<std::pair<const char*, std::size_t>, 25> Decoder::memory_breakdown() const {
    const auto graph = graph_.memory_breakdown();
    const auto offset = workspace_.offsets.memory_breakdown();
    return {{
        {"check_offsets", graph.check_offsets},
        {"edge_variables", graph.edge_variables},
        {"variable_offsets", graph.variable_offsets},
        {"variable_edges", graph.variable_edges},
        {"observable_offsets", graph.observable_offsets},
        {"observable_variables", graph.observable_variables},
        {"prior", capacity_bytes(prior_)},
        {"parameter_phases", capacity_bytes(parameters_.offset.phases)},
        {"v2c", capacity_bytes(workspace_.v2c)},
        {"c2v", capacity_bytes(workspace_.c2v)},
        {"edge_history", capacity_bytes(workspace_.edge_history)},
        {"marginal", capacity_bytes(workspace_.marginal)},
        {"prefix", capacity_bytes(workspace_.prefix)},
        {"hard", capacity_bytes(workspace_.hard)},
        {"unpacked_syndrome", capacity_bytes(workspace_.unpacked_syndrome)},
        {"unpacked_observables", capacity_bytes(workspace_.unpacked_observables)},
        {"mean_ring", capacity_bytes(workspace_.history.mean_ring())},
        {"absolute_ring", capacity_bytes(workspace_.history.absolute_ring())},
        {"mean_sum", capacity_bytes(workspace_.history.mean_sum())},
        {"absolute_sum", capacity_bytes(workspace_.history.absolute_sum())},
        {"offset_values", offset.values},
        {"offset_marginal_history", offset.marginal_history},
        {"offset_positive_history", offset.positive_history},
        {"offset_negative_history", offset.negative_history},
        {"offset_phases", offset.phases},
    }};
}

std::size_t Decoder::working_memory_bytes() const {
    std::size_t bytes = 0;
    for (const auto& entry : memory_breakdown()) {
        bytes = checked_add(bytes, entry.second);
    }
    return bytes;
}

}  // namespace mero
