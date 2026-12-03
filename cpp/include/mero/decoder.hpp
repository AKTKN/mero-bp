#pragma once

#include "mero/graph.hpp"
#include "mero/parameters.hpp"
#include "mero/workspace.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace mero {

struct ShotStatus {
    double correction_weight;
    std::uint32_t iterations;
    bool converged;
};

using DecodeProbe = void(std::uint32_t iteration, const double* marginal, const double* v2c,
                         const double* c2v, const double* edge_history,
                         const std::uint8_t* candidate, void* context);

class Decoder {
public:
    Decoder(CsrMatrixView checks, CsrMatrixView observables, const double* prior, PriorFormat format,
            const Parameters& parameters = {}, std::optional<std::size_t> max_workspace_bytes = {});

    ShotStatus decode(const std::uint8_t* syndrome, std::uint64_t shot_id,
                      std::uint8_t* observables = nullptr, double* marginals = nullptr,
                      const DecodeProbe* probe = nullptr, void* probe_context = nullptr);
    void decode_batch(std::size_t shots, const std::uint8_t* syndromes, const std::uint64_t* shot_ids,
                      bool packed_input, bool packed_output, std::uint8_t* observables,
                      double* weights, std::uint32_t* iterations, std::uint8_t* converged,
                      double* marginals = nullptr);

    const Graph& graph() const { return graph_; }
    const Parameters& parameters() const { return parameters_; }
    const std::vector<std::uint8_t>& hard_candidate() const { return workspace_.hard; }
    std::size_t working_memory_bytes() const;
    std::array<std::pair<const char*, std::size_t>, 25> memory_breakdown() const;

private:
    ShotStatus decode_shot(const std::uint8_t* syndrome, std::uint64_t shot_id,
                           std::uint8_t* observables, double* marginals,
                           const DecodeProbe* probe, void* probe_context);

    Graph graph_;
    Parameters parameters_;
    std::vector<double> prior_;
    Workspace workspace_;
    std::atomic_flag busy_ = ATOMIC_FLAG_INIT;
};

}  // namespace mero
