#pragma once

#include "mero/graph.hpp"
#include "mero/memory.hpp"
#include "mero/parameters.hpp"
#include "mero/prior_offset.hpp"

#include <cstdint>
#include <optional>
#include <vector>

namespace mero {

// Research API. The historical flooding decoder and its defaults are independent.
enum class StudyMemory { none, constant, adaptive, track, pulse };
enum class StudyOrder { fixed, alternating, random };

struct StudyOptions {
    StudyMemory memory = StudyMemory::none;
    double constant = 0.15;
    bool tilt = false;
    bool ramp = false;
    bool diagnostics = false;
    Parameters parameters{};
};

class SchedulePlan {
public:
    // An empty table selects simultaneous flooding. Otherwise each check occurs
    // once, and rows inside a layer must have disjoint variable neighborhoods.
    SchedulePlan(const Graph& graph, std::vector<std::vector<std::uint32_t>> layers,
                 StudyOrder order = StudyOrder::fixed);
    std::size_t depth() const noexcept { return layers_.empty() ? 1 : layers_.size(); }

private:
    friend class StudyDecoder;
    const Graph* graph_;
    std::vector<std::vector<std::uint32_t>> layers_;
    StudyOrder order_;
};

struct DecoderStateSnapshot {
    std::vector<std::uint8_t> hard, active, observables;
    std::vector<double> marginal;
    std::vector<std::uint32_t> run;
    std::uint64_t hist = 0, depth = 0;
    std::uint32_t iterations = 0;
    bool converged = false;
    double cost = 0, min_abs = 0;

private:
    friend class StudyDecoder;
    const Graph* graph = nullptr;
    std::uint64_t key = 0;
    std::vector<std::uint8_t> syndrome, residual;
    std::vector<std::uint32_t> winner, last_flip;
    // Field excludes offset and memory. A carry equals gamma(t) * h(t-1).
    std::vector<double> field, r, common, carry, gamma, mean, amplitude;
    std::optional<MarginalHistory> history;
    std::optional<PriorOffset> tilt;
};

// One owner per worker. Plans and snapshots belong to their originating
// decoder, which must outlive them. The caller serializes access.
class StudyDecoder {
public:
    StudyDecoder(CsrMatrixView checks, CsrMatrixView observables, const double* prior,
                 PriorFormat format, const StudyOptions& options = {});
    StudyDecoder(const StudyDecoder&) = delete;
    StudyDecoder& operator=(const StudyDecoder&) = delete;

    const Graph& graph() const noexcept { return graph_; }
    void reset(const std::uint8_t* syndrome, std::uint64_t shot_id);
    // Continue relative to the current absolute sweep. A valid starting state
    // stops immediately unless stop_on_valid is false.
    void run(const SchedulePlan& plan, std::uint32_t sweeps, bool stop_on_valid = true);
    DecoderStateSnapshot snapshot() const;
    void restore(const DecoderStateSnapshot& snapshot);
    const DecoderStateSnapshot& state() const noexcept { return state_; }

private:
    void prepare_strength(std::uint32_t t);
    void finish_sweep(std::uint32_t t);
    void record_offsets();
    template <bool Memory, bool Bias>
    void sweep(const SchedulePlan& plan, std::uint32_t t);

    Graph graph_;
    StudyOptions options_;
    std::vector<double> prior_;
    DecoderStateSnapshot state_;
    // Scratch overwritten on use, never needed by a snapshot.
    std::vector<std::uint32_t> edge_checks_, order_;
    std::vector<double> next_field_;
    std::vector<std::uint8_t> signs_;
};

}  // namespace mero
