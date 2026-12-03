#include "mero/parameters.hpp"

#include <cmath>
#include <stdexcept>

namespace mero {

void Parameters::validate() const {
    if (schema_version != 1) {
        throw std::invalid_argument("MERO-BP parameter schema_version must be 1");
    }
    if (!std::isfinite(llr_clip) || llr_clip <= 0) {
        throw std::invalid_argument("llr_clip must be finite and positive");
    }
    if (!memory.mean_window || !memory.absolute_window || !memory.recompute_interval) {
        throw std::invalid_argument("memory windows and recompute_interval must be positive");
    }
    if (!std::isfinite(memory.prior_coefficient) ||
        !std::isfinite(memory.oscillation_coefficient) ||
        !std::isfinite(memory.destination_history_weight)) {
        throw std::invalid_argument("memory coefficients must be finite");
    }
    if (!offset.first_iteration || !offset.period || !offset.window) {
        throw std::invalid_argument("offset first_iteration, period and window must be positive");
    }
    if (offset.enabled && offset.first_iteration <= offset.window) {
        throw std::invalid_argument("offset first_iteration needs window completed iterations");
    }
    if (offset.phases.empty() || offset.phases.back().through_iteration) {
        throw std::invalid_argument("the last offset phase must have a null endpoint");
    }
    std::uint64_t first_in_phase = offset.first_iteration;
    for (std::size_t index = 0; index < offset.phases.size(); ++index) {
        const auto& phase = offset.phases[index];
        if (!std::isfinite(phase.threshold) || !std::isfinite(phase.positive_probability) ||
            phase.positive_probability < 0 || phase.positive_probability > 1 ||
            !std::isfinite(phase.positive_scale) || phase.positive_scale < 0 ||
            !std::isfinite(phase.negative_scale) || phase.negative_scale < 0) {
            throw std::invalid_argument("invalid offset phase threshold, probability or magnitude");
        }
        if (index + 1 == offset.phases.size()) {
            break;
        }
        if (!phase.through_iteration || *phase.through_iteration < first_in_phase) {
            throw std::invalid_argument("finite offset phase endpoints must be strictly increasing");
        }
        first_in_phase = static_cast<std::uint64_t>(*phase.through_iteration) + 1;
        if (first_in_phase > UINT32_MAX ||
            (first_in_phase - offset.first_iteration) % offset.period != 0) {
            throw std::invalid_argument("offset phase changes must start on a representable pulse");
        }
    }
}

double prior_log_odds(double value, PriorFormat format) {
    if (!std::isfinite(value) || value <= 0 ||
        (format == PriorFormat::probability && value >= 0.5)) {
        throw std::invalid_argument("prior must contain finite probabilities in (0, 0.5) "
                                    "or explicitly supplied positive finite LLRs");
    }
    if (format == PriorFormat::llr) {
        return value;
    }
    const double llr = std::log((1.0 - value) / value);
    if (!std::isfinite(llr)) {
        throw std::invalid_argument("probability produces a nonfinite prior LLR");
    }
    return llr;
}

}  // namespace mero
