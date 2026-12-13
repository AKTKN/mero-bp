#include "mero/study_policy.hpp"

#include <stdexcept>

namespace mero {

ContinuationWork continue_valid(StudyDecoder& decoder, const SchedulePlan& plan,
                                std::uint32_t budget, bool adaptive) {
    if (!decoder.state().converged) {
        throw std::invalid_argument("valid continuation requires a syndrome-valid state");
    }
    auto best = decoder.snapshot();
    for (std::uint32_t i = 0; i < budget; ++i) {
        decoder.run(plan, 1, false);
        const auto& current = decoder.state();
        if (current.converged && current.cost < best.cost) {
            if (adaptive) {
                return {current.iterations, current.depth};
            }
            best = decoder.snapshot();
        }
    }
    const auto& final = decoder.state();
    ContinuationWork work{final.iterations, final.depth};
    if (final.iterations != best.iterations) {
        decoder.restore(best);
    }
    return work;
}

}  // namespace mero
