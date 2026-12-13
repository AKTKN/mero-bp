#pragma once

#include "mero/study.hpp"

namespace mero {

// Keep the lowest prior-cost valid solution seen, including the initial one.
// The current decoder state is restored to the selected candidate. Accounting
// includes all work, even if the selected candidate was visited earlier.
struct ContinuationWork {
    std::uint32_t iterations;
    std::uint64_t depth;
};

ContinuationWork continue_valid(StudyDecoder& decoder, const SchedulePlan& plan,
                                std::uint32_t budget, bool adaptive);

}  // namespace mero
