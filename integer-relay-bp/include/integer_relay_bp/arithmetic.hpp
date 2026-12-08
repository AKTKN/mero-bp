#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace integer_relay_bp {

constexpr int max_magnitude_bits = 6;

inline int saturate(int value, int qmax) noexcept {
    return std::clamp(value, -qmax, qmax);
}

inline int quantize_prior(double llr, double scale, int qmax) noexcept {
    const double clipped = std::clamp(llr * scale, 0.0, static_cast<double>(qmax));
    return static_cast<int>(std::round(clipped));
}

inline unsigned normalize(unsigned magnitude, unsigned iteration) noexcept {
    if (iteration >= std::numeric_limits<unsigned>::digits) {
        return magnitude;
    }
    return magnitude - (magnitude >> iteration);
}

// All operands of both products are bounded to |x| <= 63, beta <= 2*M,
// and M <= 16. Multiplication and bit shifts therefore fit in unsigned.
inline int reduced_product(int x, unsigned beta, unsigned scale) noexcept {
    unsigned magnitude = static_cast<unsigned>(x < 0 ? -x : x);
    unsigned partial = beta;
    unsigned result = 0;
    for (; magnitude != 0; magnitude >>= 1, partial <<= 1) {
        if ((magnitude & 1U) != 0) {
            result += partial / scale;
        }
    }
    return x < 0 ? -static_cast<int>(result) : static_cast<int>(result);
}

inline int exact_product(int x, unsigned beta, unsigned scale) noexcept {
    const auto magnitude = static_cast<unsigned>(x < 0 ? -x : x);
    const auto result = static_cast<int>((magnitude * beta + scale / 2) / scale);
    return x < 0 ? -result : result;
}

}  // namespace integer_relay_bp
