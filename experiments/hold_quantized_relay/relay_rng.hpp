#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace bench_relay {

// rand_core 0.6.4's PCG seed expansion and rand_chacha 0.3.1's ChaCha12
// StdRng stream. Same rand 0.8 binary64 Uniform scale and mantissa policy.
class UpstreamRng {
public:
    void seed(std::uint64_t state) {
        input_ = {0x61707865, 0x3320646e, 0x79622d32, 0x6b206574};
        for (std::size_t i = 4; i < 12; ++i) {
            state = state * UINT64_C(6364136223846793005) + UINT64_C(11634580027462260723);
            const auto old = static_cast<std::uint32_t>(((state >> 18) ^ state) >> 27);
            const unsigned rotation = state >> 59;
            input_[i] = (old >> rotation) | (old << ((32 - rotation) & 31));
        }
        position_ = block_.size();
    }

    double sample(double lower, double scale) {
        if (position_ == block_.size()) {
            refill();
        }
        const std::uint64_t low = block_[position_++];
        const std::uint64_t high = block_[position_++];
        const double uniform = static_cast<double>((low | (high << 32)) >> 12) * 0x1p-52;
        return uniform * scale + lower;
    }

    static double uniform_scale(double lower, double upper) {
        double scale = upper - lower;
        constexpr double max_uniform = 1.0 - 0x1p-52;
        while (max_uniform * scale + lower >= upper) {
            scale = std::nextafter(scale, 0.0);
        }
        return scale;
    }

private:
    std::array<std::uint32_t, 16> input_{};
    std::array<std::uint32_t, 16> block_{};
    std::size_t position_ = 16;

    static std::uint32_t rotate(std::uint32_t x, unsigned count) {
        return (x << count) | (x >> (32 - count));
    }

    static void quarter_round(std::uint32_t& a, std::uint32_t& b, std::uint32_t& c, std::uint32_t& d) {
        a += b;
        d = rotate(d ^ a, 16);
        c += d;
        b = rotate(b ^ c, 12);
        a += b;
        d = rotate(d ^ a, 8);
        c += d;
        b = rotate(b ^ c, 7);
    }

    void refill() {
        block_ = input_;
        auto& a = block_;
        for (unsigned round = 0; round < 6; ++round) {
            quarter_round(a[0], a[4], a[8], a[12]);
            quarter_round(a[1], a[5], a[9], a[13]);
            quarter_round(a[2], a[6], a[10], a[14]);
            quarter_round(a[3], a[7], a[11], a[15]);
            quarter_round(a[0], a[5], a[10], a[15]);
            quarter_round(a[1], a[6], a[11], a[12]);
            quarter_round(a[2], a[7], a[8], a[13]);
            quarter_round(a[3], a[4], a[9], a[14]);
        }
        for (std::size_t i = 0; i < a.size(); ++i) {
            a[i] += input_[i];
        }
        if (++input_[12] == 0) {
            ++input_[13];
        }
        position_ = 0;
    }
};

// The frozen Relay-BP-1 benchmark restarts seed zero for each shot.
// Precomputing its continuous gamma fields preserves the original draws
// exactly and permits both experiments to use the same indexed stream.
inline std::vector<double> make_gamma_tape(std::size_t variables, std::size_t relay_legs) {
    constexpr double initial_gamma = 0.125;
    constexpr double lower = -0.24;
    constexpr double upper = 0.66;
    if (variables == 0 || relay_legs > 300 ||
        variables > std::numeric_limits<std::size_t>::max() / (relay_legs + 1)) {
        throw std::invalid_argument("Invalid Relay gamma tape dimensions");
    }
    std::vector<double> tape(variables * (relay_legs + 1));
    std::fill_n(tape.begin(), variables, initial_gamma);
    UpstreamRng rng;
    rng.seed(0);
    const auto scale = UpstreamRng::uniform_scale(lower, upper);
    for (std::size_t i = variables; i < tape.size(); ++i) {
        tape[i] = rng.sample(lower, scale);
    }
    return tape;
}

}  // namespace bench_relay
