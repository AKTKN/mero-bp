#include "integer_relay_bp/decoder.hpp"

#include <cstdlib>
#include <iostream>

using namespace integer_relay_bp;

void require(bool condition) {
    if (!condition) {
        std::cerr << "Arithmetic or graph contract assertion failed\n";
        std::exit(1);
    }
}

int main() {
    require(reduced_product(15, 7, 8) == 11);
    require(reduced_product(-15, 7, 8) == -11);
    require(exact_product(15, 7, 8) == 13);
    require(exact_product(-4, 7, 8) == -4);
    require(quantize_prior(0.25, 2, 15) == 1);
    require(quantize_prior(-2, 2, 15) == 0);
    require(quantize_prior(50, 2, 15) == 15);

    for (unsigned scale = 1; scale <= 16; scale *= 2) {
        for (unsigned beta = 0; beta <= 2 * scale; ++beta) {
            for (int value = -63; value <= 63; ++value) {
                int expected = 0;
                const int sign = value < 0 ? -1 : 1;
                for (int bit = 0; bit < 6; ++bit) {
                    if ((std::abs(value) / (1 << bit)) % 2 != 0) {
                        expected += (beta * (1 << bit)) / scale;
                    }
                }
                require(reduced_product(value, beta, scale) == sign * expected);
                require(exact_product(value, beta, scale) ==
                        int(std::round(double(beta) * value / scale)));
                if (beta == scale) {
                    require(reduced_product(value, beta, scale) == value);
                }
            }
        }
    }
    for (unsigned value = 0; value < 64; ++value) {
        for (unsigned iteration = 1; iteration <= 1000; ++iteration) {
            require(normalize(value, iteration) ==
                    value - static_cast<unsigned>(std::floor(std::ldexp(value, -int(iteration)))));
        }
    }

    Options opts;
    opts.initial_leg_iterations = 2;
    opts.subsequent_leg_iterations = 2;
    opts.maximum_subsequent_legs = 1;
    const Decoder decoder({0, 1, 1, 2}, {0, 0}, {0.05}, opts);
    const std::uint8_t syndrome[]{0, 1, 1};
    std::uint8_t correction{};
    const std::uint64_t shot = 7;
    int iterations{}, leg{}, unsatisfied{};
    decoder.decode_batch(syndrome, &shot, 1, &correction, &iterations, &leg, &unsatisfied);
    require(iterations == 4 && leg == 2 && unsatisfied == 2);
    const auto trace = decoder.diagnose(syndrome, shot, 4, true, true);
    require(trace.trajectory.size() == 4);
    require(trace.trajectory.front().c2v == std::vector<double>{15, -15});
    require(trace.trajectory.front().v2c == std::vector<double>{-9, 15});
}
