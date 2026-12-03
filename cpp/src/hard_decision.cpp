#include "mero/hard_decision.hpp"

#include "mero/graph.hpp"

#include <cmath>
#include <stdexcept>

namespace mero {

namespace {

std::uint8_t parity(const std::uint32_t* indices, std::uint64_t begin, std::uint64_t end,
                    const std::uint8_t* bits) {
    std::uint8_t value = 0;
    for (auto entry = begin; entry < end; ++entry) {
        value ^= bits[indices[entry]];
    }
    return value;
}

}  // namespace

std::uint8_t hard_bit(double marginal) {
    return marginal <= 0.0;
}

void hard_decisions(const double* marginal, std::size_t length, std::uint8_t* bits) {
    for (std::size_t column = 0; column < length; ++column) {
        bits[column] = hard_bit(marginal[column]);
    }
}

double correction_weight(const double* prior, const std::uint8_t* bits, std::size_t length) {
    double cost = 0.0;
    for (std::size_t column = 0; column < length; ++column) {
        if (bits[column]) {
            cost = cost + prior[column];
        }
    }
    if (!std::isfinite(cost)) {
        throw std::overflow_error("nonfinite MERO-BP correction weight");
    }
    return cost;
}

std::size_t packed_width(std::size_t bits) {
    return bits / 8 + (bits % 8 != 0);
}

void pack_bits(const std::uint8_t* bits, std::size_t length, std::uint8_t* packed) {
    std::size_t bit = 0;
    for (std::size_t byte = 0; byte < packed_width(length); ++byte) {
        std::uint8_t value = 0;
        for (unsigned shift = 0; shift < 8 && bit < length; ++shift, ++bit) {
            value |= bits[bit] << shift;
        }
        packed[byte] = value;
    }
}

void multiply_gf2(const std::uint64_t* offsets, const std::uint32_t* indices, std::size_t rows,
                  const std::uint8_t* bits, std::uint8_t* result) {
    for (std::size_t row = 0; row < rows; ++row) {
        result[row] = parity(indices, offsets[row], offsets[row + 1], bits);
    }
}

bool syndrome_matches(const Graph& graph, const std::uint8_t* bits, const std::uint8_t* syndrome) {
    const auto& offsets = graph.check_offsets();
    const auto* indices = graph.edge_variables().data();
    for (std::size_t row = 0; row < graph.num_checks(); ++row) {
        if (parity(indices, offsets[row], offsets[row + 1], bits) != syndrome[row]) {
            return false;
        }
    }
    return true;
}

}  // namespace mero
