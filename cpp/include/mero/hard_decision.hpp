#pragma once

#include <cstddef>
#include <cstdint>

namespace mero {

class Graph;

constexpr std::uint8_t hard_bit(double marginal) noexcept {
    return marginal <= 0.0;
}
void hard_decisions(const double* marginal, std::size_t length, std::uint8_t* bits);
double correction_weight(const double* prior, const std::uint8_t* bits, std::size_t length);
std::size_t packed_width(std::size_t bits);
void pack_bits(const std::uint8_t* bits, std::size_t length, std::uint8_t* packed);
void multiply_gf2(const std::uint64_t* offsets, const std::uint32_t* indices, std::size_t rows,
                  const std::uint8_t* bits, std::uint8_t* result);
bool syndrome_matches(const Graph& graph, const std::uint8_t* bits, const std::uint8_t* syndrome);

}  // namespace mero
