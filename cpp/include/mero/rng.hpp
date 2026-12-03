#pragma once

#include <cstdint>

namespace mero {

constexpr std::uint64_t mix(std::uint64_t value) noexcept {
    value ^= value >> 30;
    value *= UINT64_C(0xbf58476d1ce4e5b9);
    value ^= value >> 27;
    value *= UINT64_C(0x94d049bb133111eb);
    return value ^ (value >> 31);
}

constexpr std::uint64_t make_shot_key(std::uint64_t seed, std::uint64_t shot_id) noexcept {
    return mix(mix(seed ^ UINT64_C(0x4849535442494153)) ^ shot_id);
}

constexpr std::uint64_t make_node_key(std::uint64_t shot_key, std::uint32_t variable) noexcept {
    return mix(mix(shot_key ^ UINT64_C(0x5054524f554e4431)) ^ variable);
}

constexpr double keyed_uniform(std::uint64_t node_key, std::uint64_t pulse_index) noexcept {
    return static_cast<double>(mix(node_key ^ pulse_index) >> 11) * 0x1p-53;
}

}  // namespace mero
