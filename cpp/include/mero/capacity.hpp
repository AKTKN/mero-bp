#pragma once

#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace mero {

inline std::size_t checked_add(std::size_t left, std::size_t right) {
    if (right > std::numeric_limits<std::size_t>::max() - left) {
        throw std::length_error("MERO-BP allocation size addition overflows");
    }
    return left + right;
}

inline std::size_t checked_product(std::size_t left, std::size_t right) {
    if (left != 0 && right > std::numeric_limits<std::size_t>::max() / left) {
        throw std::length_error("MERO-BP allocation size multiplication overflows");
    }
    return left * right;
}

template <class T>
std::size_t planned_bytes(std::size_t elements) {
    if (elements > std::vector<T>().max_size()) {
        throw std::length_error("MERO-BP vector exceeds the supported capacity");
    }
    return checked_product(elements, sizeof(T));
}

template <class T>
std::size_t capacity_bytes(const std::vector<T>& vector) {
    return vector.capacity() * sizeof(T);
}

inline void check_workspace_budget(std::size_t bytes, std::optional<std::size_t> limit) {
    if (limit && (*limit == 0 || bytes > *limit)) {
        throw std::length_error("MERO-BP requires " + std::to_string(bytes) +
                                " owned workspace bytes, limit is " + std::to_string(*limit));
    }
}

}  // namespace mero
