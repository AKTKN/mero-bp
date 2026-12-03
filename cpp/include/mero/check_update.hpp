#pragma once

#include <cstddef>
#include <cstdint>

namespace mero {

class Graph;

// Apply one syndrome-conditioned min-sum update to a check's incident edges.
void check_update_row(const double* old_v2c, std::size_t degree, std::uint8_t syndrome,
                      double clip, double* c2v) noexcept;

// Read the previous V2C array and write C2V in check-major edge order.
void check_update(const Graph& graph, const std::uint8_t* syndrome, const double* old_v2c,
                  double clip, double* c2v) noexcept;

}  // namespace mero
