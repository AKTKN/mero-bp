#include "mero/check_update.hpp"

#include "mero/graph.hpp"

#include <cmath>
#include <limits>

namespace mero {

void check_update_row(const double* old_v2c, std::size_t degree, std::uint8_t syndrome,
                      double clip, double* c2v) noexcept {
    if (degree == 0) {
        return;
    }
    if (degree == 1) {
        c2v[0] = syndrome != 0 ? -clip : clip;
        return;
    }

    double minimum = std::numeric_limits<double>::infinity();
    double second_minimum = minimum;
    std::size_t minimum_edge = 0;
    bool negative = syndrome != 0;
    for (std::size_t edge = 0; edge < degree; ++edge) {
        const double incoming = old_v2c[edge];
        const double magnitude = std::abs(incoming);
        negative = negative != std::signbit(incoming);
        if (magnitude < minimum) {
            second_minimum = minimum;
            minimum = magnitude;
            minimum_edge = edge;
        } else if (magnitude < second_minimum) {
            second_minimum = magnitude;
        }
    }
    for (std::size_t edge = 0; edge < degree; ++edge) {
        const double magnitude = edge == minimum_edge ? second_minimum : minimum;
        const bool outgoing_negative = negative != std::signbit(old_v2c[edge]);
        c2v[edge] = std::copysign(magnitude, outgoing_negative ? -1.0 : 1.0);
    }
}

void check_update(const Graph& graph, const std::uint8_t* syndrome, const double* old_v2c,
                  double clip, double* c2v) noexcept {
    const auto& offsets = graph.check_offsets();
    for (std::size_t row = 0; row < graph.num_checks(); ++row) {
        const auto start = static_cast<std::size_t>(offsets[row]);
        const auto end = static_cast<std::size_t>(offsets[row + 1]);
        if (start != end) {
            check_update_row(old_v2c + start, end - start, syndrome[row], clip, c2v + start);
        }
    }
}

}  // namespace mero
