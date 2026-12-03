#include "mero/variable_update.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace mero {

double clip_llr(double value, double limit) {
    if (!std::isfinite(value)) {
        throw std::overflow_error("nonfinite MERO-BP field");
    }
    return std::min(std::max(value, -limit), limit);
}

void update_variable(const std::uint32_t* edges, std::size_t degree, const double* messages,
                     double* edge_history, double* v2c, double* prefix, double prior,
                     double old_marginal, double gamma, double offset, double lambda,
                     double clip, double& marginal, double& positive, double& negative) {
    const double memory = gamma * (old_marginal - prior);
    const double base = (prior + memory) + offset;
    if (!std::isfinite(base)) {
        throw std::overflow_error("nonfinite MERO-BP variable base");
    }
    double total = 0.0;
    double forward = base;
    for (std::size_t position = 0; position < degree; ++position) {
        prefix[position] = forward;
        const double message = messages[edges[position]];
        forward = forward + message;
        total = total + message;
    }
    marginal = clip_llr((prior + offset) + total, clip);
    positive = std::max(0.0, marginal);
    negative = std::max(0.0, -marginal);

    double tail = 0.0;
    const double history_scale = gamma * lambda;
    for (std::size_t position = degree; position != 0;) {
        const auto edge = edges[--position];
        const double old_history = edge_history[edge];
        double field = prefix[position] + tail;
        const double subtraction = history_scale * old_history;
        if (subtraction != 0.0) {
            field = field - subtraction;
        }
        const double outgoing = clip_llr(field, clip);
        v2c[edge] = outgoing;
        positive = std::max(positive, outgoing);
        negative = std::max(negative, -outgoing);
        tail = tail + messages[edge];

        const double carry = gamma * old_history;
        const double history = carry == 0.0 ? messages[edge] : messages[edge] + carry;
        if (!std::isfinite(history)) {
            throw std::overflow_error("nonfinite MERO-BP edge history");
        }
        edge_history[edge] = history;
    }
}

}  // namespace mero
