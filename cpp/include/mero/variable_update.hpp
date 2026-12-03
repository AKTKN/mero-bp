#pragma once

#include <cstddef>
#include <cstdint>

namespace mero {

double clip_llr(double value, double limit);
void update_variable(const std::uint32_t* edges, std::size_t degree, const double* messages,
                     double* edge_history, double* v2c, double* prefix, double prior,
                     double old_marginal, double gamma, double offset, double lambda,
                     double clip, double& marginal, double& positive, double& negative);

}  // namespace mero
